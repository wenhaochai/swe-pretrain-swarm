"""Group [B] Data-Efficiency & Anti-Memorization Trainer (`sr-28/exp06-b60m-inkling16-lexmix-rdr-v2`):
  - 16L x 1024D, `inter=3072`, `loop_num_passes=1`, `n_layers_per_attn_res_block=4` (`3:1` SWA-1024 : Full-32K) pure-static `Inkling 2 Mini` (`286.2M` params, `test_time_adaptation: false`)
  - All-16L `x0` `LexMix-V` + `<eos>`-Smear + `SublayerScale(2.0, 0.5)` + `indep_head` + `ArgsLSE0-Mix` readout `head_bias` + SM90 Hopper fused kernels (`inkling_attn_fused` `SPLIT_FAR`, `inkling_static_sconv` exact VJP, `inkling_sconv`, `inkling_attnres`) + tiered prefix `forward_split_ckpt`
  - Constant-`N_loc=32,768` 3-stage curriculum (`8192x32 [0.00, 0.18] -> 16384x16 [0.18, 0.65] -> 32768x8 [0.65, 1.00]`, `0` stage recompiles) with zero-collective DDP-safe tiered HBM preflight (`[0, L//2, L]`)
  - `DynIso-RDR v2.5` + `PB-WSD v2`: `one_win_per_sess=1` + `O(1)` `argdense_k=3` `<tool_args>` windowing + `0.85`-pass-gated `/data/train/extra/*` streaming (post-stub verification preserved, verbatim anti-loop, 3-deque `user_crc` priority) + `res0_rel=0.12` (`~84.5% res==1`) + `repo_norm_q=0`
  - Lossless `SystemBodyMacro` (`V=32,768` exact) with 5% raw-BPE `<system>` training exposure for hidden-eval transferability
  - Norm-Preserving `ShardedInklingMuonH` (`0.0000%` shard padding across all buckets) + Linear `WSD` (`22%` stable plateau, `78%` linear cooldown via `wsd_decay=0.78`) + `AdamC` (`wd_emb=0.04`)
  - Compile-away `DualSurface` + `z_loss=0.0` + `head_dropout=0.0` + post-cooldown `Sphere-SWA` & `EDM2 Power-EMA` + disjoint `Split-A`/`Split-B` OOS `1/tau*`
"""
import os
import tempfile
import time

_T0_PROC = time.perf_counter()

# Safety S1 (`RECENT_FAILURES.md` N2): Force per-rank `/tmp` TMPDIR + JIT caches (`=` NOT `setdefault`) BEFORE `import torch`
# so TorchInductor `cpp_builder` never hits container overlay `PermissionError` on preset `TMPDIR` / `TORCHINDUCTOR_CACHE_DIR`.
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
_tmp_rank_dir = f"{_jit_root}/tmp"
for _d in (_tmp_rank_dir, f"{_jit_root}/triton", f"{_jit_root}/inductor", f"{_jit_root}/torch_ext"):
    os.makedirs(_d, mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = _tmp_rank_dir
tempfile.tempdir = _tmp_rank_dir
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
from atomic_tagger import AtomicThinkMixin, ToolArgsTokenTagger, _BaseToolArgsTokenTagger
from bpe_buffer import worker_encoder
import cuda_kernels as CK
import extra_rdr as ER
import inkling_attn_fourier as IAFO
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
    ap.add_argument("--lr_mult", type=float, default=1.00)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=3072)
    ap.add_argument("--mlp_dim", type=int, default=0)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--loop_start", type=int, default=4)
    ap.add_argument("--loop_end", type=int, default=12)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=4)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--emb_sqrtD", type=int, default=0)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_out_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_out_scale_init", type=float, default=0.5)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--lexmix_mode", type=str, default="all", choices=("none", "boundary8", "all", "full", "sliding"))
    ap.add_argument("--lexmix_stride", type=int, default=1)
    ap.add_argument("--lexmix_gate_dim", type=int, default=32)
    ap.add_argument("--lexmix_gate_bias", type=float, default=-1.5)
    ap.add_argument("--attn_fourier", type=int, default=1)
    ap.add_argument("--fourier_near", type=int, default=64)
    ap.add_argument("--fourier_nfreq", type=int, default=32)
    ap.add_argument("--ar_reset_boundary", type=int, default=1)
    ap.add_argument("--ar_keep_l0", type=int, default=1)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--use_canon_d", type=int, default=0)
    ap.add_argument("--fast_gate_lr_scale", type=float, default=1.0)
    ap.add_argument("--use_holo_dual", type=int, default=1)
    ap.add_argument("--use_hydra_mem", type=int, default=0)
    # Constant-`N_loc = 32,768` 3-Stage Curriculum (`8192x32 -> 16384x16 -> 32768x8`) + Linear WSD + AdamC + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.18)
    ap.add_argument("--stage2_end", type=float, default=0.65)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--lr_sched", type=str, default="wsd")
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--wd_emb", type=float, default=0.04)
    ap.add_argument("--adamc", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + 1-Win/Sess Stratified Quasirandom Proportional `<tool_args>` Windowing (`SQ-PropWin`) + Orphan Copy Damping
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--golden_part_tile", type=int, default=0)
    ap.add_argument("--argdense_k", type=int, default=3)
    ap.add_argument("--win_prop_alpha", type=float, default=0.15)
    ap.add_argument("--ctx_warmup", type=int, default=4096)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.12)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    # IsoHomoCopyTikTok + SystemBodyMacro Repo-Stratified Fast BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=3600)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=64.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--sys_macro", type=int, default=1)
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
    ap.add_argument("--z_loss", type=float, default=0.0)
    ap.add_argument("--ls_nonargs", type=float, default=0.25)
    ap.add_argument("--asym_keep_cd", type=int, default=0)
    ap.add_argument("--win_local_copy_cat", type=int, default=0, choices=(0, 6, 9))
    # Group [B] Zero-Eval-Cost Anti-Memorization Controls (`0.000s` inference overhead)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--head_dropout", type=float, default=0.0)
    ap.add_argument("--head_temp_cal", type=int, default=1)
    ap.add_argument("--cal_2d_lp", type=int, default=0)
    ap.add_argument("--cal_id_inv_tau", type=int, default=1)
    ap.add_argument("--head_marginal", type=str, default="mix", choices=("none", "all", "args_only", "mix"))
    ap.add_argument("--head_marginal_mass", type=float, default=8.0)
    ap.add_argument("--head_marginal_alpha", type=float, default=0.85)
    ap.add_argument("--head_marginal_eps", type=float, default=0.20)
    ap.add_argument("--head_marginal_center", type=str, default="lse0", choices=("lse0", "mean0"))
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.85)
    ap.add_argument("--swa_every", type=int, default=8)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_gamma", type=float, default=1.94)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--val_docs", type=int, default=32)
    ap.add_argument("--seen_eval_docs", type=int, default=0)
    ap.add_argument("--eval_milestones", type=str, default="")
    ap.add_argument("--sub10", type=int, default=0)
    ap.add_argument("--extra_mode", type=str, default="include_tier1")
    ap.add_argument("--extra_kappa", type=float, default=1.65)
    ap.add_argument("--extra_p_max", type=float, default=0.48)
    ap.add_argument("--extra_fixed_p", type=float, default=-1.0)
    ap.add_argument("--extra_deficit_prio", type=int, default=1)
    ap.add_argument("--extra_gate_lo", type=float, default=0.85)
    ap.add_argument("--extra_gate_hi", type=float, default=1.00)
    ap.add_argument("--extra_t_cd", type=float, default=0.58)
    ap.add_argument("--extra_t_zero", type=float, default=0.76)
    ap.add_argument("--force_hotswap_test", type=int, default=0)
    ap.add_argument("--target_train_wall", type=float, default=3450.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    if int(args.mlp_dim) > 0:
        args.inter = int(args.mlp_dim)
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


# ----------------------------------------------- async streaming metadata scanner (overlapped with BPE fit/retok)
_META_WORKER_CODE = r"""
import json, re, shutil, subprocess, sys, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
max_lines = int(sys.argv[4]) if len(sys.argv) > 4 else 0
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
        done_limit = False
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
                    if max_lines > 0 and len(rows) >= max_lines:
                        done_limit = True
                        break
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
                    if max_lines > 0 and len(rows) >= max_lines:
                        done_limit = True
                        break
                    pos = nl + 1
                    need_hdr = True
                else:
                    break
        if done_limit:
            hdr_buf.clear()
            break
    if hdr_buf and (max_lines <= 0 or len(rows) < max_lines):
        emit_hdr(bytes(hdr_buf))
else:
    line_buf = bytearray()
    done_limit = False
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
                if max_lines > 0 and len(rows) >= max_lines:
                    done_limit = True
                    break
            pos = nl + 1
        if done_limit:
            line_buf.clear()
            break
    if line_buf and (max_lines <= 0 or len(rows) < max_lines):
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

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 240.0, max_lines: int = 0):
        self.split_dir = split_dir
        self.expected_n = int(expected_n)
        self.timeout_s = float(timeout_s)
        self.max_lines = int(max_lines)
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
                [
                    sys.executable, "-I", "-c", _META_WORKER_CODE,
                    path, self._tmp_path, str(self.timeout_s), str(self.max_lines),
                ],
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
                        repos[n_read] = ER.canon_repo_key(parts[1])
                        insts[n_read] = parts[2]
                    n_read += 1
            exp_rows = self.max_lines if (0 < self.max_lines < self.expected_n) else self.expected_n
            if n_read != exp_rows:
                self.error = f"count_mismatch:{n_read}!={exp_rows}"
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


_RE_GENERIC_MOUNT_REPO = re.compile(
    r"(?<![A-Za-z0-9_.:/-])(/[A-Za-z][A-Za-z0-9_.\-]{1,31})/([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_name_str(s: str) -> str:
    """Zero-gzip canonical repository key strictly after the system header (`org_repo` lowercased or `""`)."""
    eot_pos = s.find("<|eot_id|>")
    u0 = (eot_pos + 10) if (0 <= eot_pos < 16384) else 0
    scan = s[u0:u0 + 32768]
    m_ws = ER.GENERIC_DUNDER_WS_RE.search(scan)
    if m_ws is not None:
        return ER.canon_repo_key(m_ws.group(2))
    c = collections.Counter()
    for m in _RE_GENERIC_MOUNT_REPO.finditer(scan):
        root = m.group(1).lower()
        name = m.group(2).lower()
        if root not in ER._STD_UNIX_ROOTS and name not in ("venv", "conda", "site-packages", "node_modules"):
            c[name] += 1
    if not c:
        return ""
    return ER.canon_repo_key(c.most_common(1)[0][0])


_FAST_RK_CTX = None


def _fast_rk_worker(rng_pair):
    lo_i, hi_i = rng_pair
    src_toks, src_offs, src_dec = _FAST_RK_CTX
    out = [""] * (hi_i - lo_i)
    for k, i in enumerate(range(lo_i, hi_i)):
        lo, hi = int(src_offs[i, 0]), int(src_offs[i, 1])
        s0 = min(hi, lo + 1650)
        e0 = min(hi, lo + 4100)
        if e0 > s0:
            txt = src_dec.packed.text(src_toks[s0:e0])
            m = ER.GENERIC_DUNDER_WS_RE.search(txt)
            if m is not None:
                out[k] = ER.canon_repo_key(m.group(2))
                continue
        txt_full, _, _ = src_dec.decode_body(src_toks, lo, min(hi, lo + 24000))
        out[k] = _extract_repo_name_str(txt_full)
    return lo_i, out


def fast_scan_repo_keys_parallel(src_toks, src_offs, src_dec, n_workers: int, max_docs: int = 0) -> list:
    """Scans canonical `repo_key` across `tokens.bin` in ~0.35s on 8xH100 (zero gzip wait!)."""
    global _FAST_RK_CTX
    n = min(len(src_offs), max_docs) if max_docs > 0 else len(src_offs)
    if n <= 0:
        return []
    eff_w = min(max(1, int(n_workers)), max(1, (n + 255) // 256))
    step = (n + eff_w - 1) // eff_w
    tasks = [(w * step, min(n, (w + 1) * step)) for w in range(eff_w) if w * step < n]
    _FAST_RK_CTX = (src_toks, src_offs, src_dec)
    try:
        if len(tasks) > 1:
            mp_ctx = multiprocessing.get_context("fork")
            pool = mp_ctx.Pool(processes=len(tasks))
            try:
                chunks = pool.map(_fast_rk_worker, tasks)
            finally:
                pool.close()
                pool.join()
        else:
            chunks = [_fast_rk_worker(tasks[0])]
    finally:
        _FAST_RK_CTX = None
    chunks.sort(key=lambda x: x[0])
    repos = []
    for _, part in chunks:
        repos.extend(part)
    if len(repos) < len(src_offs):
        repos.extend([""] * (len(src_offs) - len(repos)))
    return repos


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    """Zero-gzip repository fingerprint strictly after the shared system header."""
    if user_start <= 0:
        eot_pos = s.find("<|eot_id|>")
        if 0 <= eot_pos < 16384:
            user_start = eot_pos + 10
    scan = s[user_start:user_start + 32768] if user_start > 0 else s[:32768]
    m_ws = ER.GENERIC_DUNDER_WS_RE.search(scan)
    if m_ws is not None:
        rk = ER.canon_repo_key(m_ws.group(2))
        if rk:
            return _hash64_nonzero(rk.encode("utf-8"))
    c = collections.Counter()
    for m in _RE_GENERIC_MOUNT_REPO.finditer(scan):
        root = m.group(1).lower()
        name = m.group(2).lower()
        if root not in ER._STD_UNIX_ROOTS and name not in ("venv", "conda", "site-packages", "node_modules"):
            c[name] += 1
    if not c:
        return 0
    return _hash64_nonzero(ER.canon_repo_key(c.most_common(1)[0][0]).encode("utf-8"))


def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,
    exclude_src_set=None,
    allowed_src_indices=None,
    slice_toks: int = 4096,
    max_mb: float = 76.0,
    tc_frac: float = 0.10,
    use_sys_macro: bool = True,
) -> M.CopyTikTok:
    """Fits a lossless IsoHomoCopy-Aligned byte-level BPE tokenizer across full repo breadth on `--data/train` ONLY.

    Pass 1 accepts <=1 slice per unique path-extracted repo hash; rejected duplicates go into `overflow`
    so remaining budget up to `max_mb` fills with zero extra decoding. Samples 95% post-system contiguous
    `slice_toks` slices (5% prefixes) plus up to `tc_frac` raw `<tool_call>` spans.
    """
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    excl = exclude_src_set or set()
    if allowed_src_indices is not None and len(allowed_src_indices) > 0:
        avail = [int(i) for i in allowed_src_indices if int(i) not in excl]
    else:
        avail = [i for i in range(len(src_offs)) if i not in excl]
    if not avail:
        avail = [int(i) for i in allowed_src_indices] if (allowed_src_indices is not None and len(allowed_src_indices) > 0) else list(range(len(src_offs)))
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
    sys_counter = collections.Counter()
    n_sys_probed = 0
    sys_hdr_lit = M.SYSTEM_HEADER
    raw_bytes = 0
    for k_i, idx in enumerate(cand_idxs):
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        L = shi - slo
        if L <= 2:
            continue
        if use_sys_macro and n_sys_probed < 384:
            n_sys_probed += 1
            h_lim = min(shi, slo + 4096)
            if src_dec.eot_id is not None:
                e_sys = np.flatnonzero(src_toks[slo:h_lim] == src_dec.eot_id)
                if len(e_sys) > 0:
                    s_hd, _, _ = src_dec.decode_body(src_toks, slo, slo + int(e_sys[0]) + 1)
                    if s_hd.startswith(sys_hdr_lit):
                        eot_p = s_hd.find("<|eot_id|>", len(sys_hdr_lit))
                        if eot_p > len(sys_hdr_lit) + 256:
                            sys_counter[s_hd[len(sys_hdr_lit):eot_p]] += 1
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

    sys_macros = []
    if use_sys_macro and sys_counter and "<|eot_id|>" in special_set:
        min_sys_cnt = max(4, int(0.05 * max(1, n_sys_probed)))
        for body_s, cnt_s in sys_counter.most_common(4):
            if (
                cnt_s >= min_sys_cnt
                and 256 <= len(body_s) <= 32768
                and body_s not in special_set
                and all(st not in body_s for st in specials)
            ):
                sys_macros.append(body_s)

    chunks = []
    for s in texts:
        sc = s
        for body_s in sys_macros:
            if body_s in sc:
                sc = sc.replace(body_s, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(sys_macros))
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
    for sb in sys_macros:
        sys_body_map[sb] = nxt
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
        system_bodies=sys_body_map if sys_body_map else None,
    )

    verify_samples = list(texts[:min(8, len(texts))])
    if sys_macros:
        verify_samples.append(f"<|begin_of_text|>{M.SYSTEM_HEADER}{sys_macros[0]}<|eot_id|>hello\n")
    for s in verify_samples:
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


# `ToolArgsTokenTagger` and `_BaseToolArgsTokenTagger` are imported from pure-CPU `atomic_tagger.py`
# so `train.py` and `extra_rdr.py` producer workers share an identical 9-category classifier with zero CUDA imports.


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
    mean_q_floor: float = 1e-6,
    golden_part_tile: bool = False,
):
    """Within-Repo Token-Weighted Adaptive Selection, excluding `holdout_set`."""
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    if golden_part_tile or (not one_win_per_sess):
        eff_L = lens.astype(np.float64)
    else:
        eff_L = np.minimum(lens, T).astype(np.float64)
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

    # Direct repo-size x session-quality score (`#a9cebe1`: do not divide by per-repo `mean_q`,
    # which would cancel `res0_rel` on `res0`-only repos).
    _ = mean_q_floor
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

    exp_kept_toks = float(np.sum(p_inc.astype(np.float64) * eff_L_train))
    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(exp_kept_toks / 1e9, 4),
        "exp_kept_toks": round(exp_kept_toks, 1),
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


def build_args_block_prefix(cats_mmap: np.ndarray, blk: int = 256) -> np.ndarray:
    """Chunked `O(N/blk)` `<tool_args>` block prefix sum (`~4 MiB` peak transient buffer, `O(1)` 2-int window query)."""
    n_tok = int(len(cats_mmap))
    blk = max(1, int(blk))
    n_blk = (n_tok + blk - 1) // blk
    ps = np.zeros(n_blk + 1, dtype=np.int64)
    step_blk = 16384
    for b0 in range(0, n_blk, step_blk):
        b1 = min(n_blk, b0 + step_blk)
        i0 = b0 * blk
        i1 = min(n_tok, b1 * blk)
        sl = np.asarray(cats_mmap[i0:i1], dtype=np.uint8)
        m = ((sl == 6) | (sl == 7)).astype(np.uint8, copy=False)
        need = (b1 - b0) * blk
        if len(m) < need:
            pad = np.zeros(need, dtype=np.uint8)
            pad[: len(m)] = m
            m = pad
        ps[b0 + 1 : b1 + 1] = m.reshape(b1 - b0, blk).sum(axis=1, dtype=np.int64)
    if n_blk > 0:
        np.cumsum(ps[1:], out=ps[1:])
    return ps


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    golden_part_tile: bool = False,
    argdense_k: int = 1,
    args_blk_ps: np.ndarray = None,
    args_blk_sz: int = 256,
    win_prop_alpha: float = -1.0,
):
    """Packs `<=T` sessions intact and `>T` sessions via 1-Win `SQ-PropWin` (`p(w) ∝ n_args(w) + alpha*mean`) or `argdense_k`."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    warm_p = min(max(128, int(ctx_warmup), T // 8), T // 4)
    phi = 0.6180339887498949
    n_sh = len(sess_hashes) if sess_hashes is not None else 0
    k_ad = max(1, int(argdense_k))
    blk_sz = max(1, int(args_blk_sz))
    n_ps = len(args_blk_ps) if args_blk_ps is not None else 0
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
            full_bins.append([(s_idx, slo, slo + T, 0)])
            cur = T
            hv = (int(sess_hashes[s_idx]) & 0xFFFFFFFF) if s_idx < n_sh else ((s_idx * 2654435761) & 0xFFFFFFFF)
            max_shift = min(max(0, S - warm_p), max(0, n - T - warm_p))
            if int(epoch) >= 1 and max_shift > 0:
                phi_frac = ((int(epoch) * phi) + (hv / 4294967296.0)) % 1.0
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
        elif one_win_per_sess:
            n_win = (n - T + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if (sess_hashes is not None and s_idx < n_sh) else s_idx
            w0 = (int(epoch) + hv) % n_win
            if win_prop_alpha >= 0.0 and n_win > 1 and n_ps > 0:
                scs = [0] * n_win
                tot_sc = 0
                for wc in range(n_win):
                    if wc == 0:
                        c_lo, c_hi, c_sf = slo, slo + T, 0
                    elif wc == n_win - 1:
                        c_lo, c_hi, c_sf = shi - T, shi, warm
                    else:
                        loc = wc * S
                        c_lo, c_hi, c_sf = slo + loc, slo + loc + T, warm
                    a_lo = c_lo + c_sf
                    sc_w = int(
                        args_blk_ps[min(n_ps - 1, c_hi // blk_sz)]
                        - args_blk_ps[min(n_ps - 1, a_lo // blk_sz)]
                    )
                    if sc_w < 0:
                        sc_w = 0
                    scs[wc] = sc_w
                    tot_sc += sc_w
                if tot_sc > 0:
                    fl = max(1e-9, float(win_prop_alpha) * (tot_sc / float(n_win)))
                    tot_wt = tot_sc + n_win * fl
                    z0 = (int(hv) ^ ((s_idx + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
                    z0 = ((z0 ^ (z0 >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
                    z0 = ((z0 ^ (z0 >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                    u0 = ((z0 ^ (z0 >> 31)) & 0x1FFFFFFFFFFFFF) * (1.0 / 9007199254740992.0)
                    u_e = (u0 + int(epoch) * phi) % 1.0
                    tgt_w = u_e * tot_wt
                    acc_w = 0.0
                    w_sel = n_win - 1
                    for wc in range(n_win):
                        acc_w += scs[wc] + fl
                        if tgt_w < acc_w:
                            w_sel = wc
                            break
                else:
                    w_sel = w0
                if w_sel == 0:
                    full_bins.append([(s_idx, slo, slo + T, 0)])
                elif w_sel == n_win - 1:
                    full_bins.append([(s_idx, shi - T, shi, warm)])
                else:
                    lo = w_sel * S
                    full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
            elif k_ad <= 1 or n_win <= 1 or n_ps == 0:
                if w0 == 0:
                    full_bins.append([(s_idx, slo, slo + T, 0)])
                elif w0 == n_win - 1:
                    full_bins.append([(s_idx, shi - T, shi, warm)])
                else:
                    lo = w0 * S
                    full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
            else:
                if w0 == 0:
                    best_lo, best_hi, best_sf = slo, slo + T, 0
                elif w0 == n_win - 1:
                    best_lo, best_hi, best_sf = shi - T, shi, warm
                else:
                    lo0 = w0 * S
                    best_lo, best_hi, best_sf = slo + lo0, slo + lo0 + T, warm
                best_sc = int(
                    args_blk_ps[min(n_ps - 1, best_hi // blk_sz)]
                    - args_blk_ps[min(n_ps - 1, (best_lo + best_sf) // blk_sz)]
                )
                z = (int(hv) ^ ((int(epoch) + 1) * 0x9E3779B97F4A7C15) ^ (s_idx * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
                for _ in range(k_ad - 1):
                    z = (z + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
                    x = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
                    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                    wc = int((x ^ (x >> 31)) % n_win)
                    if wc == 0:
                        c_lo, c_hi, c_sf = slo, slo + T, 0
                    elif wc == n_win - 1:
                        c_lo, c_hi, c_sf = shi - T, shi, warm
                    else:
                        loc = wc * S
                        c_lo, c_hi, c_sf = slo + loc, slo + loc + T, warm
                    sc = int(
                        args_blk_ps[min(n_ps - 1, c_hi // blk_sz)]
                        - args_blk_ps[min(n_ps - 1, (c_lo + c_sf) // blk_sz)]
                    )
                    if sc > best_sc:
                        best_sc = sc
                        best_lo, best_hi, best_sf = c_lo, c_hi, c_sf
                full_bins.append([(s_idx, best_lo, best_hi, best_sf)])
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
    argdense_k: int = 1,
    args_blk_ps: np.ndarray = None,
    args_blk_sz: int = 256,
    win_prop_alpha: float = -1.0,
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
                argdense_k=argdense_k, args_blk_ps=args_blk_ps, args_blk_sz=args_blk_sz,
                win_prop_alpha=win_prop_alpha,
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
                        argdense_k=argdense_k, args_blk_ps=args_blk_ps, args_blk_sz=args_blk_sz,
                        win_prop_alpha=win_prop_alpha,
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
    win_local_copy_cat: int = 0,
    canon_lut: np.ndarray = None,
):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` with exact window-local copy conditioning or rotated-prefix orphan-copy damping."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            if win_local_copy_cat in (6, 9) and canon_lut is not None and sf > 0 and L >= 2:
                c_seg = np.array(cats_mmap[a_lo + sf:a_hi], dtype=np.uint8, copy=True)
                copy_rel = np.flatnonzero(c_seg == 7)
                if len(copy_rel) > 0:
                    w_pos = copy_rel + sf
                    valid_cp = w_pos >= 1
                    if np.any(valid_cp):
                        copy_rel = copy_rel[valid_cp]
                        i_copy = (w_pos[valid_cp] - 1).astype(np.int64)
                        c_ids = canon_lut[ids[pos:pos + L]]
                        bg_w = (c_ids[:-1] << 24) | c_ids[1:]
                        uniq_k, inv_k = np.unique(bg_w[i_copy], return_inverse=True)
                        U = len(uniq_k)
                        idx_w = np.searchsorted(uniq_k, bg_w)
                        hit_w = (idx_w < U) & (uniq_k[np.minimum(idx_w, U - 1)] == bg_w)
                        q_w = np.flatnonzero(hit_w)
                        first_q = np.full(U, L + 1, dtype=np.int64)
                        if len(q_w) > 0:
                            np.minimum.at(first_q, idx_w[q_w], q_w)
                        c_seg[copy_rel[first_q[inv_k] >= i_copy]] = np.uint8(win_local_copy_cat)
                cats[pos + sf:pos + L] = c_seg
            elif orphan_damp and sf > 0 and orphan_prefix > sf:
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
        ctx_warmup: int = 8192,
        extra_reservoir=None,
        pb_ctrl=None,
        win_local_copy_cat: int = 0,
        canon_lut: np.ndarray = None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.ctx_warmup = int(ctx_warmup)
        self.extra_reservoir = extra_reservoir
        self.pb_ctrl = pb_ctrl
        self.win_local_copy_cat = int(win_local_copy_cat)
        self.canon_lut = canon_lut
        self.rank = int(rank)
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
        self.consumed_prim_bins = 0
        self.consumed_extra_bins = 0
        self._last_cursor = (self._init_ep, self.ep_step / float(max(1, n_ep_steps)))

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
        if self.extra_reservoir is not None:
            return self._last_cursor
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
        p_idx = self.ep_step * self.bl
        T = self.T
        rng_mix = np.random.default_rng((self.data_seed, 918273, T, self.rank))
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
                step_prim = 0
                step_extra = 0
                p_ex = float(self.pb_ctrl.cur_p_extra) if (self.pb_ctrl is not None and self.extra_reservoir is not None) else 0.0
                for j in range(self.bl):
                    ex_bin = None
                    if p_ex > 0.0 and float(rng_mix.random()) < p_ex:
                        ex_bin = self.extra_reservoir.try_assemble_bin(
                            T, self.bos_id, self.eos_id,
                            ctx_warmup=self.ctx_warmup,
                            orphan_damp=self.orphan_damp,
                            orphan_prefix=self.orphan_prefix,
                        )
                    if ex_bin is not None:
                        ids_1d, cats_1d, elig_1d = ex_bin
                        step_extra += 1
                    else:
                        n_ep_loc = self.n_ep_steps * self.bl
                        if p_idx >= n_ep_loc:
                            ep += 1
                            p_idx = 0
                            self._load_epoch(ep)
                            n_ep_loc = self.n_ep_steps * self.bl
                        p_step = p_idx // self.bl
                        p_rem = p_idx % self.bl
                        b_idx = int(self._perm[p_step * self.B + self.lo + p_rem])
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                            orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                            win_local_copy_cat=self.win_local_copy_cat, canon_lut=self.canon_lut,
                        )
                        p_idx += 1
                        step_prim += 1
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

                n_ep_loc = max(1, self.n_ep_steps * self.bl)
                if p_idx >= n_ep_loc:
                    ep_after, frac_after = ep + 1, 0.0
                else:
                    ep_after, frac_after = ep, (p_idx // self.bl) / float(max(1, self.n_ep_steps))
                item = (slot_idx, cu_len, mx, step_prim, step_extra, ep_after, frac_after)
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
        slot_idx, cu_len, mx, step_prim, step_extra, ep_after, frac_after = item
        self.consumed_prim_bins += int(step_prim)
        self.consumed_extra_bins += int(step_extra)
        self._last_cursor = (int(ep_after), float(frac_after))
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
    lr_sched: str = "wsd",
):
    """Continuous clock-fraction WSD / WSD-AIR (`arXiv:2610.40362`, `f(u) = 1.5*(1+8u)^(-1/2) - 0.5`)
    + smooth SDE critical-batch compensation (`R_B ** crit_batch_exp`) + target annealing + LR-locked MomCooldown.
    """
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
        f_decay = 1.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        if lr_sched == "wsd_air":
            f_decay = max(0.0, min(1.0, 1.5 * ((1.0 + 8.0 * cd_prog) ** -0.5) - 0.5))
        else:
            f_decay = 1.0 - cd_prog
        wsd_f = max(min_lr_frac, min_lr_frac + (1.0 - min_lr_frac) * f_decay)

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

    mom_cd_frac = (1.0 - f_decay) if mom_cooldown else 0.0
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
) -> tuple[float, int]:
    """Exact distributed `<tool_args>` BPB (`cats in {6, 7}`) at native `T=32,768, stride=16,384` (~0.3s on 8xH100)."""
    docs_list = list(eval_docs)
    if not docs_list:
        return 99.0, 0
    device = model.embed.weight.device
    was_training = model.training
    model.eval()
    try:
        T = int(model.c["seq_len"])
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
        hb = getattr(model, "head_bias", None)
        hb_f32 = hb.detach().float().unsqueeze(0) if hb is not None else None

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
                    ids = torch.from_numpy(ids_np).to(device)
                    cu, mx = M.doc_boundaries(ids[None], eos_id=eos_id)
                    with M.uncompiled_blocks():
                        h = model.hidden(ids, cu, mx)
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
                        if hb_f32 is not None:
                            logits = logits + hb_f32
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
def calibrate_head_temp_split_oos(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    eval_docs,
    rank: int,
    world: int,
    inv_taus=(0.76, 0.80, 0.84, 0.87, 0.90, 0.93, 0.95, 0.97, 1.00, 1.02, 1.05, 1.08),
    use_2d_lp: bool = False,
    use_id_inv_tau: bool = False,
) -> dict:
    """Single-forward 50/50 split OOS readout calibration (`1/tau*`, optional `2D_LP (1/tau*, alpha_b*)`, and optional
    strictly causal Empirical-Bayes `id_inv_tau[ids[t]]`, `0.000s` inference overhead).
    """
    docs_list = list(eval_docs)
    alpha_bs = (0.70, 0.85, 1.00, 1.15, 1.30) if use_2d_lp else (1.00,)
    grid = [(float(it), float(ab)) for it in inv_taus for ab in alpha_bs]
    K = len(grid)
    if len(docs_list) < 4 or K == 0:
        return {"enabled": True, "accepted": False, "inv_tau": 1.0, "alpha_b": 1.0, "reason": "too_few_docs"}
    device = model.embed.weight.device
    was_training = model.training
    model.eval()
    try:
        T = int(model.c["seq_len"])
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
        hb = getattr(model, "head_bias", None)
        hb_1d = hb.detach().float() if hb is not None else None
        has_hb = (hb_1d is not None) and bool(float(hb_1d.abs().max().item()) > 1e-8)
        if not has_hb and use_2d_lp:
            grid = [(float(it), 1.0) for it in inv_taus]
            K = len(grid)
        hb_f32 = hb_1d.unsqueeze(0) if has_hb else None

        nll_cal = [0.0] * K
        nll_ver = [0.0] * K
        bytes_cal = 0
        bytes_ver = 0
        cached_ver_chunks = [] if use_id_inv_tau else None
        V = int(ctok.vocab_size)
        id_G_cal = torch.zeros(V, dtype=torch.float64, device=device) if use_id_inv_tau else None
        id_H_cal = torch.zeros(V, dtype=torch.float64, device=device) if use_id_inv_tau else None
        cached_cal_chunks = [] if use_id_inv_tau else None

        for g_pos in range(rank, len(docs_list), world):
            doc = docs_list[g_pos]
            is_ver = (g_pos & 1) == 1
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
                    ids = torch.from_numpy(ids_np).to(device)
                    cu, mx = M.doc_boundaries(ids[None], eos_id=eos_id)
                    with M.uncompiled_blocks():
                        h = model.hidden(ids, cu, mx)
                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    u_ix = ids.index_select(0, q_ix)
                    tgt = ids.index_select(0, q_ix + 1)
                    for c0 in range(0, len(q_ix), 512):
                        qc = q_ix[c0 : c0 + 512]
                        uc = u_ix[c0 : c0 + 512]
                        tc = tgt[c0 : c0 + 512]
                        hq = h.index_select(0, qc)
                        if use_fp32_mm:
                            logits_ctx = torch.mm(hq.to(torch.bfloat16), W_bf16_t, out_dtype=torch.float32)
                        else:
                            logits_ctx = hq.float() @ W_fp32_t
                        tgt_ctx_sum = float(logits_ctx.gather(1, tc[:, None])[:, 0].sum().item())
                        tgt_b_sum = float(hb_1d.index_select(0, tc).sum().item()) if has_hb else 0.0
                        acc = nll_ver if is_ver else nll_cal
                        for k_i, (itau, ab) in enumerate(grid):
                            scaled_logits = (
                                logits_ctx * itau + hb_f32 * ab
                                if hb_f32 is not None
                                else logits_ctx * itau
                            )
                            lse_k = torch.logsumexp(scaled_logits, dim=-1)
                            acc[k_i] += float(lse_k.sum().item()) - (itau * tgt_ctx_sum + ab * tgt_b_sum)
                        if use_id_inv_tau:
                            item = (hq.detach().cpu(), uc.detach().cpu(), tc.detach().cpu())
                            if is_ver:
                                cached_ver_chunks.append(item)
                            else:
                                cached_cal_chunks.append(item)
                    b_cnt = int(pb_lens[ids_np[q_pos_np + 1]].sum())
                    if is_ver:
                        bytes_ver += b_cnt
                    else:
                        bytes_cal += b_cnt
                if hi >= n:
                    break
                prev_hi = hi
                lo += S

        vec = torch.tensor(nll_cal + nll_ver + [float(bytes_cal), float(bytes_ver)], dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        vals = vec.tolist()
        bc = int(round(vals[2 * K]))
        bv = int(round(vals[2 * K + 1]))
        if bc <= 0 or bv <= 0:
            return {"enabled": True, "accepted": False, "inv_tau": 1.0, "alpha_b": 1.0, "reason": "zero_bytes"}
        ln2 = math.log(2.0)
        bpb_c = [vals[k_i] / (ln2 * float(bc)) for k_i in range(K)]
        bpb_v = [vals[K + k_i] / (ln2 * float(bv)) for k_i in range(K)]
        idx_one = min(range(K), key=lambda k_i: abs(grid[k_i][0] - 1.0) + abs(grid[k_i][1] - 1.0))
        best_k = min(range(K), key=lambda k_i: bpb_c[k_i])
        dc = bpb_c[best_k] - bpb_c[idx_one]
        dv = bpb_v[best_k] - bpb_v[idx_one]
        accepted = (best_k != idx_one) and (dc <= -5e-5) and (dv <= -5e-5)
        chosen_itau, chosen_ab = grid[best_k] if accepted else (1.0, 1.0)
        if accepted:
            model.lm_head.weight.data.mul_(chosen_itau)
            if has_hb and abs(chosen_ab - 1.0) > 1e-6:
                model.head_bias.data.mul_(chosen_ab)

        id_tau_accepted = False
        id_tau_dv = 0.0
        if use_id_inv_tau:
            W_s1 = W * float(chosen_itau)
            W_s1_bf16_t = W_s1.to(torch.bfloat16).t() if use_fp32_mm else None
            W_s1_fp32_t = None if use_fp32_mm else W_s1.float().t()
            hb_s1 = (hb_1d * float(chosen_ab)).unsqueeze(0) if has_hb else None
            for hq_cpu, uc_cpu, tc_cpu in cached_cal_chunks:
                hq_g = hq_cpu.to(device)
                uc_g = uc_cpu.to(device)
                tc_g = tc_cpu.to(device)
                c_mat = (
                    torch.mm(hq_g.to(torch.bfloat16), W_s1_bf16_t, out_dtype=torch.float32)
                    if use_fp32_mm
                    else (hq_g.float() @ W_s1_fp32_t)
                )
                z_mat = c_mat + hb_s1 if hb_s1 is not None else c_mat
                probs = torch.softmax(z_mat, dim=-1)
                ec = (probs * c_mat).sum(dim=-1)
                ec2 = (probs * c_mat.square()).sum(dim=-1)
                cy = c_mat.gather(1, tc_g[:, None])[:, 0]
                gq = (ec - cy).to(torch.float64)
                hq_curv = (ec2 - ec.square()).clamp(min=0.0).to(torch.float64)
                id_G_cal.index_add_(0, uc_g, gq)
                id_H_cal.index_add_(0, uc_g, hq_curv)
            gh_cat = torch.stack([id_G_cal, id_H_cal], dim=0)
            if world > 1 and dist.is_initialized():
                dist.all_reduce(gh_cat, op=dist.ReduceOp.SUM)
            delta_u = (-gh_cat[0] / (gh_cat[1] + 40.0)).clamp(-0.15, 0.15).to(torch.float32)
            tau_vec = 1.0 + delta_u

            ver_base_nll = 0.0
            ver_new_nll = 0.0
            for hq_cpu, uc_cpu, tc_cpu in cached_ver_chunks:
                hq_g = hq_cpu.to(device)
                uc_g = uc_cpu.to(device)
                tc_g = tc_cpu.to(device)
                c_mat = (
                    torch.mm(hq_g.to(torch.bfloat16), W_s1_bf16_t, out_dtype=torch.float32)
                    if use_fp32_mm
                    else (hq_g.float() @ W_s1_fp32_t)
                )
                z0 = c_mat + hb_s1 if hb_s1 is not None else c_mat
                ver_base_nll += float((torch.logsumexp(z0, dim=-1) - z0.gather(1, tc_g[:, None])[:, 0]).sum().item())
                su = tau_vec.index_select(0, uc_g).unsqueeze(-1)
                z1 = c_mat * su + hb_s1 if hb_s1 is not None else c_mat * su
                ver_new_nll += float((torch.logsumexp(z1, dim=-1) - z1.gather(1, tc_g[:, None])[:, 0]).sum().item())
            v_chk = torch.tensor([ver_base_nll, ver_new_nll], dtype=torch.float64, device=device)
            if world > 1 and dist.is_initialized():
                dist.all_reduce(v_chk, op=dist.ReduceOp.SUM)
            id_tau_dv = (float(v_chk[1].item()) - float(v_chk[0].item())) / (ln2 * float(bv))
            if id_tau_dv <= -5e-5:
                id_tau_accepted = True
                model.id_inv_tau.data.copy_(tau_vec)
                model.has_id_inv_tau.fill_(1)
                model._use_id_inv_tau = True

        return {
            "enabled": True,
            "accepted": bool(accepted),
            "inv_tau": round(chosen_itau, 4),
            "alpha_b": round(chosen_ab, 4),
            "cand_inv_tau": round(grid[best_k][0], 4),
            "cand_alpha_b": round(grid[best_k][1], 4),
            "delta_cal_bpb": round(dc, 6),
            "delta_ver_bpb": round(dv, 6),
            "id_inv_tau_accepted": bool(id_tau_accepted),
            "id_inv_tau_ver_delta_bpb": round(id_tau_dv, 6),
            "cal_bytes": int(bc),
            "ver_bytes": int(bv),
        }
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
    orphan_scale: float,
    rank: int,
    world: int,
    device: torch.device,
    lw_cat_weights: np.ndarray | None = None,
    mix_alpha: float = 0.85,
    mix_eps: float = 0.20,
    doc_weights: np.ndarray | None = None,
) -> tuple[torch.Tensor, dict]:
    """Sharded zero-rank0-branch non-holdout `/data/train` log-marginal bias (`Rule 2`: zero eval-split or holdout leak)."""
    t0 = time.perf_counter()
    V = int(vocab_size)
    if mode == "none" or len(offs) == 0 or V <= 0:
        return torch.zeros(V, dtype=torch.float32, device=device), {"mode": "none", "elapsed_s": 0.0}

    cw_ao = np.zeros(256, dtype=np.float32)
    cw_ao[6] = 1.0
    cw_ao[7] = 1.0
    cw_ao[9] = float(orphan_scale)

    if mode == "mix":
        cw_lw = np.zeros(256, dtype=np.float32)
        if lw_cat_weights is not None and len(lw_cat_weights) > 0:
            k_lw = min(256, len(lw_cat_weights))
            cw_lw[:k_lw] = np.asarray(lw_cat_weights[:k_lw], dtype=np.float32)
        else:
            cw_lw[:10] = np.array([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42, 0.96 * float(orphan_scale)], dtype=np.float32)
    elif mode == "args_only":
        cw = cw_ao
    else:
        cw = np.ones(256, dtype=np.float32)

    n_docs = len(offs)
    valid_docs = [d for d in range(n_docs) if d not in train_excl_set]
    if doc_weights is not None and len(doc_weights) == n_docs and valid_docs:
        dw_arr = np.maximum(np.asarray(doc_weights, dtype=np.float32), 0.0)
        if float(dw_arr[valid_docs].sum()) <= 0.0:
            dw_arr = None
    else:
        dw_arr = None
    w_sz = max(1, int(world))
    lo_i = (len(valid_docs) * int(rank)) // w_sz
    hi_i = (len(valid_docs) * (int(rank) + 1)) // w_sz
    my_docs = valid_docs[lo_i:hi_i]

    intervals = []
    if my_docs:
        ia = ib = my_docs[0]
        for d in my_docs[1:]:
            if d == ib + 1:
                ib = d
            else:
                intervals.append((ia, ib + 1))
                ia = ib = d
        intervals.append((ia, ib + 1))

    cnt = np.zeros(V, dtype=np.float64)
    cnt_lw = np.zeros(V, dtype=np.float64) if mode == "mix" else None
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
                starts = np.asarray(offs[d_lo:d_hi, 0], dtype=np.int64) - p0
                eos_mask = t_sl == int(eos_id)
                tok_dw = None
                if dw_arr is not None:
                    doc_lens = np.maximum(0, np.asarray(offs[d_lo:d_hi, 1] - offs[d_lo:d_hi, 0], dtype=np.int64))
                    if int(doc_lens.sum()) == (p1 - p0):
                        tok_dw = np.repeat(dw_arr[d_lo:d_hi], doc_lens)
                if mode == "mix":
                    w_ao = cw_ao[c_sl].copy()
                    if tok_dw is not None:
                        w_ao *= tok_dw
                    w_ao[starts] = 0.0
                    w_ao[eos_mask] = 0.0
                    cnt += np.bincount(t_sl, weights=w_ao, minlength=V)
                    w_lw = cw_lw[c_sl].copy()
                    if tok_dw is not None:
                        w_lw *= tok_dw
                    w_lw[starts] = 0.0
                    w_lw[eos_mask] = 0.0
                    cnt_lw += np.bincount(t_sl, weights=w_lw, minlength=V)
                else:
                    w_sl = cw[c_sl].copy()
                    if tok_dw is not None:
                        w_sl *= tok_dw
                    w_sl[starts] = 0.0
                    w_sl[eos_mask] = 0.0
                    cnt += np.bincount(t_sl, weights=w_sl, minlength=V)
            d_lo = d_hi

    if mode == "mix":
        both_t = torch.from_numpy(np.stack([cnt, cnt_lw], axis=0)).to(device=device, dtype=torch.float64)
        if w_sz > 1 and dist.is_initialized():
            dist.all_reduce(both_t, op=dist.ReduceOp.SUM)
        both_np = both_t.cpu().numpy()
        cnt = both_np[0]
        cnt_lw = both_np[1]
        tot_ao = float(cnt.sum())
        tot_lw = float(cnt_lw.sum())
        if tot_ao <= 0.0 and tot_lw <= 0.0:
            return torch.zeros(V, dtype=torch.float32, device=device), {
                "mode": mode,
                "reason": "zero_mass",
                "elapsed_s": round(time.perf_counter() - t0, 4),
            }
        alpha = max(0.0, min(1.0, float(mix_alpha)))
        eps = max(1e-6, min(0.99, float(mix_eps)))
        p_ao = (cnt / tot_ao) if tot_ao > 0.0 else (np.ones(V, dtype=np.float64) / float(V))
        p_lw = (cnt_lw / tot_lw) if tot_lw > 0.0 else p_ao
        p_emp = ((1.0 - alpha) * p_lw + alpha * p_ao) if tot_ao > 0.0 else p_lw
        probs = (1.0 - eps) * p_emp + (eps / float(V))
        b_raw = np.log(np.maximum(probs, 1e-12))
        if center_mode == "lse0":
            m_raw = float(b_raw.max())
            shift = m_raw + math.log(float(np.exp(b_raw - m_raw).sum()))
        else:
            shift = float(b_raw.mean(dtype=np.float64))
        b_out = (b_raw - shift).astype(np.float32)
        m_max = float(b_out.max())
        lse_val = m_max + math.log(float(np.exp(b_out.astype(np.float64) - m_max).sum()))
        info = {
            "mode": mode,
            "center": center_mode,
            "alpha": round(alpha, 3),
            "eps": round(eps, 3),
            "used_docs": int(len(valid_docs)),
            "tot_ao": round(tot_ao, 1),
            "tot_lw": round(tot_lw, 1),
            "nonzero_ao": int(np.sum(cnt > 0)),
            "nonzero_lw": int(np.sum(cnt_lw > 0)),
            "min": round(float(b_out.min()), 4),
            "max": round(float(b_out.max()), 4),
            "mean": round(float(b_out.mean(dtype=np.float64)), 4),
            "lse": round(float(lse_val), 6),
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }
        return torch.from_numpy(b_out).to(device=device, dtype=torch.float32).contiguous(), info

    cnt_t = torch.from_numpy(cnt).to(device=device, dtype=torch.float64)
    if w_sz > 1 and dist.is_initialized():
        dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
    cnt = cnt_t.cpu().numpy()

    tot_mass = float(cnt.sum())
    if tot_mass <= 0.0:
        return torch.zeros(V, dtype=torch.float32, device=device), {
            "mode": mode,
            "reason": "zero_mass",
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }

    mpt = max(1e-3, float(mass_per_tok))
    scaled = cnt * ((mpt * float(V)) / tot_mass)
    b_raw = np.log(scaled + 1.0)
    if center_mode == "lse0":
        shift = math.log((mpt + 1.0) * float(V))
    else:
        shift = float(b_raw.mean(dtype=np.float64))
    b_out = (b_raw - shift).astype(np.float32)
    m_max = float(b_out.max())
    lse_val = m_max + math.log(float(np.exp(b_out.astype(np.float64) - m_max).sum()))
    info = {
        "mode": mode,
        "center": center_mode,
        "mass_per_tok": mpt,
        "used_docs": int(len(valid_docs)),
        "tot_mass": round(tot_mass, 1),
        "nonzero_vocab": int(np.sum(cnt > 0)),
        "min": round(float(b_out.min()), 4),
        "max": round(float(b_out.max()), 4),
        "mean": round(float(b_out.mean(dtype=np.float64)), 4),
        "lse": round(float(lse_val), 6),
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }
    return torch.from_numpy(b_out).to(device=device, dtype=torch.float32).contiguous(), info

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
    eot_id = getattr(tagger, "eot_id", None) if tagger is not None else None
    if end_u <= 0:
        if eot_id is not None:
            eots = np.flatnonzero(head == eot_id)
            end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
        else:
            end_u = min(len(head), 512)
    start_u = 0
    if eot_id is not None and end_u > 1:
        e0 = np.flatnonzero(head[:end_u] == eot_id)
        if len(e0) >= 1 and int(e0[0]) + 1 < end_u:
            start_u = int(e0[0]) + 1
    ph = int.from_bytes(hashlib.blake2b(head[start_u:end_u].tobytes(), digest_size=8).digest(), "little")
    sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
    sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
    return np.uint64(ph), np.uint64(sh)


def _fused_worker_pass1(task):
    w_id, d0, d1 = task
    src_toks, src_offs, src_dec, ctok, tagger, doc_indices, tmp_dir, hold_src_set = _FUSED_SETUP_CTX
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    tok_sh_path = os.path.join(tmp_dir, f"tok_{w_id}.u16")
    cat_sh_path = os.path.join(tmp_dir, f"cat_{w_id}.u8")
    n_slice = max(0, d1 - d0)
    lens = np.empty(n_slice, dtype=np.int64)
    phs = np.empty(n_slice, dtype=np.uint64)
    shs = np.empty(n_slice, dtype=np.uint64)
    ucrcs = np.zeros(n_slice, dtype=np.uint32)
    repo_fbs = [""] * n_slice

    enc = worker_encoder(ctok)
    raw_core = getattr(ctok._enc, "encode_to_numpy", None)
    has_sys_macro = bool(getattr(ctok, "system_bodies", None)) and (raw_core is not None)
    tok_buf = []
    cat_buf = []
    buf_toks = 0
    with open(tok_sh_path, "wb") as f_tok, open(cat_sh_path, "wb") as f_cat:
        for k_loc, g_idx in enumerate(range(d0, d1)):
            src_idx = int(doc_indices[g_idx])
            slo, shi = int(src_offs[src_idx, 0]), int(src_offs[src_idx, 1])
            s, hb, he = src_dec.decode_body(src_toks, slo, shi)
            repo_fbs[k_loc] = _extract_repo_name_str(s) if s else ""
            ucrcs[k_loc] = np.uint32(ER.compute_user_crc(s)) if s else np.uint32(0)
            if not s:
                ids_body = []
            elif has_sys_macro and (src_idx % 20 == 13) and (src_idx not in hold_src_set):
                try:
                    ids_body = raw_core(s, allowed_special="all")
                except UnicodeEncodeError:
                    ids_body = enc(s)
            else:
                ids_body = enc(s)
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
    return w_id, lens, phs, shs, repo_fbs, ucrcs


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
    k_cal_split: int,
    k_val: int,
    seed: int,
    seq_len: int,
    prev_fit=None,
    prev_val=None,
):
    """Selects (or refines on metadata hot-swap) strictly repo-disjoint `cal_split_docs`, `val_eval_docs`, and `train_excl`."""
    n = len(offs)
    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)

    if prev_fit is None and prev_val is None:
        k_tot = max(0, int(k_cal_split) + int(k_val))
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
        fit_docs = sorted(fit_cands[:int(k_cal_split)])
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
    data_abs = os.path.abspath(args.data)
    train_dir = data_abs if os.path.isfile(os.path.join(data_abs, "tokens.bin")) else os.path.join(data_abs, "train")
    parent_data = os.path.dirname(train_dir)
    tok_src_path = M.resolve_tokenizer_path(
        os.path.join(data_abs, "tokenizer", "tokenizer.json"),
        os.path.join(data_abs, "tokenizer.json"),
        os.path.join(parent_data, "tokenizer", "tokenizer.json"),
        os.path.join(parent_data, "tokenizer.json"),
        data_abs,
        parent_data,
    )
    ready_flag = os.path.join(args.out, "_setup_ready.json")

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        if os.path.exists(ready_flag):
            try:
                os.unlink(ready_flag)
            except OSError:
                pass
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)

        # 1. Launch streaming metadata scanner IMMEDIATELY in background
        n_total = len(src_offs)
        n_cpu_pre = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers_pre = min(64, max(1, n_cpu_pre - 2))
        is_smoke_setup = ((0 < args.max_steps <= 16) or (0.0 < args.target_train_wall <= 120.0)) and args.seq_len < 8192
        smoke_meta_lines = (
            min(n_total, max(512, args.max_steps * args.batch * 20))
            if (is_smoke_setup and not args.sub10)
            else (min(n_total, 2048) if (is_smoke_setup and args.sub10) else 0)
        )
        if smoke_meta_lines > 0 and not args.sub10:
            # Use contiguous prefix in smoke tests so `smoke_meta_lines` covers `doc_indices` 1-to-1
            smoke_contig_n = min(n_total, max(192, args.max_steps * args.batch * 10))
            smoke_meta_lines = max(smoke_meta_lines, smoke_contig_n)
        else:
            smoke_contig_n = 0
        meta_scanner = AsyncMetadataScanner(
            train_dir, n_total, timeout_s=args.meta_timeout_s, max_lines=smoke_meta_lines
        )

        if args.sub10:
            raw_m0, _, _ = meta_scanner.try_join(max_wait_s=0.05, force_kill=False)
            if raw_m0 is not None:
                res_f0, repos_f0, _ = raw_m0
            else:
                res_f0 = None
                scan_cap = smoke_meta_lines if smoke_meta_lines > 0 else 0
                repos_f0 = fast_scan_repo_keys_parallel(
                    src_toks, src_offs, src_dec, n_workers=n_workers_pre, max_docs=scan_cap
                )
            sub10_src = [
                i for i, rk in enumerate(repos_f0)
                if rk and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
            ]
            if not sub10_src:
                sub10_src = [i for i in range(n_total) if (i % 10) == 0]
            if is_smoke_setup:
                sub10_src = sub10_src[:min(len(sub10_src), max(64, args.max_steps * args.batch * 8))]

            sub10_set = set(sub10_src)
            sub10_repos = {repos_f0[i] for i in sub10_src if repos_f0 and repos_f0[i]} if repos_f0 else set()
            val_src_sub10 = []
            k_base_s10 = (
                (min(4, max(2, len(sub10_src) // 16)) if (0 < args.max_steps <= 16) else int(args.val_docs))
                if (args.val_docs > 0 or args.swa_enable or args.pema_enable)
                else 0
            )
            k_v_s10 = (2 * k_base_s10) if (k_base_s10 >= 4 and args.head_temp_cal) else k_base_s10
            if k_v_s10 > 0 and n_total > len(sub10_src):
                rng_vs = np.random.default_rng((args.seed, 77119))
                cand_non = [
                    i for i in range(n_total)
                    if i not in sub10_set
                    and (not repos_f0 or (repos_f0[i] and repos_f0[i] not in sub10_repos))
                    and (res_f0 is None or int(res_f0[i]) == 1)
                    and 512 <= int(src_offs[i, 1] - src_offs[i, 0]) <= 49152
                ]
                if len(cand_non) < k_v_s10:
                    cand_non = [i for i in range(n_total) if i not in sub10_set]
                rng_vs.shuffle(cand_non)
                seen_vr = set()
                for ci in cand_non:
                    rk_c = repos_f0[ci] if repos_f0 else ""
                    if rk_c and rk_c in seen_vr:
                        continue
                    if rk_c:
                        seen_vr.add(rk_c)
                    val_src_sub10.append(int(ci))
                    if len(val_src_sub10) >= k_v_s10:
                        break

            pre_hold_src = set()
            hold_src_for_retok = set(int(x) for x in val_src_sub10)
            allowed_fit_src = sub10_src
            sub10_doc_indices = np.asarray(sub10_src + val_src_sub10, dtype=np.int64)
            sub10_info = {
                "enabled": True,
                "n_sub10": int(len(sub10_src)),
                "n_val_extra": int(len(val_src_sub10)),
                "n_sub10_repos": int(len(sub10_repos)),
            }
            extra_prober = ER.AsyncExtraProber(
                train_dir, src_toks, src_offs, src_dec,
                exclude_src_set=None, allowed_src_indices=sub10_src, extra_mode=args.extra_mode,
            )
        else:
            pre_hold_src = set()
            if (args.val_docs > 0 or args.swa_enable) and n_total >= 128:
                raw_m0, _, _ = meta_scanner.try_join(max_wait_s=0.05, force_kill=False)
                if raw_m0 is not None:
                    repos_f0 = raw_m0[1]
                else:
                    scan_cap = smoke_meta_lines if smoke_meta_lines > 0 else 0
                    repos_f0 = fast_scan_repo_keys_parallel(
                        src_toks, src_offs, src_dec, n_workers=n_workers_pre, max_docs=scan_cap
                    )
                rc_f0 = collections.Counter(r for r in repos_f0 if r)
                sing_cands = [
                    i for i, rk in enumerate(repos_f0)
                    if rk and rc_f0[rk] == 1 and 512 <= int(src_offs[i, 1] - src_offs[i, 0]) <= 65536
                ]
                rng_h = np.random.default_rng((args.seed, 9911))
                if len(sing_cands) >= 64:
                    rng_h.shuffle(sing_cands)
                    pre_hold_src = set(int(x) for x in sing_cands[:min(160, len(sing_cands))])
                else:
                    cand_pool = rng_h.choice(n_total, size=min(160, n_total // 8), replace=False)
                    pre_hold_src = set(int(x) for x in cand_pool)
            hold_src_for_retok = pre_hold_src
            allowed_fit_src = None
            sub10_doc_indices = None
            sub10_info = {"enabled": False, "n_sub10": 0, "n_val_extra": 0, "n_sub10_repos": 0}
            extra_prober = ER.AsyncExtraProber(
                train_dir, src_toks, src_offs, src_dec,
                exclude_src_set=pre_hold_src, allowed_src_indices=None, extra_mode=args.extra_mode,
            )

        # 2. Fit IsoHomoCopyTikTok + SystemBodyMacro BPE across all 96 CPU cores
        t_tok0 = time.perf_counter()
        ctok = fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            exclude_src_set=pre_hold_src,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
            allowed_src_indices=allowed_fit_src,
            use_sys_macro=bool(args.sys_macro),
        )
        ctok.save(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 9-cat pretag + hashes`
        t_retok0 = time.perf_counter()
        tagger = ToolArgsTokenTagger(ctok)
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers = min(64, max(1, n_cpu - 2))

        if sub10_doc_indices is not None:
            doc_indices = sub10_doc_indices
            n_use = len(doc_indices)
            cal_mb_s = 0.0
        elif is_smoke_setup:
            n_use = smoke_contig_n if smoke_contig_n > 0 else min(n_total, max(192, args.max_steps * args.batch * 10))
            cal_mb_s = 0.0
            doc_indices = np.arange(n_use, dtype=np.int64)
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
        _FUSED_SETUP_CTX = (src_toks, src_offs, src_dec, ctok, tagger, doc_indices, tmp_dir, hold_src_for_retok)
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
        user_crcs = np.concatenate([r[5] for r in res_p1]) if res_p1 else np.zeros(0, dtype=np.uint32)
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
        np.save(os.path.join(tmp_dir, "user_crcs.npy"), user_crcs)

        retok_s = round(time.perf_counter() - t_retok0, 2)
        extra_probe = extra_prober.join(timeout_s=15.0)
        with open(os.path.join(tmp_dir, "extra_probe.json"), "w", encoding="utf-8") as f_ep:
            json.dump(extra_probe, f_ep)
        with open(os.path.join(tmp_dir, "sub10_info.json"), "w", encoding="utf-8") as f_s10:
            json.dump(sub10_info, f_s10)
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
            "sub10": sub10_info,
            "extra_probe": {
                "enabled": bool(extra_probe.get("enabled")),
                "mode": extra_probe.get("mode", args.extra_mode),
                "probe_s": extra_probe.get("probe_s", 0.0),
                "subsets": [s["name"] for s in extra_probe.get("subsets", [])],
                "rejected": extra_probe.get("rejected", []),
            },
        }
        tmp_flag = ready_flag + f".tmp.{os.getpid()}"
        with open(tmp_flag, "w", encoding="utf-8") as f_rf:
            json.dump(ready_info, f_rf)
        os.replace(tmp_flag, ready_flag)
    else:
        src_toks = src_offs = src_dec = None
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
        with open(os.path.join(tmp_dir, "extra_probe.json"), "r", encoding="utf-8") as f_ep:
            extra_probe = json.load(f_ep)
        with open(os.path.join(tmp_dir, "sub10_info.json"), "r", encoding="utf-8") as f_s10:
            sub10_info = json.load(f_s10)

    toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(total_toks,))
    cats_mmap = np.memmap(os.path.join(tmp_dir, "merged_cats.u8"), dtype=np.uint8, mode="r", shape=(total_toks,))
    return (
        tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
        toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
        repo_fb_list, meta_scanner, tmp_dir, ready_info, extra_probe, sub10_info,
    )


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def _run_main():
    t_wall0 = _T0_PROC
    t_start_epoch = time.time()
    args = parse()
    use_ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    meta_scanner = None
    extra_reservoir = None
    loader = None
    _run_ok = False
    try:
        # 1-3. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL!
        try:
            (
                tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
                toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
                repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats, extra_probe, sub10_info,
            ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        except Exception as setup_exc:
            if rank == 0:
                try:
                    os.makedirs(args.out, exist_ok=True)
                    err_flag = os.path.join(args.out, "_setup_ready.json")
                    tmp_ef = err_flag + f".err.{os.getpid()}"
                    with open(tmp_ef, "w", encoding="utf-8") as f_ef:
                        json.dump({"ts": time.time(), "error": repr(setup_exc)}, f_ef)
                    os.replace(tmp_ef, err_flag)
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
        force_preflight = (device.type == "cuda") or (os.environ.get("NANOTB_FORCE_PREFLIGHT") == "1")
        use_fourier_eff = bool(args.attn_fourier)
        fourier_check_err = 0.0
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if force_preflight and use_fourier_eff:
            try:
                ok_f, fourier_check_err = IAFO.self_check(
                    device,
                    N=8192 if device.type == "cuda" else 256,
                    H=int(args.heads),
                    KV=int(args.kv_heads),
                    HD=int(args.head_dim),
                    d_rel=int(args.d_rel),
                    rel_ext=int(args.rel_extent),
                    near=int(args.fourier_near),
                    nfreq=int(args.fourier_nfreq),
                    dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                )
            except Exception as ex_f:
                ok_f, fourier_check_err = False, float("inf")
                if rank == 0:
                    print(f"[fourier] self_check exception ({ex_f}); falling back to inkling_attn_fused", flush=True)
            if use_ddp and dist.is_initialized():
                f_flag = torch.tensor([1 if ok_f else 0], dtype=torch.int32, device=device)
                dist.all_reduce(f_flag, op=dist.ReduceOp.MIN)
                ok_f = bool(f_flag.item() == 1)
            use_fourier_eff = ok_f
            if rank == 0:
                print(
                    f"[fourier] self_check ok={use_fourier_eff} worst_rel_err={fourier_check_err:.4f} "
                    f"(near={args.fourier_near}, nfreq={args.fourier_nfreq})",
                    flush=True,
                )

        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Zero-wait metadata poll + Disjoint Unseen-Repo Holdouts (`val_eval_docs` Split-A + `cal_split_docs` Split-B)
        smoke_small = (
            (0 < args.max_steps <= 16)
            or (0.0 < args.target_train_wall <= 120.0 and args.seq_len < 8192)
            or (len(offs) < 1024 and not sub10_info.get("enabled"))
        )
        if smoke_small:
            k_val_eval = min(4, max(2, len(offs) // 32)) if (args.val_docs > 0 or args.swa_enable or args.pema_enable) else 0
            k_cal_split = k_val_eval if (args.head_temp_cal and k_val_eval >= 4) else 0
            k_seen_eval = min(4, max(2, len(offs) // 32)) if args.seen_eval_docs > 0 else 0
        else:
            k_val_eval = int(args.val_docs) if (args.val_docs > 0 or args.swa_enable or args.pema_enable) else 0
            k_cal_split = k_val_eval if (args.head_temp_cal and k_val_eval >= 4) else 0
            k_seen_eval = int(args.seen_eval_docs)

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != int(retok_stats["n_total_docs"]):
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        extra_will_enable = bool(extra_probe.get("enabled") and args.extra_mode != "off")
        sel_mean_q_floor = 0.55 if extra_will_enable else 1e-6
        user_crcs_npz_path = os.path.join(retok_tmp_dir, "prim_user_crcs.npz")
        doc_user_crcs = (
            np.load(os.path.join(retok_tmp_dir, "user_crcs.npy"))
            if (rank == 0 and os.path.isfile(os.path.join(retok_tmp_dir, "user_crcs.npy")))
            else None
        )

        def _write_user_crcs_npz(excl_set: set):
            if doc_user_crcs is None or len(doc_user_crcs) == 0:
                return
            n_u = len(doc_user_crcs)
            excl_idx = [i for i in excl_set if 0 <= i < n_u]
            excl_arr = np.unique(doc_user_crcs[excl_idx]) if excl_idx else np.zeros(0, dtype=np.uint32)
            keep_m = np.ones(n_u, dtype=bool)
            if excl_idx:
                keep_m[excl_idx] = False
            trn_arr = np.unique(doc_user_crcs[keep_m])
            tmp_z = user_crcs_npz_path + f".tmp.{os.getpid()}"
            with open(tmp_z, "wb") as f_z:
                np.savez(f_z, excl_crcs=excl_arr, train_crcs=trn_arr)
            os.replace(tmp_z, user_crcs_npz_path)

        def _extract_repo_sets(act_m, excl_set):
            res_a, repos_a, _ = act_m
            hold_r = sorted({ER.canon_repo_key(repos_a[i]) for i in excl_set if 0 <= i < len(repos_a) and repos_a[i]})
            has_r1 = bool(np.any(res_a == 1))
            prim_r1 = sorted({
                ER.canon_repo_key(repos_a[i]) for i in range(len(repos_a))
                if i not in excl_set and repos_a[i] and ((not has_r1) or int(res_a[i]) == 1)
            })
            return [r for r in hold_r if r], [r for r in prim_r1 if r]

        if rank == 0:
            plan_pkg = None
            try:
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                if int(args.force_hotswap_test) > 0:
                    raw_meta, meta_s, meta_err = None, 0.0, "forced_pending"
                    meta_pending = True
                else:
                    raw_meta, meta_s, meta_err = meta_scanner.try_join(max_wait_s=0.05, force_kill=False)
                    meta_pending = (meta_err == "running")
                if raw_meta is not None:
                    active_meta = _slice_raw_meta(raw_meta)
                else:
                    active_meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))

                if sub10_info.get("enabled"):
                    n_s10 = int(sub10_info["n_sub10"])
                    all_ext_val = list(range(n_s10, len(offs)))
                    if args.head_temp_cal and len(all_ext_val) >= 8:
                        mid_v = len(all_ext_val) // 2
                        val_eval_docs = all_ext_val[:mid_v]
                        cal_split_docs = all_ext_val[mid_v:]
                    else:
                        val_eval_docs = all_ext_val
                        cal_split_docs = []
                    train_excl_set = set(all_ext_val)
                else:
                    cal_split_docs, val_eval_docs, train_excl_set = split_and_guard_holdout_docs(
                        offs, active_meta, prompt_hashes, k_cal_split, k_val_eval, args.seed, args.seq_len
                    )
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, active_meta, prompt_hashes, train_excl_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    mean_q_floor=sel_mean_q_floor,
                    golden_part_tile=bool(args.golden_part_tile),
                )
                sel_stats["meta_pending_s1"] = bool(meta_pending)
                sel_stats["n_cal_split"] = len(cal_split_docs)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                sel_stats["sub10"] = bool(sub10_info.get("enabled"))
                hold_repos_l, prim_res1_repos_l = _extract_repo_sets(active_meta, train_excl_set)
                _write_user_crcs_npz(train_excl_set)
                plan_pkg = (
                    shard_of, n_prompts, eff_shards, cal_split_docs, val_eval_docs, sorted(train_excl_set),
                    p_inc, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending),
                    hold_repos_l, prim_res1_repos_l,
                )
            except Exception as plan_exc:
                traceback.print_exc()
                plan_pkg = ("failed", str(plan_exc))
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if isinstance(plan_pkg, tuple) and len(plan_pkg) == 2 and plan_pkg[0] == "failed":
            raise RuntimeError(f"Rank-0 initial plan setup failed cleanly across all ranks: {plan_pkg[1]}")
        (
            shard_of, n_prompts, eff_shards, cal_split_docs, val_eval_docs, train_excl_list,
            p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending,
            hold_repos_l, prim_res1_repos_l,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)
        seen_eval_docs = pick_seen_eval_docs(offs, p_inc, train_excl_set, k_seen_eval, args.seed, args.seq_len)
        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)]

        n_prim_eff = max(
            1e6,
            float(sel_stats.get("exp_kept_toks", float(sel_stats.get("exp_kept_B", 0.1)) * 1e9)),
        )
        eff_p_max = max(0.84, float(args.extra_p_max)) if sub10_info.get("enabled") else float(args.extra_p_max)
        pb_ctrl = ER.PassBudgetController(
            enabled=extra_will_enable,
            n_prim_eff_toks=n_prim_eff,
            kappa_target=float(args.extra_kappa),
            p_max=eff_p_max,
            t_cd=float(args.extra_t_cd),
            t_zero=float(args.extra_t_zero),
            fixed_p_extra=float(args.extra_fixed_p),
            gate_lo=float(args.extra_gate_lo),
            gate_hi=float(args.extra_gate_hi),
        )
        if pb_ctrl.enabled:
            wcfg_path = os.path.join(retok_tmp_dir, f"extra_worker_cfg_r{rank}.json")
            with open(wcfg_path, "w", encoding="utf-8") as f_wc:
                json.dump(
                    {
                        "custom_tok_path": os.path.join(args.out, "custom_tok.json"),
                        "rank": int(rank),
                        "world": int(world),
                        "probe": extra_probe,
                        "holdout_repos": hold_repos_l,
                        "prim_res1_repos": prim_res1_repos_l,
                        "user_crcs_npz": user_crcs_npz_path,
                    },
                    f_wc,
                )
            extra_reservoir = ER.ExtraSessionReservoir(
                wcfg_path,
                seed=args.seed + rank * 131,
                use_deficit_priority=bool(args.extra_deficit_prio),
                argdense_k=int(args.argdense_k),
                win_prop_alpha=float(args.win_prop_alpha),
            )

        # 5. Build Constant-`N_loc = 32,768` 3-Stage Curriculum (`8192x32 -> 16384x16 -> 32768x8`, `0` recompiles)
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        do_double_b3 = bool(int(args.stage3_double_batch) > 0)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(128, T_final // 4)
            B1 = B_final * 4
            T2 = max(256, T_final // 2)
            B2 = B_final * 2
            T3 = T_final
            B3 = (B_final * 2) if do_double_b3 else B_final
            stages = [
                (T1, B1, float(args.stage1_end)),
                (T2, B2, float(args.stage2_end)),
                (T3, B3, 2.0),
            ]
        else:
            stages = [(T_final, B_final, 2.0)]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

        blk_sz_ar = max(1, int(args.n_layers_per_attn_res_block))
        swa_win = int(args.sliding_window_size)
        layer_windows = [
            -1 if ((l_i + 1) % blk_sz_ar == 0 or l_i == args.layers - 1) else swa_win
            for l_i in range(args.layers)
        ]

        args_blk_sz = 256
        args_blk_ps = (
            build_args_block_prefix(cats_mmap, blk=args_blk_sz)
            if (
                bool(args.one_win_per_sess)
                and not bool(args.golden_part_tile)
                and (float(args.win_prop_alpha) >= 0.0 or int(args.argdense_k) > 1)
            )
            else None
        )

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=layer_windows,
                golden_part_tile=bool(args.golden_part_tile),
                argdense_k=int(args.argdense_k),
                args_blk_ps=args_blk_ps,
                args_blk_sz=args_blk_sz,
                win_prop_alpha=float(args.win_prop_alpha),
            )

        epoch_cache = {}
        for (T_s, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        # 6. Build Unlooped 24L `Inkling 2 Mini` (`loop_num_passes=1`, `5:1` SWA-1024 : Full-32K, SM90 Hopper fused kernels)
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        mcfg = dict(
            M.CONFIG,
            vocab=ctok.vocab_size,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            eot_id=eot_id,
            layers=int(args.layers),
            hidden=int(args.hidden),
            inter=int(args.inter),
            heads=int(args.heads),
            kv_heads=int(args.kv_heads),
            head_dim=int(args.head_dim),
            d_rel=int(args.d_rel),
            rel_extent=int(args.rel_extent),
            sliding_window_size=int(args.sliding_window_size),
            loop_num_passes=int(args.loop_num_passes),
            loop_start=int(args.loop_start),
            loop_end=int(args.loop_end),
            n_layers_per_attn_res_block=int(args.n_layers_per_attn_res_block),
            seq_len=T_final,
            indep_head=bool(args.indep_head),
            emb_sqrtD=bool(args.emb_sqrtD),
            sublayer_scale=bool(args.sublayer_scale),
            attn_out_scale_init=float(args.attn_out_scale_init),
            mlp_out_scale_init=float(args.mlp_out_scale_init),
            use_smear=bool(args.use_smear),
            lexmix_mode=str(args.lexmix_mode),
            lexmix_stride=int(args.lexmix_stride),
            lexmix_gate_dim=int(args.lexmix_gate_dim),
            lexmix_gate_bias=float(args.lexmix_gate_bias),
            attn_fourier=bool(use_fourier_eff),
            fourier_near=int(args.fourier_near),
            fourier_nfreq=int(args.fourier_nfreq),
            ar_reset_boundary=bool(args.ar_reset_boundary),
            ar_keep_l0=bool(args.ar_keep_l0),
            checkpoint_loop=bool(args.checkpoint_loop),
            use_canon_d=bool(args.use_canon_d),
            use_holo_dual=bool(args.use_holo_dual),
            use_hydra_mem=bool(args.use_hydra_mem),
        )
        model = M.Inkling2Mini(mcfg).to(device)
        model.reset_parameters(args.seed)
        orphan_hm_w = float(args.orphan_scale) if args.orphan_damp else 1.0
        lw_cat_w = np.array(
            [
                args.w_tool,
                args.w_sys,
                args.w_user,
                args.w_think,
                w_reply,
                w_tc_shell,
                args.w_args_synth,
                args.w_args_copy,
                args.w_copy_src,
                args.w_args_copy * orphan_hm_w,
            ],
            dtype=np.float32,
        )
        hm_bias_t, head_marg_info = compute_head_marginal_bias(
            toks=toks,
            cats=cats_mmap,
            offs=offs,
            train_excl_set=train_excl_set,
            vocab_size=ctok.vocab_size,
            eos_id=ctok.eos_id,
            mode=str(args.head_marginal),
            mass_per_tok=float(args.head_marginal_mass),
            center_mode=str(args.head_marginal_center),
            orphan_scale=orphan_hm_w,
            rank=rank,
            world=world,
            device=device,
            lw_cat_weights=lw_cat_w,
            mix_alpha=float(args.head_marginal_alpha),
            mix_eps=float(args.head_marginal_eps),
            doc_weights=p_inc,
        )
        model.head_bias.data.copy_(hm_bias_t)
        head_bias_ce = model.head_bias if str(args.head_marginal) != "none" else None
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
        fa3_glob = bool(M.IAF._fa3_iface() is not None)

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if args.smem_ce else False

        if args.compile and device.type == "cuda":
            M.compile_inkling_helpers()
            OZ.compile_optim_helpers()

        opt = OZ.ShardedInklingMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            head_row_eq=float(args.head_row_eq),
            wd_emb=float(args.wd_emb),
            adamc=bool(args.adamc),
            fast_gate_lr_scale=float(args.fast_gate_lr_scale),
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

        base_scale = (512.0 / args.hidden) ** 0.5 * args.lr_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        head_works = []
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

        def compute_aux_schedules(t_frac: float, af_cur: float):
            if t_frac <= args.anneal_start:
                af_dead = 1.0
                af_src = 1.0
            else:
                a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
                af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

            p_cal = 0.0 if args.asym_keep_cd else min(1.0, max(0.0, (t_frac - args.stage2_end) / 0.20))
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
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None, do_swa_snap: bool = False,
            do_pema_snap: bool = False, lr_ratio: float = 1.0, collective: bool = True,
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
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf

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
                if (collective and use_ddp and world > 1)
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

            p_hd = (
                float(args.head_dropout) * max(0.0, 1.0 - float(t_frac_cur) / 0.85)
                if (args.head_dropout > 0.0 and lr_cur > 0.0)
                else 0.0
            )
            h_ce = torch.nn.functional.dropout(h, p=p_hd, training=True) if p_hd > 1e-5 else h

            loss_main = CK.FusedDenseBF16CE.apply(
                h_ce, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws,
                (opt.g_head_sh if collective else None),
                (head_works if collective else None),
                args_stats_out,
                conj_tgt, beta_conj_cur, True, float(args.z_loss), head_bias_ce, float(args.ls_nonargs),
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
                        None, 0.0, False, 0.0, head_bias_ce,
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
                        None, 0.0, False, 0.0, head_bias_ce,
                    )
                    total_loss = total_loss + lam3_cur * loss3
            if do_prof:
                ev2.record()

            total_loss.backward()
            if not collective:
                return loss_main.detach(), None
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
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, lr_ratio=lr_ratio,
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
                    lr_scale_cur = lr_cur / max(1e-12, peak_lr)
                    mtp_lr = peak_mtp_lr * lr_scale_cur
                    mtp_wd = (0.01 * lr_scale_cur) if args.adamc else 0.01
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
            return loss_main, st

        # 7. Fast unclocked per-stage kernel/allocator warmup + zero-collective DDP-safe tiered HBM preflight (`[0, L//2, L]`,
        # `KERNELS.md` §3 + `ANNOUNCEMENTS.md` `23:25 UTC`: keeps `ckpt_n_layers=0` on `S1`/`S2` `N_loc=32,768` and selects
        # minimal `L//2` or `L` prefix `forward_split_ckpt` on `S3` `N_loc=65,536` with ZERO collectives inside `try/except OOM`!)
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        init_ckpt_n = int(args.layers) if bool(args.checkpoint_loop) else 0
        stage_ckpt_layers = [init_ckpt_n for _ in stages]
        tot_hbm = int(torch.cuda.get_device_properties(device).total_memory) if device.type == "cuda" else 0

        for s_i, (T_s, B_s, _) in enumerate(stages):
            if (not force_preflight) and s_i > 0:
                break
            n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
            warm_tf = 0.05 if s_i < 2 else 0.80
            warm_loader = StageLoader(
                toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            )
            try:
                if force_preflight and init_ckpt_n < int(args.layers):
                    cand_tiers = [0, max(1, int(args.layers) // 2), int(args.layers)]
                    b_first = warm_loader.next(device)
                    chosen_ck = int(args.layers)
                    for ck_cand in cand_tiers:
                        if ck_cand < init_ckpt_n:
                            continue
                        model.c["ckpt_n_layers"] = ck_cand
                        model.c["checkpoint_loop"] = (ck_cand > 0)
                        local_oom = 0
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                            torch.cuda.reset_peak_memory_stats(device)
                        try:
                            run_step(b_first, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf, collective=False)
                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                                res_hbm = int(torch.cuda.max_memory_reserved(device))
                                if ck_cand < int(args.layers) and res_hbm > tot_hbm - (7 << 30):
                                    local_oom = 2
                            elif os.environ.get("NANOTB_FORCE_PREFLIGHT_ESCALATE") == "1" and ck_cand == 0 and s_i == len(stages) - 1:
                                local_oom = 2
                        except torch.cuda.OutOfMemoryError:
                            local_oom = 1
                        opt.zero_grads()
                        if mtp_flat_buf is not None:
                            mtp_flat_buf.zero_()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        if use_ddp and world > 1:
                            oom_t = torch.tensor([local_oom], dtype=torch.int32, device=device)
                            dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                            max_reason = int(oom_t.item())
                        else:
                            max_reason = int(local_oom)
                        if max_reason == 0 or ck_cand == int(args.layers):
                            chosen_ck = ck_cand
                            break
                        if rank == 0:
                            why_s = "OOM" if max_reason == 1 else "<7GiB HBM headroom"
                            print(
                                f"[warmup] stage {s_i+1} ({T_s}x{B_s}) ckpt_n_layers={ck_cand} ({why_s}) -> escalating",
                                flush=True,
                            )
                    stage_ckpt_layers[s_i] = chosen_ck
                    model.c["ckpt_n_layers"] = chosen_ck
                    model.c["checkpoint_loop"] = (chosen_ck > 0)
                    for w_k in range(n_warm):
                        b_warm = b_first if w_k == 0 else warm_loader.next(device)
                        run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf, collective=True)
                    del b_first
                else:
                    model.c["ckpt_n_layers"] = stage_ckpt_layers[s_i]
                    model.c["checkpoint_loop"] = (stage_ckpt_layers[s_i] > 0)
                    for _ in range(n_warm):
                        b_warm = warm_loader.next(device)
                        run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf, collective=True)
            finally:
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
        opt.pema_steps = 0
        opt.zero_grads()

        cur_stage_idx = 0
        model.c["ckpt_n_layers"] = stage_ckpt_layers[0]
        model.c["checkpoint_loop"] = (stage_ckpt_layers[0] > 0)
        mcfg["checkpoint_loop"] = False
        mcfg["ckpt_n_layers"] = 0
        cur_T, cur_B, cur_end_frac = stages[0]
        base_bt = float(max(1, cur_T * cur_B))
        cur_batch_mult = 1.0
        est_init_tps = 0.55e6 * (24.0 / max(8.0, float(args.layers)))
        if args.max_steps > 0:
            pb_ctrl.update(0.0, 0.0, float(args.max_steps), float(cur_B * cur_T))
        else:
            est_pre_budget = (
                max(30.0, float(args.target_train_wall) - (time.perf_counter() - t_wall0) - 12.0)
                if args.target_train_wall > 0.0
                else 3400.0
            )
            pb_ctrl.update(0.0, 0.0, est_pre_budget, est_init_tps)
        if extra_reservoir is not None and pb_ctrl.cur_p_extra > 0.0:
            extra_reservoir.wait_ready(min_sessions=4, timeout_s=4.0)
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            ctx_warmup=int(args.ctx_warmup), extra_reservoir=extra_reservoir, pb_ctrl=pb_ctrl,
            win_local_copy_cat=int(args.win_local_copy_cat), canon_lut=tagger.canon_lut,
        )
        first_batch = loader.next(device)

        if rank == 0:
            try:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                print(
                    f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                    f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                    f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                    f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={conj_stats} "
                    f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"FA3_split={fa3_glob} ckpt_stages={stage_ckpt_layers} "
                    f"muon_pad={opt.has_padding} "
                    f"smem_ce={smem_ok}(chunk={ce_chunk_eff},fp32_mm={ce_ws.use_mm_fp32_out},addmm={ce_ws.use_addmm_fp32_out}) "
                    f"hm={head_marg_info} "
                    f"probe9={[int(x) for x in probe_counts.tolist()]} "
                    f"stages={[(t, b, e) for (t, b, e) in stages]} sel={sel_stats} "
                    f"extra={retok_stats.get('extra_probe')} extra_q_r0={extra_reservoir.stats_dict() if extra_reservoir is not None else None} "
                    f"rdr_repos=(hold={len(hold_repos_l)},prim_r1={len(prim_res1_repos_l)})",
                    flush=True,
                )
            except Exception:
                traceback.print_exc()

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
            min_rem = 6.0 if args.target_train_wall <= 120.0 else 30.0
            tail_pad = 3.5 if args.target_train_wall <= 120.0 else 7.5
            budget_s = min(raw_budget_s, max(min_rem, float(args.target_train_wall) - wall_so_far - tail_pad))
        else:
            budget_s = raw_budget_s
        milestone_steps = {int(x.strip()) for x in args.eval_milestones.split(",") if x.strip()}
        if smoke_small and args.max_steps > 0:
            milestone_steps = {max(1, int(args.max_steps) // 2)}
        elif smoke_small:
            milestone_steps = {4}
        post_cal_reserve_s = (
            (3.0 if smoke_small else 11.0 * max(1.0, float(args.layers) / 24.0))
            if (args.swa_enable or args.pema_enable or args.head_temp_cal)
            else 1.0
        )
        min_step_b = 3.0 if smoke_small else 10.0
        step_budget_s = max(min_step_b, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
        if args.max_steps > 0:
            pb_ctrl.update(0.0, 0.0, float(args.max_steps), float(cur_B * cur_T))
        else:
            pb_ctrl.update(0.0, 0.0, step_budget_s if math.isfinite(step_budget_s) else 3400.0, est_init_tps)
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"train_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s "
                f"milestones={sorted(milestone_steps)} val_docs={len(val_eval_docs)} cal_docs={len(cal_split_docs)} seen_docs={len(seen_eval_docs)} "
                f"pb_wsd=(en={pb_ctrl.enabled},n_prim_eff={n_prim_eff/1e9:.4f}B,b_tot_est={pb_ctrl.last_b_tot_est/1e9:.3f}B,"
                f"p_bar={pb_ctrl.last_p_bar:.3f},p_init={pb_ctrl.cur_p_extra:.3f})",
                flush=True,
            )

        # 8. Clocked Speedrun Training Loop + Seen/Unseen Memorization-Gap Milestones + Frobenius Sphere-SWA
        step = 0
        stage_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        cum_prim_bins_loc = 0
        cum_extra_bins_loc = 0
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
        temp_cal_info = {"enabled": bool(args.head_temp_cal), "accepted": False, "inv_tau": 1.0}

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
                do_swa_snap=do_swa_snap, do_pema_snap=do_pema_snap, lr_ratio=ratio,
            )

            should_finalize_now = (not finalized_in_clock) and (
                (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )
            if (step in milestone_steps) and (not should_finalize_now) and (len(val_eval_docs) > 0 or len(seen_eval_docs) > 0):
                t_ms0 = time.perf_counter()
                seen_bpb, seen_b = eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world,
                    head_weight=opt.head_act,
                )
                unseen_bpb, unseen_b = eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world,
                    head_weight=opt.head_act,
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
                    "p_extra": round(float(pb_ctrl.cur_p_extra), 4),
                    "eval_s": round(time.perf_counter() - t_ms0, 2),
                }
                milestone_log.append(ms_rec)
                if rank == 0:
                    print(f"[milestone] {ms_rec}", flush=True)

            if should_finalize_now:
                model.eval()
                if args.swa_enable and opt.swa_count == 0 and lr_cur > 0.0:
                    opt.swa_update()
                if args.pema_enable and opt.pema_steps == 0 and lr_cur > 0.0:
                    opt.pema_update(gamma=float(args.pema_gamma))
                opt.sync_fp32_to_model()
                t_swa0 = time.perf_counter()
                bpb_live, val_b = eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                )
                cand_scores = {"live": round(bpb_live, 6)}
                best_cand = ("live", 0.0)
                best_bpb = bpb_live
                if len(val_eval_docs) > 0 and val_b > 0 and (
                    (args.swa_enable and opt.swa_count >= 1) or (args.pema_enable and opt.pema_steps >= 1)
                ):
                    live_bak = None
                    if args.swa_enable and opt.swa_count >= 1:
                        alphas_try = (0.5, 1.0) if smoke_small else (0.5, 0.75, 1.0)
                        for a_try in alphas_try:
                            live_bak = opt.sync_swa_to_model(alpha=a_try, live_adam_backup=live_bak)
                            bpb_a, _ = eval_docs_tool_args_bpb(
                                model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                            )
                            cand_scores[f"swa_{a_try}"] = round(bpb_a, 6)
                            if bpb_a < best_bpb - 1e-5:
                                best_bpb = bpb_a
                                best_cand = ("swa", float(a_try))
                    if args.pema_enable and opt.pema_steps >= 1:
                        pema_blends = (0.0,) if (smoke_small or not (args.swa_enable and opt.swa_count >= 1)) else (0.0, 0.5)
                        for sb_try in pema_blends:
                            live_bak = opt.sync_pema_to_model(swa_blend=sb_try, live_adam_backup=live_bak)
                            bpb_pm, _ = eval_docs_tool_args_bpb(
                                model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                            )
                            tag_pm = "sph_pema" if sb_try <= 0.0 else f"pema_swa_{sb_try}"
                            cand_scores[tag_pm] = round(bpb_pm, 6)
                            if bpb_pm < best_bpb - 1e-5:
                                best_bpb = bpb_pm
                                best_cand = ("pema", float(sb_try))
                    if best_cand[0] == "swa":
                        opt.sync_swa_to_model(alpha=best_cand[1], live_adam_backup=live_bak)
                    elif best_cand[0] == "pema":
                        opt.sync_pema_to_model(swa_blend=best_cand[1], live_adam_backup=live_bak)
                    else:
                        opt.restore_live_model(live_bak)
                    del live_bak
                selected_tag = (
                    "live"
                    if best_cand[0] == "live"
                    else (
                        f"swa_{best_cand[1]}"
                        if best_cand[0] == "swa"
                        else ("sph_pema" if best_cand[1] <= 0.0 else f"pema_swa_{best_cand[1]}")
                    )
                )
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
                    "selected": selected_tag,
                }
                milestone_log.append(fin_rec)
                swa_info = {
                    "enabled": bool(args.swa_enable or args.pema_enable),
                    "swa_snapshots": int(opt.swa_count),
                    "pema_steps": int(opt.pema_steps),
                    "selected": selected_tag,
                    "live_bpb": round(bpb_live, 6),
                    "selected_bpb": round(best_bpb, 6),
                    "delta_bpb": round(best_bpb - bpb_live, 6),
                    "candidates": cand_scores,
                    "val_bytes": int(val_b),
                    "eval_s": round(time.perf_counter() - t_swa0, 2),
                }
                opt.swa_free()
                if model.surface_rows is not None and model.surface_rows.numel() > 0:
                    LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
                    model.surface_rows = None
                if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
                    LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
                    model.head_surface_rows = None
                cal_docs_use = cal_split_docs if len(cal_split_docs) >= 4 else val_eval_docs
                if args.head_temp_cal and len(cal_docs_use) >= 4:
                    t_tc0 = time.perf_counter()
                    temp_cal_info = calibrate_head_temp_split_oos(
                        model, ctok, toks, cats_mmap, offs, cal_docs_use, rank, world,
                        use_2d_lp=bool(args.cal_2d_lp), use_id_inv_tau=bool(args.cal_id_inv_tau),
                    )
                    temp_cal_info["disjoint_from_swa"] = bool(len(cal_split_docs) >= 4)
                    temp_cal_info["eval_s"] = round(time.perf_counter() - t_tc0, 2)
                if rank == 0:
                    print(f"[swa_select] {swa_info}", flush=True)
                    if args.head_temp_cal:
                        print(f"[head_temp_cal] {temp_cal_info}", flush=True)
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
                    try:
                        ctrl_t[0] = float(clock.total())
                    except Exception:
                        traceback.print_exc()
                        ctrl_t[0] = float(elapsed_s)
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

            if pb_ctrl.enabled:
                if args.max_steps > 0:
                    rem_st = max(0, int(args.max_steps) - step)
                    pb_ctrl.update(step / float(max(1, args.max_steps)), float(total_tokens), float(rem_st), float(cur_B * cur_T))
                else:
                    tps_est = est_init_tps if step < 12 else max(2.0e5, min(5.0e6, float(cur_B * cur_T) / max(1e-3, avg_dt)))
                    rem_s_cur = max(0.0, (step_budget_s - elapsed_s) if math.isfinite(step_budget_s) else (3400.0 - elapsed_s))
                    pb_ctrl.update(elapsed_s / max(1.0, step_budget_s), float(total_tokens), rem_s_cur, tps_est)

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
                    f"p_ex={pb_ctrl.cur_p_extra:.3f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                    flush=True,
                )

            stop_wall = (args.max_steps == 0 and elapsed_s >= budget_s)
            if finalized_in_clock or not go or stop_wall or (args.max_steps > 0 and step >= args.max_steps):
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                cum_prim_bins_loc += int(loader.consumed_prim_bins)
                cum_extra_bins_loc += int(loader.consumed_extra_bins)
                stage_log.append({
                    "stage": cur_stage_idx + 1,
                    "T": cur_T,
                    "B": cur_B,
                    "steps": stage_steps,
                    "end_s": round(elapsed_s, 2),
                    "step_s": round(stg_dt / max(1, stage_steps), 5),
                    "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                    "prim_bins_r0": int(loader.consumed_prim_bins),
                    "extra_bins_r0": int(loader.consumed_extra_bins),
                })
                break

            t_frac_next = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, step_budget_s))
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if args.max_steps == 0 and not near_boundary:
                    if rank == 0:
                        try:
                            ctrl_t[0] = float(clock.total())
                        except Exception:
                            traceback.print_exc()
                            ctrl_t[0] = float(elapsed_s)
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t.item())
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = elapsed_s / max(1.0, step_budget_s)
                if t_frac_next >= cur_end_frac:
                    ep_next, frac_next = loader.cursor_state(stage_steps)
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    cum_prim_bins_loc += int(loader.consumed_prim_bins)
                    cum_extra_bins_loc += int(loader.consumed_extra_bins)
                    stage_log.append({
                        "stage": cur_stage_idx + 1,
                        "T": cur_T,
                        "B": cur_B,
                        "steps": stage_steps,
                        "end_s": round(elapsed_s, 2),
                        "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                        "handoff": (int(ep_next), round(float(frac_next), 4)),
                        "prim_bins_r0": int(loader.consumed_prim_bins),
                        "extra_bins_r0": int(loader.consumed_extra_bins),
                    })
                    loader.stop()

                    # Hot-swap completed background `AsyncMetadataScanner` plan at stage boundary (`~2ms`)!
                    if meta_pending:
                        if rank == 0:
                            hs_pkg = ("failed", None, None, None, None, None, None, 0.0, "init_fallback", None, None)
                            try:
                                if int(args.force_hotswap_test) == 2:
                                    raise RuntimeError("Injected --force_hotswap_test=2 rank-0 exception before broadcast_object_list")
                                join_wait = 30.0 if int(args.force_hotswap_test) == 1 else 0.25
                                raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=join_wait, force_kill=False)
                                still_running = (meta_err2 == "running")
                                if raw_m2 is not None:
                                    act_m2 = _slice_raw_meta(raw_m2)
                                    if sub10_info.get("enabled"):
                                        n_s10 = int(sub10_info["n_sub10"])
                                        all_ext2 = list(range(n_s10, len(offs)))
                                        if args.head_temp_cal and len(all_ext2) >= 8:
                                            mid2 = len(all_ext2) // 2
                                            val2, fit2 = all_ext2[:mid2], all_ext2[mid2:]
                                        else:
                                            val2, fit2 = all_ext2, []
                                        excl2 = set(all_ext2)
                                    else:
                                        fit2, val2, excl2 = split_and_guard_holdout_docs(
                                            offs, act_m2, prompt_hashes, k_cal_split, k_val_eval,
                                            args.seed, args.seq_len, prev_fit=cal_split_docs, prev_val=val_eval_docs,
                                        )
                                    p_inc2, repo_ids2, sel_stats2 = compute_selection_plan(
                                        offs, act_m2, prompt_hashes, excl2,
                                        T=args.seq_len,
                                        one_win_per_sess=bool(args.one_win_per_sess),
                                        tier_a_frac=args.tier_a_frac,
                                        repo_alpha=args.repo_alpha,
                                        res0_rel=args.res0_rel,
                                        dup_rel=args.dup_rel,
                                        mean_q_floor=sel_mean_q_floor,
                                        golden_part_tile=bool(args.golden_part_tile),
                                    )
                                    sel_stats2["meta_hotswapped"] = True
                                    sel_stats2["n_cal_split"] = len(fit2)
                                    sel_stats2["n_val_eval"] = len(val2)
                                    sel_stats2["sub10"] = bool(sub10_info.get("enabled"))
                                    hold2_l, prim_r1_2_l = _extract_repo_sets(act_m2, excl2)
                                    _write_user_crcs_npz(excl2)
                                    hs_pkg = (
                                        "swapped", fit2, val2, sorted(excl2), p_inc2, repo_ids2,
                                        sel_stats2, round(meta_s2, 2), meta_err2, hold2_l, prim_r1_2_l,
                                    )
                                elif still_running:
                                    hs_pkg = ("running", None, None, None, None, None, None, round(meta_s2, 2), meta_err2, None, None)
                                else:
                                    hs_pkg = ("failed", None, None, None, None, None, None, round(meta_s2, 2), meta_err2, None, None)
                            except Exception as hs_exc:
                                traceback.print_exc()
                                hs_pkg = ("failed", None, None, None, None, None, None, 0.0, f"rank0_exc:{hs_exc}", None, None)
                        else:
                            hs_pkg = None
                        if use_ddp:
                            hs_list = [hs_pkg]
                            dist.broadcast_object_list(hs_list, src=0)
                            hs_pkg = hs_list[0]
                        if hs_pkg[0] == "swapped":
                            meta_pending = False
                            (
                                _, cal_split_docs, val_eval_docs, excl2_l, p_inc, repo_ids,
                                sel_stats, meta_s, meta_err, hold2_l, prim_r1_2_l,
                            ) = hs_pkg
                            train_excl_set = set(excl2_l)
                            seen_eval_docs = pick_seen_eval_docs(
                                offs, p_inc, train_excl_set, k_seen_eval, args.seed, args.seq_len
                            )
                            resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                            pb_ctrl.n_prim_eff = max(
                                1e6,
                                float(sel_stats.get("exp_kept_toks", float(sel_stats.get("exp_kept_B", 0.1)) * 1e9)),
                            )
                            if extra_reservoir is not None and hold2_l is not None and prim_r1_2_l is not None:
                                extra_reservoir.update_repo_sets(hold2_l, prim_r1_2_l, user_crcs_npz_path)
                            epoch_cache.clear()
                            if rank == 0:
                                print(
                                    f"[meta_hotswap] meta_s={meta_s:.1f}s err={meta_err} "
                                    f"prim_r1_repos={len(prim_r1_2_l or ())} sel={sel_stats}",
                                    flush=True,
                                )
                        elif hs_pkg[0] == "failed":
                            meta_pending = False
                            meta_s, meta_err = hs_pkg[7], hs_pkg[8]
                            if rank == 0:
                                print(f"[meta_hotswap] kept_intrinsic meta_s={meta_s:.1f}s err={meta_err}", flush=True)

                    cur_stage_idx += 1
                    model.c["ckpt_n_layers"] = stage_ckpt_layers[cur_stage_idx]
                    model.c["checkpoint_loop"] = (stage_ckpt_layers[cur_stage_idx] > 0)
                    cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                        ctx_warmup=int(args.ctx_warmup), extra_reservoir=extra_reservoir, pb_ctrl=pb_ctrl,
                        win_local_copy_cat=int(args.win_local_copy_cat), canon_lut=tagger.canon_lut,
                    )
                    if rank == 0:
                        print(
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                            f"bm={cur_batch_mult:.2f} ckpt_n={stage_ckpt_layers[cur_stage_idx]} (cursor ep={ep_next}, frac={frac_next:.3f})",
                            flush=True,
                        )

        loader.stop()
        loader = None
        extra_stats_r0 = extra_reservoir.stats_dict() if extra_reservoir is not None else {"enabled": False}
        if extra_reservoir is not None:
            extra_reservoir.close()
            extra_reservoir = None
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

        # Bit-exact compile-away fold of DualSurface (`InSurface` + `SurfHead`) into standard weights (`0.000s` eval cost!)
        if model.surface_rows is not None and model.surface_rows.numel() > 0:
            LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
            model.surface_rows = None
        if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
            LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
            model.head_surface_rows = None

        # Synchronize all ranks BEFORE Rank-0 checkpoint write & retok_tmp_dir cleanup (`ANNOUNCEMENTS.md` `23:25 UTC`
        # teardown rule: zero conditional barriers in `finally:` so every rank unconditionally hits `destroy_process_group`).
        if use_ddp and dist.is_initialized():
            dist.barrier()

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            try:
                mean_step_s = t_train_done / max(1, step)
                overall_tok_s = total_tokens / max(1e-6, t_train_done)
                tot_bins_r0 = max(1, cum_prim_bins_loc + cum_extra_bins_loc)
                extra_rdr_summary = {
                    "mode": args.extra_mode,
                    "sub10": sub10_info,
                    "kappa_target": float(args.extra_kappa),
                    "p_max": float(args.extra_p_max),
                    "fixed_p_extra": float(args.extra_fixed_p),
                    "deficit_prio": bool(args.extra_deficit_prio),
                    "gate_lo": float(args.extra_gate_lo),
                    "gate_hi": float(args.extra_gate_hi),
                    "argdense_k": int(args.argdense_k),
                    "win_prop_alpha": float(args.win_prop_alpha),
                    "n_prim_eff_B": round(pb_ctrl.n_prim_eff / 1e9, 4),
                    "prim_tokens_est_B": round(pb_ctrl.prim_tokens_est / 1e9, 4),
                    "prim_pass_est": round(pb_ctrl.last_prim_pass, 4),
                    "b_tot_est_B": round(pb_ctrl.last_b_tot_est / 1e9, 4),
                    "p_bar": round(pb_ctrl.last_p_bar, 4),
                    "prim_bins_r0": int(cum_prim_bins_loc),
                    "extra_bins_r0": int(cum_extra_bins_loc),
                    "realized_extra_frac_r0": round(cum_extra_bins_loc / float(tot_bins_r0), 4),
                    "reservoir_r0": extra_stats_r0,
                    "probe": retok_stats.get("extra_probe"),
                }
                cfg_out = {
                    "model": mcfg,
                    "fourier_check_err": round(float(fourier_check_err), 6),
                    "tokenizer_path": tok_src_path,
                    "dyn_eval": dyn_cfg,
                    "group_b_controls": {
                        "use_in_surface": bool(args.use_in_surface),
                        "use_surf_head": bool(args.use_surf_head),
                        "head_row_eq": float(args.head_row_eq),
                        "head_dropout": float(args.head_dropout),
                        "head_temp_cal": bool(args.head_temp_cal),
                        "head_marginal": str(args.head_marginal),
                        "head_marginal_mass": float(args.head_marginal_mass),
                        "head_marginal_center": str(args.head_marginal_center),
                        "lr_sched": str(args.lr_sched),
                        "wsd_decay": float(args.wsd_decay),
                        "wd_emb": float(args.wd_emb),
                        "adamc": bool(args.adamc),
                        "sys_macro": bool(args.sys_macro),
                        "n_sys_macros": int(len(ctok.system_bodies)),
                        "ctx_only_conj": bool(args.ctx_only_conj),
                        "conj_end": float(args.conj_end),
                        "unbiased_mtp": bool(args.unbiased_mtp),
                        "swa_start": float(args.swa_start),
                        "swa_every": int(args.swa_every),
                        "pema_enable": bool(args.pema_enable),
                        "pema_gamma": float(args.pema_gamma),
                        "pema_start": float(args.pema_start),
                        "sub10": bool(args.sub10),
                        "extra_mode": str(args.extra_mode),
                        "extra_kappa": float(args.extra_kappa),
                        "extra_p_max": float(eff_p_max),
                        "extra_gate_lo": float(args.extra_gate_lo),
                        "extra_gate_hi": float(args.extra_gate_hi),
                        "extra_t_cd": float(args.extra_t_cd),
                        "extra_t_zero": float(args.extra_t_zero),
                        "one_win_per_sess": bool(args.one_win_per_sess),
                        "golden_part_tile": bool(args.golden_part_tile),
                        "argdense_k": int(args.argdense_k),
                        "win_prop_alpha": float(args.win_prop_alpha),
                        "attn_fourier": bool(use_fourier_eff),
                        "fourier_near": int(args.fourier_near),
                        "fourier_nfreq": int(args.fourier_nfreq),
                        "ar_reset_boundary": bool(args.ar_reset_boundary),
                        "ar_keep_l0": bool(args.ar_keep_l0),
                        "use_canon_d": bool(args.use_canon_d),
                        "fast_gate_lr_scale": float(args.fast_gate_lr_scale),
                        "use_holo_dual": bool(args.use_holo_dual),
                        "use_hydra_mem": bool(args.use_hydra_mem),
                        "ls_nonargs": float(args.ls_nonargs),
                        "asym_keep_cd": bool(args.asym_keep_cd),
                        "win_local_copy_cat": int(args.win_local_copy_cat),
                        "cal_2d_lp": bool(args.cal_2d_lp),
                        "cal_id_inv_tau": bool(args.cal_id_inv_tau),
                        "res0_rel": float(args.res0_rel),
                        "z_loss": float(args.z_loss),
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
                        "fa3_split_band": bool(fa3_glob),
                        "ckpt_stages": [int(x) for x in stage_ckpt_layers],
                        "conj_stats": conj_stats,
                        "selection": sel_stats,
                        "extra_rdr": extra_rdr_summary,
                        "swa": swa_info,
                        "head_temp_cal": temp_cal_info,
                        "head_marginal": head_marg_info,
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                    },
                }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                print(
                    f"[done] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                    f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                    f"extra_rdr={extra_rdr_summary} stages={stage_log} swa={swa_info} milestones={milestone_log}",
                    flush=True,
                )
            except Exception:
                traceback.print_exc()
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump({"model": mcfg, "tokenizer_path": tok_src_path}, f, indent=2)
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if extra_reservoir is not None:
            extra_reservoir.close()
        if meta_scanner is not None:
            meta_scanner.close()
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
