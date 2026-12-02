"""Group B (`sr-24`, #8895dd4) Pure-Static Multi-Pass Anti-Memorization Trunk (`[B][60m]` / `[B][15m]`):
Gen-10 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Inter-Layer Fused IsoCTW U-GAU
+ `IsoHomoCopyTikTok` + `@sr-51` Compile-Away `SurfaceEmbedding` + 396-CTA Branchless BF16 SMEM `HomoConj-CE`
+ Zero-Padding 2-Bucket ZeRO-1 `ShardedSplitMuonH` + `B24-2L-PostAdamH` Scale-Invariant Cross-Repo Concordance
+ `B24-1` Exact In-Window Antecedent Hygiene + `Pass-2+` Causal-Orphan Ramp + Dual-Window Frobenius-Sphere SWA.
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
import cuda_kernels as CK
import extra_pool as EP
import model as M
import optim_zero1 as OZ
from atomic_tagger import AtomicThinkMixin
from packed_decoder import PackedDecodeMixin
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
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,8192,2048,-1")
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
    ap.add_argument("--use_k_ro_bias", type=int, default=0, choices=(0, 1))
    ap.add_argument("--use_recency", type=int, default=1)
    ap.add_argument("--use_lexsym_init", type=int, default=1)
    ap.add_argument("--s_iso_init", type=float, default=0.25)
    ap.add_argument("--ctw0_diag_init", type=float, default=0.5)
    ap.add_argument("--ctw0_bias_init", type=float, default=-2.0)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)
    ap.add_argument("--mlp_x0_mode", type=int, default=1, choices=(0, 1))
    ap.add_argument("--head_marginal", type=str, default="args_only", choices=("none", "loss_weighted", "args_only"))
    ap.add_argument("--head_marginal_mass", type=float, default=8.0)
    # 3-Stage Native-32K Critical-Batch + SDE Step/Beta2 Scaling + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.20)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--stage3_b_mult", type=int, default=1)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--lr_sched", type=str, default="wsd", choices=["wsd", "air", "wsd_air_s3"])
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Phase Exact Partition Tiling (`--golden_part_tile 1`) + Pass-2+ Causal-Orphan Ramp
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--golden_part_tile", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_p1_scale", type=float, default=0.45)
    ap.add_argument("--orphan_scale", type=float, default=0.12)
    ap.add_argument("--pass_ctx_ramp", type=int, default=1)
    # Group B (`sr-24`, #8895dd4): Switchable anti-memorization, B24-2L-PostAdamH, DualSurface, SystemBodyMacro & Extra-Repo Curric
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--use_sys_macro", type=int, default=1)
    ap.add_argument("--exact_win_hygiene", type=int, default=1)
    ap.add_argument("--lex_dmsnr", type=int, default=0)
    ap.add_argument("--lex_dmsnr_emb", type=int, default=1)
    ap.add_argument("--repo_disjoint_halves", type=int, default=1)
    ap.add_argument("--lex_beta", type=float, default=0.92)
    ap.add_argument("--lex_w_min", type=float, default=0.05)
    ap.add_argument("--lex_warm", type=int, default=64)
    ap.add_argument("--lex_fade_start", type=float, default=0.88)
    ap.add_argument("--lex_end_fade", type=float, default=0.35)
    ap.add_argument("--wd_emb", type=float, default=0.05)
    ap.add_argument("--adamc_wd", type=int, default=1)
    ap.add_argument("--row_eq_scale", type=float, default=0.15)
    ap.add_argument("--head_dropout", type=float, default=0.03)
    ap.add_argument("--cr_snr", type=int, default=0)
    ap.add_argument("--cr_snr_beta", type=float, default=0.92)
    ap.add_argument("--cr_snr_min", type=float, default=0.25)
    ap.add_argument("--cr_snr_warm", type=int, default=64)
    ap.add_argument("--mtp_tf_drop", type=float, default=0.0)
    ap.add_argument("--mtp_end_frac", type=float, default=0.90)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.72)
    ap.add_argument("--swa_snaps", type=int, default=24)
    ap.add_argument("--swa_tight_start", type=float, default=0.88)
    ap.add_argument("--swa_tight_snaps", type=int, default=12)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_gamma", type=float, default=1.94)
    ap.add_argument("--pema_every", type=int, default=8)
    ap.add_argument("--pema_start_step", type=int, default=32)
    ap.add_argument("--swa_val_docs", type=int, default=48)
    ap.add_argument("--head_temp_cal", type=int, default=1)
    ap.add_argument("--mem_log_tokens_m", type=int, default=0)
    ap.add_argument("--mem_seen_docs", type=int, default=0)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.72)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=600.0)
    ap.add_argument("--sub10", type=int, default=0)
    ap.add_argument("--extra_repo_curric", type=int, default=1)
    ap.add_argument("--extra_timeout_s", type=float, default=580.0)
    ap.add_argument("--extra_max_docs_per_shard", type=int, default=0)
    ap.add_argument("--extra_s2_rel", type=float, default=0.85)
    ap.add_argument("--extra_families", type=str, default="native")
    ap.add_argument("--extra_max_bash_kl", type=float, default=3.20)
    ap.add_argument("--extra_r01_cap", type=int, default=4)
    ap.add_argument("--extra_r2_cap", type=int, default=1)
    ap.add_argument("--extra_role_gate", type=int, default=1)
    ap.add_argument("--extra_off_prose_mult", type=float, default=0.35)
    ap.add_argument("--res1_cooldown", type=int, default=1)
    ap.add_argument("--cd_res0_rel", type=float, default=0.04)
    ap.add_argument("--cd_res0_headroom", type=float, default=0.06)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # 9-Category Transducer-Canonicalized Copy/Hindsight Weights + HomoConj-CE + Optional TF-MTP-{2,3}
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
    ap.add_argument("--z_loss", type=float, default=2e-4)
    ap.add_argument("--ema_enable", type=int, default=1)
    ap.add_argument("--ema_start", type=float, default=0.80)
    ap.add_argument("--ema_decay", type=float, default=0.985)
    ap.add_argument("--target_train_wall", type=float, default=3485.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    if args.sub10:
        if args.mem_log_tokens_m == 250:
            args.mem_log_tokens_m = 125
        if args.swa_val_docs == 48:
            args.swa_val_docs = 16
        if args.mem_seen_docs == 24:
            args.mem_seen_docs = 16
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
    gz_bin = shutil.which("pigz")
    if gz_bin:
        p = subprocess.Popen([gz_bin, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            while True:
                buf = p.stdout.read(8388608)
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
        with pa.input_stream(file_path, compression="gzip", buffer_size=16777216) as s:
            while True:
                buf = s.read(8388608)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    gz_fb = shutil.which("gzip")
    if gz_fb:
        p = subprocess.Popen([gz_fb, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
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
                    rem = 2048 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(nl, pos + rem)])
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    rem = 2048 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                    if len(hdr_buf) >= 2048:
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


class _BaseSourceDecoder:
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


class SourceDecoder(PackedDecodeMixin, _BaseSourceDecoder):
    """Group D (`sr-56/packed-source-decode`) exact-equivalence Arrow `take` accelerated SourceDecoder."""
    pass


_RE_EXACT_REPO_SLUG = re.compile(r"/(?:workspace|testbed|repo|app)/([A-Za-z0-9_.\-]{3,128})")
_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)
_SUB10_SCAN_CTX = None


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_exact_repo_key_str(s: str) -> str:
    """Extracts exact `<owner>_<repo>` repo_key from `/workspace/<owner>__<repo>[__<ver>]` (`@sr-31` #254b04b)."""
    for m in _RE_EXACT_REPO_SLUG.finditer(s):
        slug = m.group(1)
        if "__" in slug:
            parts = slug.split("__")
            if len(parts) >= 2 and parts[0] and parts[1]:
                return f"{parts[0]}_{parts[1]}".lower()
    return ""


def _sub10_scan_worker(bounds_pair):
    i0, i1 = bounds_pair
    src_toks, src_offs, src_dec = _SUB10_SCAN_CTX
    hits = []
    for i in range(i0, i1):
        slo, shi = int(src_offs[i, 0]), int(src_offs[i, 1])
        s, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 2048))
        rk = _extract_exact_repo_key_str(s) if s else ""
        if (not rk) and (shi - slo > 2048):
            s2, _, _ = src_dec.decode_body(src_toks, slo + 2048, min(shi, slo + 6144))
            rk = _extract_exact_repo_key_str(s2) if s2 else ""
        if rk and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0"):
            hits.append(i)
    return hits


def _fast_sub10_prefilter(src_toks, src_offs: np.ndarray, src_dec: SourceDecoder, max_docs: int = 0) -> list[int]:
    """~3.5s random-access parallel `tokens.bin` `sub10` pre-filter (`@sr-31` #254b04b, `@sr-22` #7e48d0d)."""
    global _SUB10_SCAN_CTX
    n_scan = min(len(src_offs), int(max_docs)) if int(max_docs) > 0 else len(src_offs)
    if n_scan <= 0:
        return []
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    n_w = min(64, max(1, n_cpu - 2), max(1, n_scan // 64))
    _SUB10_SCAN_CTX = (src_toks, src_offs, src_dec)
    try:
        if n_w <= 1:
            return _sub10_scan_worker((0, n_scan))
        bounds = np.linspace(0, n_scan, n_w + 1, dtype=np.int64)
        tasks = [(int(bounds[k]), int(bounds[k + 1])) for k in range(n_w)]
        pool = multiprocessing.get_context("fork").Pool(processes=n_w)
        try:
            parts = pool.map(_sub10_scan_worker, tasks)
        finally:
            pool.close()
            pool.join()
        out = []
        for p in parts:
            out.extend(p)
        return out
    finally:
        _SUB10_SCAN_CTX = None


def _extract_repo_name_str(s: str) -> str:
    """Zero-gzip intrinsic repository name (`<owner>_<repo>` exact match or `path:<repo>` fallback)."""
    rk_exact = _extract_exact_repo_key_str(s[:49152])
    if rk_exact:
        return rk_exact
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

    # Discover recurring `/data/train` system prompt bodies (`sr-53/system-body-token@d0609844`)
    sys_bodies_list = []
    hdr_samples = []
    if use_sys_macro and len(cand_idxs) > 0:
        sys_counts = collections.Counter()
        for h_idx in cand_idxs[:min(192, len(cand_idxs))]:
            slo_h, shi_h = int(src_offs[h_idx, 0]), int(src_offs[h_idx, 1])
            if shi_h - slo_h <= 16:
                continue
            s_hdr, _, _ = src_dec.decode_body(src_toks, slo_h, min(shi_h, slo_h + 3072))
            if not s_hdr:
                continue
            bos_str = "<|begin_of_text|>"
            st0 = len(bos_str) if s_hdr.startswith(bos_str) else 0
            if s_hdr.startswith(M.SYSTEM_HEADER, st0):
                b0 = st0 + len(M.SYSTEM_HEADER)
                b1 = s_hdr.find("<|eot_id|>", b0, b0 + 32780)
                if b1 >= 0:
                    body = s_hdr[b0:b1]
                    if len(body) >= 256:
                        sys_counts[body] += 1
                        if len(hdr_samples) < 6:
                            hdr_samples.append(s_hdr)
            if sum(sys_counts.values()) >= 128:
                break
        min_sys_cnt = max(2, min(4, sum(sys_counts.values()) // 16))
        for sb, cnt in sys_counts.most_common(8):
            if cnt >= min_sys_cnt:
                sys_bodies_list.append(sb)

    chunks = []
    for s in texts:
        sc = s
        for sb in sys_bodies_list:
            if sb in sc:
                sc = sc.replace(sb, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(sys_bodies_list))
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

    system_bodies_map = {}
    for sb in sys_bodies_list:
        system_bodies_map[sb] = nxt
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
        system_bodies=system_bodies_map,
    )

    for s in (hdr_samples[:4] + texts[:min(8, len(texts))]):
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
        except Exception as _retok_exc:
            traceback.print_exc()
            meta = [None, 0, 0.0, repr(_retok_exc)]
    else:
        meta = [None, 0, 0.0, None]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[3] is not None:
        raise RuntimeError(f"rank-0 retok calibration failed: {meta[3]}")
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


class ToolArgsTokenTagger(AtomicThinkMixin, _BaseToolArgsTokenTagger):
    """Group D (`sr-56/span-role-tagger`) exact-equivalence AtomicThinkMixin accelerated ToolArgsTokenTagger."""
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
    """Picks up to `k_holdout` whole-repo `resolved=1` holdout sessions strictly from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < 8:
        return []
    if n < max(96, k_holdout * 8):
        k_holdout = min(k_holdout, max(2, n // 5))
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(64 if n < 96 else 512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))
    rng = np.random.default_rng((seed, 271828))

    if meta is not None:
        resolved_arr, repos, _ = meta
        rc = collections.Counter(r for r in repos if r)
        singletons_r1 = [
            i for i in range(n)
            if repos[i] and rc[repos[i]] == 1 and int(resolved_arr[i]) == 1 and min_l <= lens[i] <= max_l
        ]
        if len(singletons_r1) >= k_holdout:
            rng.shuffle(singletons_r1)
            return sorted(int(x) for x in singletons_r1[:k_holdout])

        # Whole-repo fallback (essential under `--sub10 1` where singleton resolved=1 repos < k_holdout):
        # select 1 eligible resolved=1 session from smallest repos first; `split_and_guard_holdout_docs`
        # excludes ALL sessions of every selected repo from training.
        by_repo_all = collections.defaultdict(list)
        by_repo_r1 = collections.defaultdict(list)
        for i in range(n):
            rk = repos[i]
            if not rk:
                continue
            by_repo_all[rk].append(i)
            if int(resolved_arr[i]) == 1 and min_l <= lens[i] <= max_l:
                by_repo_r1[rk].append(i)
        if by_repo_r1:
            picked = list(singletons_r1)
            held_repos = {repos[i] for i in picked}
            cand_repos = [rk for rk in by_repo_r1 if rk not in held_repos and len(by_repo_all[rk]) <= 6]
            rng.shuffle(cand_repos)
            cand_repos.sort(key=lambda rk: len(by_repo_all[rk]))
            for rk in cand_repos:
                if len(picked) >= k_holdout:
                    break
                r1_cands = list(by_repo_r1[rk])
                rng.shuffle(r1_cands)
                picked.append(int(r1_cands[0]))
            if len(picked) >= max(4, k_holdout // 2):
                return sorted(int(x) for x in picked[:k_holdout])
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
    doc_rel_w=None,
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
    if doc_rel_w is not None and len(doc_rel_w) == N:
        q_raw *= np.asarray(doc_rel_w, dtype=np.float64)
    if use_res:
        q_raw[res_arr == 0] *= float(res0_rel)
    if use_inst:
        q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    # Preserve exact quality hierarchy across pure-res=0 vs mixed/res=1 repos (avoid `/ mean_q` inversion!)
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


def golden_partition_windows_v2(L: int, T: int, warm: int, epoch: int, hv: int):
    """Golden-Phase Exact Partition Tiling (`@sr-19` `sr-19/exp06b-b15m-sub10-golden-parttile`):
    partitions every token `[0, L)` as a supervised target once per epoch (`0.00%` unseen tokens,
    `0.00%` intra-epoch target duplication), with `warm` causal context prefix and golden-ratio
    cross-epoch cut jitter while keeping non-tail segments exact length `T`.
    """
    if L <= T:
        return [(0, L, 0)]
    warm = min(max(32, int(warm)), max(32, T // 3))
    S = max(1, T - warm)
    segs = [(0, T, 0)]
    sup_cursor = T
    if int(epoch) > 0 and sup_cursor < L:
        max_shift = min(S // 2, T - warm)
        u = ((int(epoch) * GoldenEpochResampler.PHI) + ((int(hv) & 0xFFFFFFFF) / 4294967296.0)) % 1.0
        shift = int(round(u * max_shift))
        lo1 = max(0, T - warm - shift)
        hi1 = min(L, lo1 + T)
        sf1 = T - lo1
        if hi1 > T:
            segs.append((lo1, hi1, sf1))
            sup_cursor = hi1
    while sup_cursor < L:
        lo = max(0, sup_cursor - warm)
        hi = min(L, lo + T)
        segs.append((lo, hi, sup_cursor - lo))
        sup_cursor = hi
    return segs


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    golden_part_tile: bool = False,
):
    """Packs `<=T` sessions intact and `>T` sessions via Golden-Phase Exact Partition Tiling or 1-Window Rotating FFD."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    part_warm = min(max(128, T // 8), max(128, T // 3)) if T >= 512 else max(16, T // 8)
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
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            for r_lo, r_hi, sf in golden_partition_windows_v2(n, T, part_warm, epoch, hv):
                seg_len = r_hi - r_lo
                if seg_len == T:
                    full_bins.append([(s_idx, slo + r_lo, slo + r_hi, sf)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + r_lo, slo + r_hi, sf))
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
    repo_ids: np.ndarray = None,
    repo_disjoint_halves: bool = False,
    seed: int = 0,
    golden_part_tile: bool = False,
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins = []
    shard_bounds = [0]
    bin_groups = []

    if repo_disjoint_halves and repo_ids is not None and len(repo_ids) == len(offs):
        # Persistent cross-epoch 50/50 repository hash split so Half A (`0..3`) and Half B (`4..7`)
        # share ZERO repositories across ALL epochs (`0..infinity`), preventing cross-epoch EMA contamination!
        r_u64 = np.asarray(repo_ids, dtype=np.uint64)
        fb_u64 = np.asarray(sess_hashes, dtype=np.uint64)
        key_u64 = np.where(r_u64 != 0, r_u64, fb_u64)
        salt = np.uint64(((int(seed) + 1) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
        mixed = (key_u64 ^ salt) * np.uint64(0x94D049BB133111EB)
        mixed = mixed ^ (mixed >> np.uint64(31))
        doc_grp = (mixed & np.uint64(1)).astype(np.uint8)
    else:
        doc_grp = None

    if eff_shards <= 1:
        if doc_grp is not None:
            for g_val in (0, 1):
                s_idx = np.flatnonzero(keep_mask & (doc_grp == g_val))
                if len(s_idx) > 0:
                    sub_b = build_eval_aligned_bins(
                        offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                        sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                        golden_part_tile=golden_part_tile,
                    )
                    all_bins.extend(sub_b)
                    bin_groups.extend([g_val] * len(sub_b))
        else:
            s_idx = np.flatnonzero(keep_mask)
            if len(s_idx) > 0:
                all_bins = build_eval_aligned_bins(
                    offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                    sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                    golden_part_tile=golden_part_tile,
                )
        shard_bounds = [0, len(all_bins)]
    else:
        for sh in range(eff_shards):
            if doc_grp is not None:
                for g_val in (0, 1):
                    s_idx = np.flatnonzero((shard_of == sh) & keep_mask & (doc_grp == g_val))
                    if len(s_idx) > 0:
                        sub_b = build_eval_aligned_bins(
                            offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                            sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                            golden_part_tile=golden_part_tile,
                        )
                        all_bins.extend(sub_b)
                        bin_groups.extend([g_val] * len(sub_b))
            else:
                s_idx = np.flatnonzero((shard_of == sh) & keep_mask)
                if len(s_idx) > 0:
                    all_bins.extend(
                        build_eval_aligned_bins(
                            offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                            sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                            golden_part_tile=golden_part_tile,
                        )
                    )
            shard_bounds.append(len(all_bins))
    if not all_bins:
        all_bins = [[(-1, 0, min(T, int(offs[-1, 1]) if len(offs) else T), 0)]]
        shard_bounds = [0, 1]
        bin_groups = [0]
    bg_arr = np.asarray(bin_groups, dtype=np.uint8) if doc_grp is not None else None
    return all_bins, shard_bounds, compute_bin_costs(all_bins, T, layer_windows=layer_windows), bg_arr


def _workmatch_side_steps(
    perm_side: np.ndarray, bin_costs: np.ndarray, B_side: int, bl: int, blk_steps: int, rng: np.random.Generator
) -> np.ndarray:
    """Packs 1D `perm_side` (`len = n_steps * B_side`) into `(n_steps, B_side)` with serpentine intra-GPU pairing."""
    n_steps = len(perm_side) // B_side
    out = perm_side.reshape(n_steps, B_side).copy()
    blk_sz = blk_steps * B_side
    if B_side > 1 and len(perm_side) >= 2 * B_side and blk_steps >= 2:
        n_full_st = (n_steps // blk_steps) * blk_steps
        for st0 in range(0, n_full_st, blk_steps):
            chunk = perm_side[st0 * B_side:(st0 + blk_steps) * B_side]
            jitter = rng.uniform(0.0, 0.008, size=len(chunk))
            sc = chunk[np.argsort(bin_costs[chunk] + jitter, kind="mergesort")]
            if bl > 1:
                n_bun = len(sc) // bl
                cols = []
                for c_i in range(bl):
                    sl = sc[c_i * n_bun:(c_i + 1) * n_bun]
                    cols.append(sl if (c_i % 2 == 0) else sl[::-1])
                bundles = np.stack(cols, axis=1)
                bun_work = bin_costs[bundles].sum(axis=1)
                bundles = bundles[np.argsort(bun_work, kind="mergesort")]
                steps_sub = bundles.reshape(blk_steps, B_side)
            else:
                steps_sub = sc.reshape(blk_steps, B_side)
                for r in range(blk_steps):
                    rng.shuffle(steps_sub[r])
            out[st0:st0 + blk_steps] = steps_sub
    return out


def build_serpentine_workmatched_perm(
    shard_bounds,
    bin_costs: np.ndarray,
    B: int,
    bl: int,
    work_match_block: int,
    seed: int,
    epoch: int,
    bin_groups: np.ndarray = None,
) -> np.ndarray:
    """Combines antithetic shard ordering with serpentine intra-GPU pairing + inter-GPU work-matching.
    When `bin_groups` is provided (`B >= 8`), enforces 100% repo-disjoint half-batches (`ranks 0..3` vs `ranks 4..7`)
    at identical step count `n_pad // B` and matched per-step attention FLOPs!
    """
    n_bins = int(shard_bounds[-1]) if shard_bounds else 0
    if n_bins == 0:
        return np.zeros(0, dtype=np.int64)
    B = max(1, int(B))
    bl = max(1, int(bl))
    rng = np.random.default_rng((seed, 99991, epoch))
    if n_bins < B:
        reps = (B + n_bins - 1) // n_bins
        return rng.permutation(np.tile(np.arange(n_bins, dtype=np.int64), reps)[:B])

    if bin_groups is not None and B >= 8 and (B % 2 == 0) and len(bin_groups) == n_bins:
        idx_a_all = np.flatnonzero(bin_groups == 0)
        idx_b_all = np.flatnonzero(bin_groups == 1)
        if len(idx_a_all) > 0 and len(idx_b_all) > 0:
            n_pad = ((n_bins + B - 1) // B) * B
            n_steps = n_pad // B
            B_half = B // 2
            n_half = n_steps * B_half
            sides = []
            for g_val, pool_all in ((0, idx_a_all), (1, idx_b_all)):
                parts_g = []
                for lo_s, hi_s in zip(shard_bounds[:-1], shard_bounds[1:]):
                    if hi_s > lo_s:
                        sub_g = lo_s + np.flatnonzero(bin_groups[lo_s:hi_s] == g_val)
                        if len(sub_g) > 0:
                            parts_g.append(rng.permutation(sub_g).astype(np.int64))
                p_g = np.concatenate(parts_g) if parts_g else rng.permutation(pool_all).astype(np.int64)
                if len(p_g) >= n_half:
                    p_g = p_g[:n_half]
                else:
                    extra = rng.choice(pool_all, size=(n_half - len(p_g)), replace=True).astype(np.int64)
                    p_g = np.concatenate([p_g, extra])
                sides.append(p_g)
            blk_target = max(2 * B, int(work_match_block) * bl)
            blk_steps = max(2, blk_target // B)
            st_a = _workmatch_side_steps(sides[0], bin_costs, B_half, bl, blk_steps, rng)
            st_b = _workmatch_side_steps(sides[1], bin_costs, B_half, bl, blk_steps, rng)
            # Shuffle matched `(st_a[i], st_b[i])` pairs within each block so PG_A and PG_B stay FLOP-matched!
            n_full_st = (n_steps // blk_steps) * blk_steps
            for st0 in range(0, n_full_st, blk_steps):
                ord_p = rng.permutation(blk_steps)
                st_a[st0:st0 + blk_steps] = st_a[st0:st0 + blk_steps][ord_p]
                st_b[st0:st0 + blk_steps] = st_b[st0:st0 + blk_steps][ord_p]
            return np.concatenate([st_a, st_b], axis=1).reshape(-1)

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


def window_local_retag(
    ids_1d: np.ndarray,
    base_cats_1d,
    canon_lut: np.ndarray,
    sf: int,
    orphan_cat: int = 9,
) -> np.ndarray:
    """B24-1: Exact O(L) vectorized in-window antecedent check over `ids_1d[0:L]`:
    1) Keeps 100% of grounded in-window copies (`first_q < i_arg`) at `cat=7`.
    2) Re-tags 100% of window-truncated orphan copies (`first_q >= i_arg`, including `pos >= 4096`) to `orphan_cat` (`9`).
    3) Demotes dead future `cat=8` tokens (`q >= last_i_arg_win`) to `0` and recovers missed in-window `cat=8` antecedents.
    """
    L = len(ids_1d)
    base_arr = np.asarray(base_cats_1d, dtype=np.uint8)
    off_shift = np.uint8(10) if (len(base_arr) > 0 and int(base_arr.max()) >= 10) else np.uint8(0)
    base_0 = (base_arr % 10).astype(np.uint8) if off_shift else base_arr
    out = base_0.copy()
    out[out == 8] = 0

    arg_mask = (out == 6) | (out == 7)
    if sf > 0:
        arg_mask[:min(L, sf)] = False
    else:
        arg_mask[:min(L, 1)] = False
    arg_pos = np.flatnonzero(arg_mask)
    if len(arg_pos) == 0 or L < 2:
        return (out + off_shift).astype(np.uint8) if off_shift else out

    c_ids = canon_lut[np.asarray(ids_1d, dtype=np.int64)]
    bg = (c_ids[:-1] << 16) | c_ids[1:]
    i_arg = arg_pos - 1
    arg_keys = bg[i_arg]
    uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
    U = len(uniq_keys)

    idx_c = np.searchsorted(uniq_keys, bg)
    hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg)
    q_c = np.flatnonzero(hit_c)
    u_c = idx_c[q_c]

    first_q = np.full(U, L + 1, dtype=np.int64)
    last_i_arg = np.full(U, -1, dtype=np.int64)
    np.maximum.at(last_i_arg, inv_arg, i_arg)
    if len(q_c) > 0:
        np.minimum.at(first_q, u_c, q_c)

    in_win_copy = first_q[inv_arg] < i_arg
    was_sess_copy = (base_0[arg_pos] == 7)
    out[arg_pos] = np.where(in_win_copy, 7, np.where(was_sess_copy, orphan_cat, 6)).astype(np.uint8)

    occ_u = np.bincount(u_c, minlength=U)
    rare_u = occ_u <= 18
    if len(q_c) > 0:
        valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
        if len(valid_qc) > 0:
            src_mask = np.zeros(L, dtype=bool)
            src_mask[valid_qc] = True
            src_mask[np.minimum(L - 1, valid_qc + 1)] = True
            elig_ctx = (out == 0) | (out == 3)
            if sf > 0:
                elig_ctx[:min(L, sf)] = False
            out[src_mask & elig_ctx] = 8
    return (out + off_shift).astype(np.uint8) if off_shift else out


def assemble_and_tag_bin_fast(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    segs,
    T: int,
    bos_id: int,
    eos_id: int,
    orphan_damp: bool = True,
    orphan_prefix: int = 4096,
    exact_win_hygiene: bool = False,
    offs: np.ndarray = None,
    canon_lut: np.ndarray = None,
):
    """Zero-regex bin assembly reading pre-tagged `cats_mmap` with exact full-window antecedent hygiene (`B24-1`)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            if exact_win_hygiene and canon_lut is not None and offs is not None and L >= 2:
                slo_s = int(offs[s_idx, 0])
                shi_s = int(offs[s_idx, 1])
                shi_ne = shi_s - int(shi_s > slo_s and int(toks[shi_s - 1]) == eos_id)
                if a_lo > slo_s or a_hi < shi_ne:
                    c_win = window_local_retag(
                        ids[pos:pos + L], cats_mmap[a_lo:a_hi], canon_lut,
                        sf=sf, orphan_cat=(9 if orphan_damp else 7),
                    )
                    cats[pos + sf:pos + L] = c_win[sf:]
                else:
                    cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]
            elif orphan_damp and sf > 0 and orphan_prefix > sf:
                c_seg = np.array(cats_mmap[a_lo + sf:a_hi], dtype=np.uint8, copy=True)
                damp_end = min(len(c_seg), orphan_prefix - sf)
                if damp_end > 0:
                    pre = c_seg[:damp_end]
                    pre[pre == 7] = 9
                    pre[pre == 17] = 19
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
        exact_win_hygiene: bool = False,
        offs: np.ndarray = None,
        canon_lut: np.ndarray = None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.exact_win_hygiene = bool(exact_win_hygiene)
        self.offs = offs
        self.canon_lut = canon_lut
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
            packed = self.epoch_cache[key]
        else:
            packed = self.pack_fn(self.T, ep)
            self.epoch_cache[key] = packed
        if len(packed) == 4:
            bins, shard_bounds, bin_costs, bin_groups = packed
        else:
            bins, shard_bounds, bin_costs = packed
            bin_groups = None
        self.bins = bins
        self.shard_bounds = shard_bounds
        self.bin_costs = bin_costs
        self.bin_groups = bin_groups
        self._perm = build_serpentine_workmatched_perm(
            shard_bounds, bin_costs, self.B, self.bl, self.work_match_block, self.data_seed, ep,
            bin_groups=bin_groups,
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
                        self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                        orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                        exact_win_hygiene=self.exact_win_hygiene, offs=self.offs, canon_lut=self.canon_lut,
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




# --------------------- Clock-Fraction WSD Schedule + Multi-Horizon MTP Adapter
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

    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor, tf_drop_p: float = 0.0, training: bool = False) -> torch.Tensor:
        dt = h_sel.dtype
        D = self.d
        parts = [F.rms_norm(h_sel.float(), (D,), weight=self.ln_h.float(), eps=self.eps).to(dt)]
        for e in e_toks:
            en = F.rms_norm(e.float(), (D,), eps=self.eps).to(dt)
            if training and tf_drop_p > 0.0:
                keep = (torch.rand((en.shape[0], 1), device=en.device) >= tf_drop_p).to(dt)
                en = en * (keep / max(1e-4, 1.0 - tf_drop_p))
            parts.append(en)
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
    stage2_end: float = 0.75,
):
    """Continuous clock-fraction WSD / AIR (`arXiv:2610.40362`, `q(u)=(1+8u)^(-1/2)`) + smooth SDE critical-batch
    compensation (`R_B ** crit_batch_exp`) + target annealing + MomCooldown.
    """
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        if lr_sched == "air":
            q_u = (1.0 + 8.0 * cd_prog) ** -0.5
            f_air = max(0.0, min(1.0, 1.5 * (q_u - (1.0 / 3.0))))
            wsd_f = min_lr_frac + (1.0 - min_lr_frac) * f_air
        elif lr_sched == "wsd_air_s3" and stage2_end < 0.999 and t_frac > stage2_end:
            cd_s3 = min(1.0, max(0.0, (stage2_end - stable_end) / max(1e-6, wsd_decay)))
            wsd_f_s3 = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_s3)
            u_s3 = min(1.0, max(0.0, (t_frac - stage2_end) / max(1e-6, 1.0 - stage2_end)))
            q_u = (1.0 + 8.0 * u_s3) ** -0.5
            f_air = max(0.0, min(1.0, 1.5 * (q_u - (1.0 / 3.0))))
            wsd_f = min_lr_frac + (wsd_f_s3 - min_lr_frac) * f_air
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


@torch.no_grad()
def eval_trunk_bpb_decomposed(
    model,
    ctok,
    toks,
    cats,
    offs,
    val_docs,
    rank: int,
    world: int,
    bf16_layer_views=None,
    w_ve_all_leaf=None,
    head_weight=None,
    max_wins: int = 0,
) -> tuple[float, float, float, int]:
    """Exact distributed pure-static `tool_args` BPB decomposed into `(total, synth[cat=6], copy[cat=7], bytes)`."""
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    W = head_weight if head_weight is not None else model.lm_head.weight
    b_f = model.head_bias.float() if getattr(model, "head_bias", None) is not None else None

    w_eff = max(1, int(world))
    cap_wins = (int(max_wins) * w_eff) if max_wins > 0 else 0
    all_wins = []
    for doc in val_docs:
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
            c_tail0 = np.asarray(cats[slo + lo + score_from : slo + hi], dtype=np.uint8) % 10
            if np.any((c_tail0 == 6) | (c_tail0 == 7)):
                all_wins.append((slo + lo, slo + hi, score_from))
                if cap_wins > 0 and len(all_wins) >= cap_wins:
                    break
            if hi >= n:
                break
            prev_hi = hi
            lo += S
        if cap_wins > 0 and len(all_wins) >= cap_wins:
            break

    tot_nll = 0.0
    tot_bytes = 0
    syn_nll = 0.0
    syn_bytes = 0
    cpy_nll = 0.0
    cpy_bytes = 0
    for w_lo, w_hi, score_from in all_wins[rank::w_eff]:
        ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
        cats_np = np.asarray(cats[w_lo:w_hi], dtype=np.uint8) % 10
        c_tail = cats_np[score_from:]
        arg_mask = (c_tail == 6) | (c_tail == 7)
        if np.any(arg_mask):
            rel_pos = np.flatnonzero(arg_mask)
            q_pos_np = rel_pos + (score_from - 1)
            is_syn_np = (c_tail[rel_pos] == 6)
            ids = torch.from_numpy(ids_np).to(device)
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            sl = (~dk) | (ids == eot_id) if (eot_id is not None and eot_id >= 0) else (~dk)
            if bf16_layer_views is not None:
                h = model.hidden(
                    ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                    log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                    sink_local=sl,
                    bf16_layer_views=bf16_layer_views,
                    w_ve_all_leaf=w_ve_all_leaf,
                )
            else:
                h = model.hidden(
                    ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                    log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                    sink_local=sl,
                )
            q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
            tgt = ids.index_select(0, q_ix + 1)
            W_dt = W.to(h.dtype)
            nll_parts = []
            for c0 in range(0, len(q_ix), 512):
                qc = q_ix[c0 : c0 + 512]
                tc = tgt[c0 : c0 + 512]
                logits = (h.index_select(0, qc) @ W_dt.t()).float()
                if b_f is not None:
                    logits.add_(b_f)
                lse = torch.logsumexp(logits, dim=-1)
                nll = lse - logits.gather(1, tc[:, None])[:, 0]
                nll_parts.append(nll)
            nll_all_np = torch.cat(nll_parts, dim=0).cpu().numpy()
            b_arr = pb_lens[ids_np[q_pos_np + 1]]
            tot_nll += float(nll_all_np.sum())
            tot_bytes += int(b_arr.sum())
            if np.any(is_syn_np):
                syn_nll += float(nll_all_np[is_syn_np].sum())
                syn_bytes += int(b_arr[is_syn_np].sum())
            is_cpy_np = ~is_syn_np
            if np.any(is_cpy_np):
                cpy_nll += float(nll_all_np[is_cpy_np].sum())
                cpy_bytes += int(b_arr[is_cpy_np].sum())

    stats = torch.tensor(
        [tot_nll, float(tot_bytes), syn_nll, float(syn_bytes), cpy_nll, float(cpy_bytes)],
        dtype=torch.float64, device=device,
    )
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    s_cpu = stats.cpu().tolist()
    ln2 = math.log(2.0)
    b_tot = int(round(s_cpu[1]))
    b_syn = int(round(s_cpu[3]))
    b_cpy = int(round(s_cpu[5]))
    bpb_tot = (s_cpu[0] / ln2) / float(b_tot) if b_tot > 0 else 99.0
    bpb_syn = (s_cpu[2] / ln2) / float(b_syn) if b_syn > 0 else 99.0
    bpb_cpy = (s_cpu[4] / ln2) / float(b_cpy) if b_cpy > 0 else 99.0
    return bpb_tot, bpb_syn, bpb_cpy, b_tot


@torch.no_grad()
def calibrate_head_temperature(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    toks,
    cats,
    offs: np.ndarray,
    val_docs: list[int],
    rank: int,
    world: int,
    max_wins: int = 0,
) -> tuple[float, float, float, float]:
    """Single-pass post-SWA unseen-repo `lm_head` inverse-temperature folding (`Guo et al. 2017`).

    Compensates `AdamH`'s frozen `||W_head||_F` logit-scale drift over multi-epoch training at 0 inference FLOPs.
    """
    has_hb = getattr(model, "head_bias", None) is not None
    grid = [round(0.76 + 0.02 * k, 2) for k in range(21 if has_hb else 17)]
    idx_one = grid.index(1.0)
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    W_dt = model.lm_head.weight
    b_f = model.head_bias.float() if has_hb else None

    w_eff = max(1, int(world))
    cap_wins = (int(max_wins) * w_eff) if max_wins > 0 else 0
    all_wins = []
    for doc in val_docs:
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
            c_tail0 = np.asarray(cats[slo + lo + score_from : slo + hi], dtype=np.uint8) % 10
            if np.any((c_tail0 == 6) | (c_tail0 == 7)):
                all_wins.append((slo + lo, slo + hi, score_from))
                if cap_wins > 0 and len(all_wins) >= cap_wins:
                    break
            if hi >= n:
                break
            prev_hi = hi
            lo += S
        if cap_wins > 0 and len(all_wins) >= cap_wins:
            break

    nll_sums = [0.0] * len(grid)
    h0_sums = [0.0] * len(grid)
    h1_sums = [0.0] * len(grid)
    syn_sums = [0.0] * len(grid)
    cpy_sums = [0.0] * len(grid)
    tot_bytes = 0
    h0_bytes = 0
    h1_bytes = 0
    syn_bytes = 0
    cpy_bytes = 0
    for w_idx, (w_lo, w_hi, score_from) in enumerate(all_wins[rank::w_eff]):
        is_h1 = (w_idx & 1) == 1
        ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
        cats_np = np.asarray(cats[w_lo:w_hi], dtype=np.uint8) % 10
        c_tail = cats_np[score_from:]
        arg_mask = (c_tail == 6) | (c_tail == 7)
        if np.any(arg_mask):
            rel_pos = np.flatnonzero(arg_mask)
            q_pos_np = rel_pos + (score_from - 1)
            is_syn_t = torch.from_numpy((c_tail[rel_pos] == 6)).to(device=device)
            has_syn = bool(is_syn_t.any().item())
            has_cpy = bool((~is_syn_t).any().item())
            ids = torch.from_numpy(ids_np).to(device)
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            sl = (~dk) | (ids == eot_id) if (eot_id is not None and eot_id >= 0) else (~dk)
            h = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                sink_local=sl,
            )
            q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
            tgt = ids.index_select(0, q_ix + 1)
            w_cur = W_dt.to(h.dtype)
            for c0 in range(0, len(q_ix), 512):
                qc = q_ix[c0 : c0 + 512]
                tc = tgt[c0 : c0 + 512]
                sc = is_syn_t[c0 : c0 + 512]
                logits = (h.index_select(0, qc) @ w_cur.t()).float()
                if b_f is not None:
                    logits.add_(b_f)
                t_log = logits.gather(1, tc[:, None])[:, 0]
                for g_i, it in enumerate(grid):
                    nll_g = torch.logsumexp(logits * it, dim=-1) - t_log * it
                    s_val = float(nll_g.sum().item())
                    nll_sums[g_i] += s_val
                    if is_h1:
                        h1_sums[g_i] += s_val
                    else:
                        h0_sums[g_i] += s_val
                    if has_syn:
                        syn_sums[g_i] += float(nll_g[sc].sum().item())
                    if has_cpy:
                        cpy_sums[g_i] += float(nll_g[~sc].sum().item())
            b_arr = pb_lens[ids_np[q_pos_np + 1]]
            is_syn_np = (c_tail[rel_pos] == 6)
            w_b = int(b_arr.sum())
            tot_bytes += w_b
            if is_h1:
                h1_bytes += w_b
            else:
                h0_bytes += w_b
            if np.any(is_syn_np):
                syn_bytes += int(b_arr[is_syn_np].sum())
            if np.any(~is_syn_np):
                cpy_bytes += int(b_arr[~is_syn_np].sum())

    G = len(grid)
    stats = torch.tensor(
        nll_sums + syn_sums + cpy_sums + h0_sums + h1_sums
        + [float(tot_bytes), float(syn_bytes), float(cpy_bytes), float(h0_bytes), float(h1_bytes)],
        dtype=torch.float64, device=device,
    )
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    s_cpu = stats.cpu().tolist()
    ln2 = math.log(2.0)
    b_tot = int(round(s_cpu[5 * G]))
    b_syn = int(round(s_cpu[5 * G + 1]))
    b_cpy = int(round(s_cpu[5 * G + 2]))
    b_h0 = int(round(s_cpu[5 * G + 3]))
    b_h1 = int(round(s_cpu[5 * G + 4]))
    if b_tot < 256:
        bpb_1 = (s_cpu[idx_one] / ln2) / float(b_tot) if b_tot > 0 else 99.0
        syn_1 = (s_cpu[G + idx_one] / ln2) / float(b_syn) if b_syn > 0 else 99.0
        cpy_1 = (s_cpu[2 * G + idx_one] / ln2) / float(b_cpy) if b_cpy > 0 else 99.0
        return 1.0, bpb_1, syn_1, cpy_1

    bpb_1 = (s_cpu[idx_one] / ln2) / float(b_tot)
    use_split_guard = (b_h0 >= 64) and (b_h1 >= 64)
    bpb1_h0 = (s_cpu[3 * G + idx_one] / ln2) / float(max(1, b_h0))
    bpb1_h1 = (s_cpu[4 * G + idx_one] / ln2) / float(max(1, b_h1))
    best_gi = idx_one
    best_bpb = bpb_1
    for g_i in range(G):
        bpb_g = (s_cpu[g_i] / ln2) / float(b_tot)
        if bpb_g < best_bpb - 5e-5:
            if use_split_guard:
                g_h0 = (s_cpu[3 * G + g_i] / ln2) / float(b_h0)
                g_h1 = (s_cpu[4 * G + g_i] / ln2) / float(b_h1)
                if g_h0 > bpb1_h0 + 1e-6 or g_h1 > bpb1_h1 + 1e-6:
                    continue
            best_bpb = bpb_g
            best_gi = g_i
    best_it = float(grid[best_gi])
    best_syn = (s_cpu[G + best_gi] / ln2) / float(b_syn) if b_syn > 0 else 99.0
    best_cpy = (s_cpu[2 * G + best_gi] / ln2) / float(b_cpy) if b_cpy > 0 else 99.0
    if best_gi != idx_one:
        model.lm_head.weight.data.mul_(best_it)
        if getattr(model, "head_bias", None) is not None:
            model.head_bias.data.mul_(best_it)
        model._ws_dirty = True
    return best_it, best_bpb, best_syn, best_cpy


def compute_head_marginal_bias(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    p_inc: np.ndarray,
    train_excl_set: set,
    vocab_size: int,
    mode: str,
    mass_per_tok: float,
    w_cat_10: np.ndarray,
):
    """Scale-invariant Dirichlet-smoothed runtime target log-marginal bias over non-holdout sessions (`Menon et al. 2021`)."""
    t0 = time.perf_counter()
    elig = [d for d in range(len(offs)) if d not in train_excl_set and float(p_inc[d]) > 0.0]
    if not elig:
        elig = [d for d in range(len(offs)) if d not in train_excl_set] or list(range(len(offs)))
    max_docs = 4096
    if len(elig) > max_docs:
        n_e = len(elig)
        elig = [elig[(i * n_e) // max_docs] for i in range(max_docs)]
    cnt = np.zeros(vocab_size, dtype=np.float64)
    cnt_fb = np.zeros(vocab_size, dtype=np.float64) if mode == "args_only" else None
    max_toks_doc = 32768
    for d in elig:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        if hi - lo < 2:
            continue
        hi_c = min(hi, lo + 1 + max_toks_doc)
        pw = float(p_inc[d]) if float(p_inc[d]) > 0.0 else 1.0
        tk1 = np.asarray(toks[lo + 1 : hi_c], dtype=np.int64)
        ct1 = np.asarray(cats_mmap[lo + 1 : hi_c], dtype=np.int64) % 10
        if mode == "args_only":
            m_arg = (ct1 == 6) | (ct1 == 7)
            if np.any(m_arg):
                cnt += pw * np.bincount(tk1[m_arg], minlength=vocab_size)
            cnt_fb += pw * np.bincount(tk1, weights=w_cat_10[ct1], minlength=vocab_size)
        else:
            cnt += pw * np.bincount(tk1, weights=w_cat_10[ct1], minlength=vocab_size)
    used_fallback = False
    if mode == "args_only" and float(cnt.sum()) <= 0.0:
        cnt = cnt_fb
        used_fallback = True
    tot_mass = float(cnt.sum())
    if tot_mass > 0.0 and mass_per_tok > 0.0:
        scaled = cnt * ((float(mass_per_tok) * float(vocab_size)) / tot_mass)
        b_np = np.log(scaled + 1.0).astype(np.float32)
        b_np -= np.float32(b_np.mean(dtype=np.float64))
    else:
        b_np = np.zeros(vocab_size, dtype=np.float32)
    info = {
        "mode": mode,
        "mass_per_tok": float(mass_per_tok),
        "docs_used": int(len(elig)),
        "raw_mass": round(tot_mass, 2),
        "used_fallback": bool(used_fallback),
        "std": round(float(b_np.std(dtype=np.float64)), 4),
        "min": round(float(b_np.min()), 4),
        "max": round(float(b_np.max()), 4),
        "fit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return b_np, info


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
        max_ph_extra = max(32, n // 50)
        ph_extra = 0
        for i in range(n):
            if i in train_excl:
                continue
            if repos[i] and repos[i] in hold_repos:
                train_excl.add(i)
            elif int(prompt_hashes[i]) in hold_phs and ph_extra < max_ph_extra:
                train_excl.add(i)
                ph_extra += 1
    return fit_docs, val_docs, train_excl


def _run_rank0_pre_cuda_setup(args, train_dir: str, tok_src_path: str, ready_flag: str):
    global _FUSED_SETUP_CTX
    src_toks, src_offs = load_source_tokens(train_dir)
    src_dec = SourceDecoder(tok_src_path)

    # 1. Launch streaming `pyarrow` / `gzip` metadata scanner IMMEDIATELY in background
    meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)
    prejoined_meta = None
    prejoined_meta_s = 0.0
    prejoined_meta_err = None
    sub10_src_pool = None
    if args.sub10:
        smoke_sub10 = (0 < args.max_steps <= 16) and (args.seq_len < 8192)
        t_s10 = time.perf_counter()
        fast_cands = _fast_sub10_prefilter(
            src_toks, src_offs, src_dec, max_docs=(1024 if smoke_sub10 else 0)
        )
        dt_s10 = time.perf_counter() - t_s10
        min_need = 4 if (smoke_sub10 or len(src_offs) < 512) else 16
        if len(fast_cands) >= min_need:
            if smoke_sub10:
                meta_scanner.close()
            sub10_src_pool = np.asarray(fast_cands, dtype=np.int64)
            print(
                f"[meta/sub10_fast] matched={len(fast_cands)}/{len(src_offs)} in {dt_s10:.2f}s "
                f"(bg_gzip_hotswap={not smoke_sub10})",
                flush=True,
            )
        else:
            raw_meta_all, prejoined_meta_s, prejoined_meta_err = meta_scanner.try_join(
                max_wait_s=(25.0 if smoke_sub10 else float(args.meta_timeout_s)),
                force_kill=smoke_sub10,
            )
            print(
                f"[meta/sub10_gzip_fb] ok={raw_meta_all is not None} elapsed={prejoined_meta_s:.1f}s err={prejoined_meta_err}",
                flush=True,
            )
            if raw_meta_all is not None:
                prejoined_meta = raw_meta_all
                _, repos_all, _ = raw_meta_all
                sub_cands = [
                    i for i, rk in enumerate(repos_all)
                    if rk and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
                ]
                if len(sub_cands) < 8 and len(src_offs) >= 512:
                    raise RuntimeError(f"--sub10 1 matched too few sessions ({len(sub_cands)}/{len(src_offs)})")
                sub10_src_pool = np.asarray(sub_cands if len(sub_cands) >= 8 else list(range(len(src_offs))), dtype=np.int64)
            elif smoke_sub10:
                sub10_src_pool = np.asarray(list(range(min(len(src_offs), 128))), dtype=np.int64)
            else:
                raise RuntimeError(f"--sub10 1 requires repo_key metadata (err={prejoined_meta_err})")

    # 2. Fit IsoHomoCopyTikTok BPE across all CPU cores (strictly within `sub10_src_pool` when `--sub10 1`)
    t_tok0 = time.perf_counter()
    if sub10_src_pool is not None:
        pool_set = set(int(x) for x in sub10_src_pool)
        non_sub10_excl = set(range(len(src_offs))) - pool_set
        pre_hold_src = set(non_sub10_excl)
        if (args.ema_enable or args.swa_enable) and len(sub10_src_pool) >= 64:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(sub10_src_pool, size=min(64, len(sub10_src_pool) // 8), replace=False)
            pre_hold_src.update(int(x) for x in cand_pool)
    else:
        pre_hold_src = set()
        if (args.ema_enable or args.swa_enable) and len(src_offs) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(len(src_offs), size=min(192, len(src_offs) // 8), replace=False)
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
    )
    ctok.save(os.path.join(args.out, "custom_tok.json"))
    t_tok_fit = time.perf_counter() - t_tok0

    # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 9-cat pretag + hashes`
    t_retok0 = time.perf_counter()
    tagger = ToolArgsTokenTagger(ctok)
    cand_src = sub10_src_pool if sub10_src_pool is not None else np.arange(len(src_offs), dtype=np.int64)
    n_total = len(cand_src)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    n_workers = min(64, max(1, n_cpu - 2))

    if 0 < args.max_steps <= 16 and args.seq_len < 8192:
        n_use = min(n_total, max(48 if args.sub10 else 96, args.max_steps * args.batch * 10))
        cal_mb_s = 0.0
    else:
        cal_n = min(n_total, 24)
        cal_pos = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
        cal_idx = cand_src[cal_pos]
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
        cand_src[np.linspace(0, n_total - 1, n_use, dtype=np.int64)]
        if n_use < n_total
        else cand_src.copy()
    )
    eff_workers = min(n_workers, max(1, len(doc_indices)))
    sel_src_toks = int(np.sum(src_offs[doc_indices, 1] - src_offs[doc_indices, 0])) if len(doc_indices) else 0
    est_u16_bytes = max(1 << 20, int(sel_src_toks * 2.3))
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
    return (
        src_toks, src_offs, src_dec, ctok, tagger, offs, doc_indices, prompt_hashes, sess_hashes,
        repo_fb_list, meta_scanner, prejoined_meta, prejoined_meta_s, prejoined_meta_err, tmp_dir, total_toks, ready_info,
    )


def run_pre_cuda_fused_setup(args, rank: int, world: int, t_start_epoch: float):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU."""
    train_dir = os.path.join(args.data, "train")
    tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
    ready_flag = os.path.join(args.out, "_setup_ready.json")

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        if os.path.exists(ready_flag):
            try:
                os.unlink(ready_flag)
            except OSError:
                pass
        try:
            (
                src_toks, src_offs, src_dec, ctok, tagger, offs, doc_indices, prompt_hashes, sess_hashes,
                repo_fb_list, meta_scanner, prejoined_meta, prejoined_meta_s, prejoined_meta_err,
                tmp_dir, total_toks, ready_info,
            ) = _run_rank0_pre_cuda_setup(args, train_dir, tok_src_path, ready_flag)
        except BaseException as _setup_exc:
            try:
                err_flag = ready_flag + f".err.{os.getpid()}"
                with open(err_flag, "w", encoding="utf-8") as f_ef:
                    json.dump({"ts": time.time(), "error": repr(_setup_exc)}, f_ef)
                os.replace(err_flag, ready_flag)
            except Exception:
                pass
            raise
    else:
        src_toks = src_offs = src_dec = None
        meta_scanner = None
        prejoined_meta = None
        prejoined_meta_s = 0.0
        prejoined_meta_err = None
        repo_fb_list = None
        t_wait0 = time.perf_counter()
        ready_info = None
        while time.perf_counter() - t_wait0 < 600.0:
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
        repo_fb_list, meta_scanner, (prejoined_meta, prejoined_meta_s, prejoined_meta_err), tmp_dir, ready_info,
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
    extra_builder = None
    loader = None
    _run_ok = False
    try:
        # 1-3. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL!
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, prejoined_meta_pkg, retok_tmp_dir, retok_stats,
        ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        t_tok_fit = float(retok_stats["tok_fit_s"])
        pretag_s = 0.0

        # Initialize CUDA + NCCL AFTER forked CPU workers have cleanly exited
        if use_ddp:
            if torch.cuda.is_available():
                local_rank = int(os.environ["LOCAL_RANK"])
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=180))
            else:
                dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=180))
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

        # 4. Zero-wait metadata poll + Unseen-Repo Holdout Split (`val_eval_docs`) + Selection Plan
        smoke_small = (0 < args.max_steps <= 16) or (len(offs) < 1024)
        if smoke_small:
            k_ptr_fit = 0
            k_val_eval = min(4, max(2, len(offs) // 32))
            k_seen_eval = min(4, max(2, len(offs) // 32))
        else:
            k_ptr_fit = 0
            k_val_eval = max(
                int(args.swa_val_docs) if (args.swa_enable or args.ema_enable or args.pema_enable) else 0,
                int(args.mem_seen_docs),
            )
            k_seen_eval = max(0, int(args.mem_seen_docs))

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        if rank == 0:
            try:
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                if prejoined_meta_pkg[0] is not None:
                    raw_meta, meta_s, meta_err = prejoined_meta_pkg
                    meta_pending = False
                else:
                    raw_meta, meta_s, meta_err = meta_scanner.try_join(
                        max_wait_s=(3.5 if (args.max_steps == 0 and device.type == "cuda") else 0.05),
                        force_kill=False,
                    )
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
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    golden_part_tile=bool(args.golden_part_tile),
                )
                sel_stats["golden_part_tile"] = bool(args.golden_part_tile)
                sel_stats["meta_pending_s1"] = bool(meta_pending)
                sel_stats["n_ptr_fit"] = len(ptr_fit_docs)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                plan_pkg = (
                    shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, sorted(train_excl_set),
                    p_inc, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending), None,
                )
            except Exception as _plan_exc:
                traceback.print_exc()
                plan_pkg = (None, 0, 1, [], [], [], None, None, {}, 0.0, repr(_plan_exc), False, repr(_plan_exc))
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if plan_pkg[12] is not None:
            raise RuntimeError(f"rank-0 selection plan failed: {plan_pkg[12]}")
        (
            shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, train_excl_list,
            p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending, _,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)

        # Sample fixed `seen_eval_docs` strictly from active training repos (`p_inc > 0`, `not in train_excl_set`) for mem_gap
        seen_cand = [
            i for i in range(len(offs))
            if (i not in train_excl_set) and (p_inc[i] >= 0.5) and (4096 <= (int(offs[i, 1]) - int(offs[i, 0])) <= 49152)
        ]
        if len(seen_cand) < max(2, k_seen_eval):
            seen_cand = [i for i in range(len(offs)) if i not in train_excl_set]
        if k_seen_eval > 0 and len(seen_cand) > 0:
            rng_seen = np.random.default_rng((args.seed, 71717))
            seen_eval_docs = sorted(int(x) for x in rng_seen.choice(seen_cand, size=min(k_seen_eval, len(seen_cand)), replace=False))
        else:
            seen_eval_docs = []

        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)]

        def _compute_eff_epoch_toks(offs_arr, p_inc_arr, excl_s) -> float:
            lens_f = np.maximum(1.0, (offs_arr[:, 1] - offs_arr[:, 0]).astype(np.float64))
            mask_f = np.ones(len(offs_arr), dtype=np.float64)
            if excl_s:
                mask_f[np.fromiter(excl_s, dtype=np.int64)] = 0.0
            return float(max(1.0, float(np.sum(lens_f * p_inc_arr * mask_f))))

        eff_epoch_toks = _compute_eff_epoch_toks(offs, p_inc, train_excl_set)
        cur_prim_meta = active_meta if rank == 0 else None

        # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule (with 24L+ 32K tok/GPU VRAM guard)
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        s3_mult = max(1, int(args.stage3_b_mult))
        if int(args.layers) >= 22 and T_final >= 32768 and (B_final * s3_mult) // max(1, world) > 1:
            s3_mult = 1
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            if T_final <= 32768:
                # Native 32K speedrun stages: 16K x 16 (262K) -> 32K x 8 (262K) -> 32K x (8 * s3_mult)
                T1 = max(128, T_final // 2)
                B1 = B_final * 2
                T2 = T_final
                B2 = B_final
                T3 = T_final
                B3 = B_final * s3_mult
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

        # Optional Stage-1 background CPU `/data/train/extra/` OpenHands `resolved=1` `<think>` pool builder
        extra_pending = False
        extra_mounted = False
        extra_summary_info = None
        if args.extra_repo_curric and len(stages) >= 3:
            if rank == 0:
                try:
                    s1_res_a = cur_prim_meta[0] if cur_prim_meta is not None else None
                    s1_repos = cur_prim_meta[1] if cur_prim_meta is not None else []
                    s1_shield = {
                        s1_repos[int(d)]
                        for d in (set(val_eval_docs) | set(ptr_fit_docs) | train_excl_set)
                        if 0 <= int(d) < len(s1_repos) and s1_repos[int(d)]
                    }
                    s1_meta_ready = (not meta_pending) and (s1_res_a is not None) and (len(s1_repos) == len(offs))
                    s1_all_r = {r for r in s1_repos if r} if s1_meta_ready else None
                    s1_res1_r = (
                        {
                            s1_repos[i_r]
                            for i_r in range(len(s1_repos))
                            if s1_repos[i_r] and int(s1_res_a[i_r]) == 1
                        }
                        if s1_meta_ready
                        else None
                    )
                    if s1_all_r is not None and len(s1_all_r) < 4:
                        s1_all_r = None
                        s1_res1_r = None
                    eff_ex_timeout = float(args.extra_timeout_s)
                    if eff_ex_timeout > 0.0 and args.max_steps == 0 and float(args.target_train_wall) > 0.0:
                        s1_cap = max(45.0, (float(args.target_train_wall) - 95.0) * float(args.stage1_end) - 20.0)
                        eff_ex_timeout = min(eff_ex_timeout, s1_cap)
                    extra_builder = EP.AsyncExtraPoolBuilder(
                        extra_root=os.path.join(args.data, "train", "extra"),
                        tok_json_path=os.path.join(args.out, "custom_tok.json"),
                        tmp_dir=retok_tmp_dir,
                        shield_repos=s1_shield,
                        timeout_s=eff_ex_timeout,
                        max_docs_per_shard=int(args.extra_max_docs_per_shard),
                        train_dir=os.path.join(args.data, "train"),
                        train_all_repos=s1_all_r,
                        train_res1_repos=s1_res1_r,
                        families=str(args.extra_families),
                        max_bash_kl=float(args.extra_max_bash_kl),
                        r01_per_repo_cap=int(args.extra_r01_cap),
                        r2_per_repo_cap=int(args.extra_r2_cap),
                        role_gate=bool(args.extra_role_gate),
                    )
                    ep_pkg = ("started", None) if extra_builder.error is None else ("failed", extra_builder.error)
                except Exception as _eb_exc:
                    traceback.print_exc()
                    ep_pkg = ("failed", repr(_eb_exc))
            else:
                ep_pkg = None
            if use_ddp:
                ep_list = [ep_pkg]
                dist.broadcast_object_list(ep_list, src=0)
                ep_pkg = ep_list[0]
            if ep_pkg[0] == "started":
                extra_pending = True
                if rank == 0:
                    print(
                        f"[extra_pool] spawned bg builder (timeout={args.extra_timeout_s}s, max_per_shard={args.extra_max_docs_per_shard})",
                        flush=True,
                    )
            elif rank == 0:
                print(f"[extra_pool] spawn_skipped err={ep_pkg[1]}", flush=True)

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

        repo_ids_box = [repo_ids]
        corpus_state = {
            "toks": toks,
            "cats": cats_mmap,
            "offs": offs,
            "shard_of": shard_of,
            "eff_shards": eff_shards,
            "sess_hashes": sess_hashes,
        }
        prim_stage_state = {
            "toks": toks,
            "cats": cats_mmap,
            "offs": offs,
            "shard_of": shard_of,
            "eff_shards": eff_shards,
            "sess_hashes": sess_hashes,
            "p_inc": p_inc,
            "repo_ids": repo_ids,
            "train_excl_set": set(train_excl_set),
            "eff_epoch_toks": float(eff_epoch_toks),
        }

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return pack_epoch_sharded_bins(
                corpus_state["offs"], T_stage, corpus_state["shard_of"], corpus_state["eff_shards"],
                resampler_box[0], corpus_state["sess_hashes"],
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=layer_windows,
                repo_ids=repo_ids_box[0],
                repo_disjoint_halves=bool(args.repo_disjoint_halves or args.cr_snr or args.lex_dmsnr),
                seed=args.seed,
                golden_part_tile=bool(args.golden_part_tile),
            )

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
            use_ptr_sink=bool(args.use_ptr_sink),
            use_k_ro_bias=bool(args.use_k_ro_bias),
            use_recency=bool(args.use_recency),
            use_lexsym_init=bool(args.use_lexsym_init),
            s_iso_init=float(args.s_iso_init),
            ctw0_diag_init=float(args.ctw0_diag_init),
            ctw0_bias_init=float(args.ctw0_bias_init),
            holo_gammas=holo_gammas,
            atom_init=float(args.atom_init),
            mlp_x0_mode=int(args.mlp_x0_mode),
            use_head_bias=bool(args.head_marginal != "none"),
        )
        model = M.MHGAU(mcfg).to(device)
        model.reset_parameters(args.seed)
        if args.head_marginal != "none":
            if rank == 0:
                try:
                    w_cat_10 = np.array(
                        [
                            args.w_tool, args.w_sys, args.w_user, args.w_think,
                            w_reply, w_tc_shell, args.w_args_synth, args.w_args_copy, args.w_copy_src, 0.0,
                        ],
                        dtype=np.float64,
                    )
                    hm_b_np, hm_info = compute_head_marginal_bias(
                        toks, cats_mmap, offs, p_inc, train_excl_set,
                        ctok.vocab_size, str(args.head_marginal), float(args.head_marginal_mass), w_cat_10,
                    )
                    hm_pkg = ("ok", hm_b_np, hm_info)
                except Exception as _hm_exc:
                    traceback.print_exc()
                    hm_pkg = ("failed", np.zeros(ctok.vocab_size, dtype=np.float32), {"mode": "fallback_zero", "err": repr(_hm_exc)})
            else:
                hm_pkg = None
            if use_ddp:
                hm_list = [hm_pkg]
                dist.broadcast_object_list(hm_list, src=0)
                hm_pkg = hm_list[0]
            _, hm_b_np, hm_info = hm_pkg
            model.head_bias.copy_(torch.from_numpy(hm_b_np).to(device=device, dtype=torch.float32))
            if rank == 0:
                print(f"[head_marginal] {hm_info}", flush=True)
        else:
            hm_info = {"mode": "none"}
        surf_rows_dev = None
        if args.use_surface_emb or args.use_surf_head:
            surf_specials = (
                list(ctok.special_tokens.values())
                + list(getattr(ctok, "system_bodies", {}).values())
                + [ctok.bos_id, ctok.eos_id]
            )
            surf_rows_dev = M.build_surface_rows(ctok.pb, tagger.canon_lut, surf_specials).to(
                device=device, dtype=torch.long
            )
            if args.use_surface_emb:
                model.surface_rows = surf_rows_dev
            if args.use_surf_head:
                model.head_surface_rows = surf_rows_dev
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
            cr_snr=bool(args.cr_snr),
            cr_snr_beta=float(args.cr_snr_beta),
            cr_snr_min=float(args.cr_snr_min),
            cr_snr_warm=int(args.cr_snr_warm),
            lex_dmsnr=bool(args.lex_dmsnr),
            lex_dmsnr_emb=bool(args.lex_dmsnr_emb),
            lex_beta=float(args.lex_beta),
            lex_w_min=float(args.lex_w_min),
            lex_warm=int(args.lex_warm),
            wd_emb=float(args.wd_emb),
            row_eq_scale=float(args.row_eq_scale),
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

        # 20-Category LUTs (`0..9` primary/`native_oh` + `10..19` `ExtraRoleGate` off-policy twins)
        orphan_p1_w = float(args.orphan_p1_scale) if args.orphan_damp else 1.0
        orphan_p2_w = float(args.orphan_scale) if args.orphan_damp else 1.0
        off_pm = float(args.extra_off_prose_mult) if args.extra_role_gate else 1.0
        off_sys_w = 0.0 if args.extra_role_gate else float(args.w_sys)
        w_dead_lut = torch.tensor(
            [
                args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                args.w_tool, 0.0, 0.0, off_pm * args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [
                0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0,
                0.0, off_sys_w, args.w_user, 0.0, off_pm * w_reply, off_pm * w_tc_shell, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        # Pass-2+ multi-epoch context-loss regularization (`sr-69/exp03-proxy-arms@559edb76` arm a4: -0.0170 BPB;
        # Caruana 1997 Multitask Learning): preserves <1-epoch tool_args focus in Pass 1 while smoothly ramping
        # context supervision across Pass 2+ (`pass_frac: 0.85 -> 2.25`) so the trunk cannot memorize the 2% tool_args tokens.
        w_dead_p2_lut = torch.tensor(
            [
                max(args.w_tool, 0.33), 0.0, 0.0, max(args.w_think, 0.50), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                max(args.w_tool, 0.33), 0.0, 0.0, off_pm * max(args.w_think, 0.50), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_ctx_p2_lut = torch.tensor(
            [
                0.0, args.w_sys, max(args.w_user, 0.50), 0.0, max(w_reply, 0.50), max(w_tc_shell, 0.55), 0.0, 0.0, 0.0, 0.0,
                0.0, off_sys_w, max(args.w_user, 0.50), 0.0, off_pm * max(w_reply, 0.50), off_pm * max(w_tc_shell, 0.55), 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_copy7_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_orphan9_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            dtype=torch.float32, device=device,
        )
        a_mask_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0,
            ],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_p2_w,
                0.0, 0.0, 0.0, 0.0, 0.0, off_pm * 0.50, 1.00, 1.00, 0.0, orphan_p2_w,
            ],
            dtype=torch.float32, device=device,
        )
        # `@sr-19` HomoConj-CE Calibration Fix: apply conjugate smoothing ONLY on unscored auxiliary
        # categories (`0:tool, 2:user, 3:think, 8:copy_src`), never biasing scored `<tool_args>` (`6, 7, 9`)!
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
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=world,
            surf_rows=(surf_rows_dev if args.use_surf_head else None),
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

            mtp_end = max(float(args.stage1_end) + 1e-4, float(args.mtp_end_frac))
            if t_frac >= mtp_end:
                mtp_scale = 0.0
            elif t_frac <= args.stage1_end:
                mtp_scale = 1.0
            else:
                mtp_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, mtp_end - args.stage1_end)

            beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
            lam2_cur = (args.mtp2_weight * mtp_scale) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * mtp_scale) if use_mtp else 0.0
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

        def run_step(
            batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, pass_frac_cur: float = 0.0, prof_tag=None,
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
            p2_prog = min(1.0, max(0.0, (pass_frac_cur - 0.75) / 0.40))
            orphan_cur = (1.0 - p2_prog) * orphan_p1_w + p2_prog * orphan_p2_w
            ctx_p = min(1.0, max(0.0, (pass_frac_cur - 0.85) / 1.40)) if args.pass_ctx_ramp else 0.0
            eff_dead_lut = ((1.0 - ctx_p) * w_dead_lut + ctx_p * w_dead_p2_lut) if ctx_p > 0.0 else w_dead_lut
            eff_ctx_lut = ((1.0 - ctx_p) * w_ctx_lut + ctx_p * w_ctx_p2_lut) if ctx_p > 0.0 else w_ctx_lut
            if t_frac_cur <= float(args.lex_fade_start):
                lex_fade_cur = 1.0
            else:
                lf_p = min(1.0, max(0.0, (t_frac_cur - float(args.lex_fade_start)) / max(1e-6, 1.0 - float(args.lex_fade_start))))
                lex_fade_cur = 1.0 - (1.0 - float(args.lex_end_fade)) * lf_p

            w_lut_cur = (
                af_dead * eff_dead_lut
                + af_cur * eff_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy7_lut
                + (w7_cur * orphan_cur) * w_orphan9_lut
            )
            w_tot = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask = a_mask_lut.index_select(0, cat_idx) * vf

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

            head_drop = float(getattr(args, "head_dropout", 0.0))
            h_ce = (
                F.dropout(h, p=head_drop, training=True)
                if (head_drop > 0.0 and model.training and lr_cur > 0.0 and t_frac_cur < 0.90)
                else h
            )
            head_bias_act = model.head_bias.to(opt.head_act.dtype) if model.head_bias is not None else None
            loss_main = CK.FusedDenseBF16CE.apply(
                h_ce, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.head_ce_target, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True, float(args.z_loss), head_bias_act,
            )

            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                emb_det = model.embed_tokens(torch.arange(ctok.vocab_size, device=device)).detach() if getattr(model, "surface_rows", None) is not None else model.embed.weight.detach()
                tf_p = float(args.mtp_tf_drop)
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    e1_2 = emb_det.index_select(0, tgt.index_select(0, idx2))
                    z2 = mtp_mod.head2(h2_in, e1_2, tf_drop_p=tf_p, training=True)
                    tgt2 = tgt.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, 0.0, head_bias_act,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    h3_in = h.index_select(0, idx3)
                    e1_3 = emb_det.index_select(0, tgt.index_select(0, idx3))
                    e2_3 = emb_det.index_select(0, tgt.index_select(0, idx3 + 1))
                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3, tf_drop_p=tf_p, training=True)
                    tgt3 = tgt.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, 0.0, head_bias_act,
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
                    leaf_dt = w_uvqk_leaf.dtype
                    g_uvqk = torch.cat(
                        [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                    ).to(leaf_dt)
                    w_uvqk_leaf.grad = g_uvqk
                    wo_leaf.grad = blk.w_o.weight.grad.to(leaf_dt)
                    if blk.mlp_dim > 0 and w_gu_leaf is not None:
                        w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0).to(leaf_dt)
                        w_down_leaf.grad = blk.w_down.weight.grad.to(leaf_dt)
                if opt.w_ve_all_leaf is not None:
                    opt.w_ve_all_leaf.grad = torch.cat(
                        [blk.w_ve.weight.grad for blk in model.layers], dim=0
                    ).to(opt.w_ve_all_leaf.dtype)
                for p in opt.muon_params:
                    p.grad = None

            wd_scale_cur = (lr_cur / max(1e-12, peak_lr)) if args.adamc_wd else 1.0
            st = opt.step(
                lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, lex_fade=lex_fade_cur,
                wd_scale=wd_scale_cur,
            )
            if args.ema_enable and lr_cur > 0.0 and t_frac_cur >= float(args.ema_start):
                opt.update_ema(float(args.ema_decay))

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    mtp_wd = 0.01 * wd_scale_cur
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

        # 7. Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes (CPU `init_sd` saves 1.83 GiB VRAM/GPU)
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
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                exact_win_hygiene=bool(args.exact_win_hygiene), offs=offs, canon_lut=tagger.canon_lut,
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
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            exact_win_hygiene=bool(args.exact_win_hygiene), offs=offs, canon_lut=tagger.canon_lut,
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
        post_cal_reserve_s = 5.0 if (args.ema_enable or args.swa_enable) else 0.0
        step_budget_s = max(10.0, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"train_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s eff_ep_toks={eff_epoch_toks/1e9:.3f}B "
                f"b24=(win_hyg={args.exact_win_hygiene},lex={args.lex_dmsnr},lex_emb={args.lex_dmsnr_emb},"
                f"surf={args.use_surface_emb},orph={args.orphan_p1_scale}->{args.orphan_scale},swa={args.swa_enable})",
                flush=True,
            )

        # 8. Clocked Speedrun Training Loop + Matched-Token Mem-Gap Curve + Dual-Window Frobenius-Sphere SWA Selection
        step = 0
        stage_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        cum_passes = 0.0
        stage_log = []
        mem_curve = []
        next_mem_tok = int(args.mem_log_tokens_m) * 1_000_000 if int(args.mem_log_tokens_m) > 0 else 0
        n_swa_target = max(1, int(args.swa_snaps))
        swa_span = max(0.02, 0.992 - float(args.swa_start))
        next_swa_frac = float(args.swa_start)
        swa_step_frac = swa_span / float(n_swa_target)
        n_swa_tight_target = max(1, int(args.swa_tight_snaps))
        swa_tight_span = max(0.015, 0.994 - float(args.swa_tight_start))
        next_swa_tight_frac = float(args.swa_tight_start)
        swa_tight_step_frac = swa_tight_span / float(n_swa_tight_target)
        ctrl_t = torch.zeros(2, dtype=torch.float32, device=device)
        elapsed_s = 0.0
        avg_dt = 0.08
        last_sync_step = 0
        last_sync_tot = 0.0
        mem_eval_since_sync = 0.0
        finalized_in_clock = False
        ema_info = {"enabled": bool(args.ema_enable or args.swa_enable), "used_mode": "raw"}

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
                stage2_end=float(stages[1][2]) if len(stages) >= 2 else float(args.stage2_end),
            )
            ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * ratio
            cum_passes += float(cur_B * cur_T) / max(1.0, eff_epoch_toks)
            pass_frac_cur = cum_passes

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult,
                pass_frac_cur=pass_frac_cur, prof_tag=prof_tag,
            )

            if args.swa_enable and lr_cur > 0.0 and t_frac_sched >= next_swa_frac:
                opt.capture_swa_snapshot(tight=False)
                while next_swa_frac <= t_frac_sched:
                    next_swa_frac += swa_step_frac
            if args.swa_enable and lr_cur > 0.0 and t_frac_sched >= next_swa_tight_frac:
                opt.capture_swa_snapshot(tight=True)
                while next_swa_tight_frac <= t_frac_sched:
                    next_swa_tight_frac += swa_tight_step_frac
            pema_min_s = min(int(args.pema_start_step), max(1, args.max_steps // 3)) if args.max_steps > 0 else int(args.pema_start_step)
            pema_iv = 1 if (args.max_steps > 0 and args.max_steps <= 32) else max(1, int(args.pema_every))
            if args.pema_enable and lr_cur > 0.0 and step >= pema_min_s and (step % pema_iv == 0):
                opt.update_pema(max(1e-5, float(t_frac_sched)), gamma=float(args.pema_gamma))

            # Matched-token seen-train vs unseen-repo memorization-gap curve (`0.25B, 0.50B, 0.75B, ...`, ~0.35s)
            if (
                next_mem_tok > 0
                and total_tokens >= next_mem_tok
                and args.max_steps == 0
                and len(val_eval_docs) > 0
                and len(seen_eval_docs) > 0
                and (est_tot + 3.0) < step_budget_s
            ):
                tm0 = time.perf_counter()
                bv_tot, bv_syn, bv_cpy, bv_b = eval_trunk_bpb_decomposed(
                    model, ctok, toks, cats_mmap, offs, val_eval_docs[:24], rank, world,
                    bf16_layer_views=(opt.bf16_layer_views if use_direct_leaf else None),
                    w_ve_all_leaf=(opt.w_ve_all_leaf if use_direct_leaf else None),
                    head_weight=(opt.head_act if use_direct_leaf else None),
                )
                bs_tot, bs_syn, bs_cpy, bs_b = eval_trunk_bpb_decomposed(
                    model, ctok, toks, cats_mmap, offs, seen_eval_docs[:24], rank, world,
                    bf16_layer_views=(opt.bf16_layer_views if use_direct_leaf else None),
                    w_ve_all_leaf=(opt.w_ve_all_leaf if use_direct_leaf else None),
                    head_weight=(opt.head_act if use_direct_leaf else None),
                )
                mem_dt_cur = time.perf_counter() - tm0
                mem_eval_since_sync += mem_dt_cur
                m_rec = {
                    "tokens_b": round(total_tokens / 1e9, 4),
                    "passes": round(pass_frac_cur, 3),
                    "step": int(step),
                    "clock_s": round(est_tot, 2),
                    "seen_bpb": round(bs_tot, 5),
                    "unseen_bpb": round(bv_tot, 5),
                    "mem_gap": round(bv_tot - bs_tot, 5),
                    "unseen_synth": round(bv_syn, 5),
                    "unseen_copy": round(bv_cpy, 5),
                    "seen_synth": round(bs_syn, 5),
                    "seen_copy": round(bs_cpy, 5),
                    "eval_s": round(mem_dt_cur, 2),
                }
                mem_curve.append(m_rec)
                if rank == 0:
                    print(f"[mem_curve] {m_rec}", flush=True)
                while next_mem_tok <= total_tokens:
                    next_mem_tok += int(args.mem_log_tokens_m) * 1_000_000

            should_finalize_now = (not finalized_in_clock) and (
                (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )
            if should_finalize_now:
                model.eval()
                if args.swa_enable and t_frac_sched >= float(args.swa_start):
                    opt.capture_swa_snapshot(tight=False)
                if args.swa_enable and t_frac_sched >= float(args.swa_tight_start):
                    opt.capture_swa_snapshot(tight=True)
                if args.pema_enable and lr_cur > 0.0:
                    opt.update_pema(max(1e-5, float(t_frac_sched)), gamma=float(args.pema_gamma))
                opt.sync_fp32_to_model(mode="raw")
                if (args.ema_enable or args.swa_enable or args.pema_enable) and len(val_eval_docs) > 0:
                    t_ema0 = time.perf_counter()
                    eval_mw = 2 if (smoke_small and device.type != "cuda") else 0
                    cand_scores = {}
                    bpb_raw, raw_syn, raw_cpy, val_b = eval_trunk_bpb_decomposed(
                        model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, max_wins=eval_mw
                    )
                    cand_scores["raw"] = round(bpb_raw, 6)
                    best_mode = "raw"
                    best_bpb = bpb_raw
                    best_syn, best_cpy = raw_syn, raw_cpy

                    cand_modes = []
                    if args.ema_enable and getattr(opt, "_ema_steps", 0) > 0:
                        cand_modes.append("ema")
                    if args.pema_enable and getattr(opt, "_pema_count", 0) >= 2:
                        cand_modes.extend(["pema_sph05", "pema_sphere", "pema_chord"])
                    if args.swa_enable and getattr(opt, "_swa_count", 0) >= 2:
                        cand_modes.extend(["swa_sph05_wide", "swa_sph07_wide", "sphere_wide", "sphere_blend75_wide"])
                    if args.swa_enable and getattr(opt, "_swa_tight_count", 0) >= 2:
                        cand_modes.extend(["sphere_tight", "sphere_blend50_tight"])

                    for cm in cand_modes:
                        opt.sync_fp32_to_model(mode=cm)
                        b_tot_c, b_syn_c, b_cpy_c, _ = eval_trunk_bpb_decomposed(
                            model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, max_wins=eval_mw
                        )
                        cand_scores[cm] = round(b_tot_c, 6)
                        if val_b > 0 and b_tot_c < best_bpb - 2e-5:
                            best_bpb = b_tot_c
                            best_mode = cm
                            best_syn, best_cpy = b_syn_c, b_cpy_c

                    opt.sync_fp32_to_model(mode=best_mode)
                    pre_cal_bpb = best_bpb
                    head_inv_tau = 1.0
                    if args.head_temp_cal and val_b >= 256:
                        head_inv_tau, best_bpb, best_syn, best_cpy = calibrate_head_temperature(
                            model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, max_wins=eval_mw
                        )
                    seen_fin = None
                    if len(seen_eval_docs) > 0:
                        s_tot, s_syn, s_cpy, _ = eval_trunk_bpb_decomposed(
                            model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world, max_wins=eval_mw
                        )
                        seen_fin = {
                            "seen_bpb": round(s_tot, 5),
                            "seen_synth": round(s_syn, 5),
                            "seen_copy": round(s_cpy, 5),
                            "mem_gap": round(best_bpb - s_tot, 5),
                        }
                    ema_info = {
                        "enabled": True,
                        "used_mode": best_mode,
                        "pema_snaps": int(getattr(opt, "_pema_count", 0)),
                        "swa_wide_snaps": int(getattr(opt, "_swa_count", 0)),
                        "swa_tight_snaps": int(getattr(opt, "_swa_tight_count", 0)),
                        "ema_steps": int(getattr(opt, "_ema_steps", 0)),
                        "candidates": cand_scores,
                        "pre_cal_bpb": round(pre_cal_bpb, 6),
                        "head_inv_tau": round(head_inv_tau, 4),
                        "best_bpb": round(best_bpb, 6),
                        "delta_vs_raw": round(best_bpb - bpb_raw, 6),
                        "unseen_synth": round(best_syn, 5),
                        "unseen_copy": round(best_cpy, 5),
                        "final_mem": seen_fin,
                        "val_bytes": int(val_b),
                        "eval_s": round(time.perf_counter() - t_ema0, 2),
                    }
                    if rank == 0:
                        print(f"[swa_select] {ema_info}", flush=True)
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
                    ctrl_t[1] = float(mem_eval_since_sync)
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t[0].item())
                sync_mem_dt = float(ctrl_t[1].item())
                if step > last_sync_step and not should_finalize_now:
                    pure_step_dt = max(0.0, (new_tot - last_sync_tot) - sync_mem_dt)
                    avg_dt = max(1e-4, pure_step_dt / float(step - last_sync_step))
                mem_eval_since_sync = 0.0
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
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f}) "
                    f"lex=({float(st.get('lex_h_gate', 1.0)):.3f},{float(st.get('lex_e_gate', 1.0)):.3f})",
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
                        ctrl_t[1] = float(mem_eval_since_sync)
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t[0].item())
                    mem_eval_since_sync = 0.0
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = elapsed_s / max(1.0, step_budget_s)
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
                    next_T, next_B, next_end_frac = stages[cur_stage_idx + 1]
                    entering_final_stg = (len(stages) >= 3) and (cur_stage_idx + 1 == len(stages) - 1)
                    extra_mount_due = bool(extra_pending and (cur_stage_idx == 0) and (len(stages) >= 3))
                    extra_unmount_due = bool(extra_mounted and entering_final_stg)
                    res1_cd_due = bool(args.res1_cooldown and entering_final_stg)
                    same_loader_shape = (
                        (next_T == cur_T)
                        and (next_B == cur_B)
                        and (not meta_pending)
                        and (not extra_mount_due)
                        and (not extra_unmount_due)
                        and (not res1_cd_due)
                    )
                    if not same_loader_shape:
                        loader.stop()

                    # Hot-swap completed background `AsyncMetadataScanner` plan at stage boundary (`~2ms`)!
                    if meta_pending:
                        if rank == 0:
                            try:
                                raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=0.25, force_kill=False)
                                still_running = (meta_err2 == "running")
                                if raw_m2 is not None:
                                    act_m2 = _slice_raw_meta(raw_m2)
                                    cur_prim_meta = act_m2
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
                                        golden_part_tile=bool(args.golden_part_tile),
                                    )
                                    sel_stats2["golden_part_tile"] = bool(args.golden_part_tile)
                                    sel_stats2["meta_hotswapped"] = True
                                    sel_stats2["n_ptr_fit"] = len(fit2)
                                    sel_stats2["n_val_eval"] = len(val2)
                                    hs_pkg = ("swapped", fit2, val2, sorted(excl2), p_inc2, repo_ids2, sel_stats2, round(meta_s2, 2), meta_err2)
                                elif still_running:
                                    hs_pkg = ("running", None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                                else:
                                    hs_pkg = ("failed", None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                            except Exception as _hs_exc:
                                traceback.print_exc()
                                hs_pkg = ("failed", None, None, None, None, None, None, 0.0, repr(_hs_exc))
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
                            repo_ids_box[0] = repo_ids
                            resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                            eff_epoch_toks = _compute_eff_epoch_toks(offs, p_inc, train_excl_set)
                            prim_stage_state["p_inc"] = p_inc
                            prim_stage_state["repo_ids"] = repo_ids
                            prim_stage_state["train_excl_set"] = set(train_excl_set)
                            prim_stage_state["eff_epoch_toks"] = float(eff_epoch_toks)
                            epoch_cache.clear()
                            seen_cand2 = [
                                i for i in range(len(offs))
                                if (i not in train_excl_set) and (p_inc[i] >= 0.5) and (4096 <= (int(offs[i, 1]) - int(offs[i, 0])) <= 49152)
                            ]
                            if k_seen_eval > 0 and len(seen_cand2) >= 2:
                                rng_s2 = np.random.default_rng((args.seed, 71717))
                                seen_eval_docs = sorted(int(x) for x in rng_s2.choice(seen_cand2, size=min(k_seen_eval, len(seen_cand2)), replace=False))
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

                    # Stage 1 -> Stage 2: Collective-safe `/data/train/extra/` OpenHands `resolved=1` `<think>` append hot-mount!
                    if extra_mount_due:
                        if rank == 0:
                            try:
                                wait_ex_s = 25.0 if (args.max_steps > 0 or int(args.extra_max_docs_per_shard) > 0) else 15.0
                                ex_res, ex_s, ex_err = extra_builder.try_join(max_wait_s=wait_ex_s, force_kill=True)
                                if ex_res is not None and len(ex_res["lengths"]) > 0:
                                    ex_lens = ex_res["lengths"]
                                    ex_rels = ex_res["rel_weights"]
                                    ex_phs = ex_res["prompt_hashes"]
                                    ex_shs = ex_res["sess_hashes"]
                                    ex_repos = ex_res["repos"]
                                    ex_sum = ex_res["summary"]
                                    n_prim = len(offs)
                                    n_ex = len(ex_lens)
                                    prim_tok_end = int(offs[-1, 1]) if n_prim > 0 else 0
                                    ex_tok_tot = int(ex_lens.sum())
                                    comb_tot_toks = prim_tok_end + ex_tok_tot
                                    merged_u16_p = os.path.join(retok_tmp_dir, "merged.u16")
                                    merged_u8_p = os.path.join(retok_tmp_dir, "merged_cats.u8")
                                    fd16 = os.open(merged_u16_p, os.O_WRONLY)
                                    try:
                                        with open(ex_sum["extra_u16_path"], "rb") as fi16:
                                            cur_b = prim_tok_end * 2
                                            while True:
                                                b = fi16.read(16 << 20)
                                                if not b:
                                                    break
                                                os.pwrite(fd16, b, cur_b)
                                                cur_b += len(b)
                                    finally:
                                        os.close(fd16)
                                    fd8 = os.open(merged_u8_p, os.O_WRONLY)
                                    try:
                                        with open(ex_sum["extra_u8_path"], "rb") as fi8:
                                            cur_b = prim_tok_end
                                            while True:
                                                b = fi8.read(16 << 20)
                                                if not b:
                                                    break
                                                os.pwrite(fd8, b, cur_b)
                                                cur_b += len(b)
                                    finally:
                                        os.close(fd8)
                                    extra_builder.close()

                                    ex_ends = prim_tok_end + np.cumsum(ex_lens, dtype=np.int64)
                                    ex_starts = np.empty_like(ex_ends)
                                    ex_starts[0] = prim_tok_end
                                    if n_ex > 1:
                                        ex_starts[1:] = ex_ends[:-1]
                                    ex_offs = np.stack([ex_starts, ex_ends], axis=1)
                                    comb_offs = np.concatenate([offs, ex_offs], axis=0)
                                    comb_phs = np.concatenate([prompt_hashes, ex_phs], axis=0)
                                    comb_shs = np.concatenate([sess_hashes, ex_shs], axis=0)

                                    prim_res_a, prim_repos_l, prim_insts_l = cur_prim_meta
                                    comb_res_a = np.concatenate([prim_res_a, np.ones(n_ex, dtype=np.int8)], axis=0)
                                    comb_repos_l = [EP.canon_repo(r) for r in prim_repos_l] + [EP.canon_repo(r) for r in ex_repos]
                                    comb_insts_l = list(prim_insts_l) + ([""] * n_ex)
                                    comb_meta = (comb_res_a, comb_repos_l, comb_insts_l)

                                    # Double-lock holdout repository & prompt-hash shield against final `val_eval_docs`!
                                    fin_hold_repos = {
                                        prim_repos_l[int(d)]
                                        for d in (set(val_eval_docs) | set(ptr_fit_docs) | prim_stage_state["train_excl_set"])
                                        if 0 <= int(d) < len(prim_repos_l) and prim_repos_l[int(d)]
                                    }
                                    sh_ex_s2, sh_sh_s2 = EP._normalize_shield_sets(fin_hold_repos)
                                    fin_hold_phs = {
                                        int(prompt_hashes[int(d)])
                                        for d in (set(val_eval_docs) | set(ptr_fit_docs))
                                        if 0 <= int(d) < len(prompt_hashes)
                                    }
                                    s2_excl = set(prim_stage_state["train_excl_set"])
                                    n_shielded_s2 = 0
                                    for j_ex in range(n_ex):
                                        if EP._is_repo_shielded(ex_repos[j_ex], sh_ex_s2, sh_sh_s2) or (int(ex_phs[j_ex]) in fin_hold_phs):
                                            s2_excl.add(n_prim + j_ex)
                                            n_shielded_s2 += 1

                                    doc_rel_s2 = np.ones(n_prim + n_ex, dtype=np.float64)
                                    doc_rel_s2[n_prim:] = float(args.extra_s2_rel) * ex_rels.astype(np.float64)
                                    p_inc_s2, repo_ids_s2, sel_stats_s2 = compute_selection_plan(
                                        comb_offs, comb_meta, comb_phs, s2_excl,
                                        T=args.seq_len,
                                        one_win_per_sess=bool(args.one_win_per_sess),
                                        tier_a_frac=args.tier_a_frac,
                                        repo_alpha=args.repo_alpha,
                                        res0_rel=args.res0_rel,
                                        dup_rel=args.dup_rel,
                                        golden_part_tile=bool(args.golden_part_tile),
                                        doc_rel_w=doc_rel_s2,
                                    )
                                    comb_shard_of, _, comb_eff_shards = assign_shards_from_prompt_hashes(
                                        comb_phs, args.stratify_shards, args.seed + 1000
                                    )
                                    ex_sum["n_shielded_post"] = int(n_shielded_s2)
                                    ex_sum["sel_s2"] = sel_stats_s2
                                    ex_pkg = (
                                        "mounted", int(comb_tot_toks), comb_offs, comb_shard_of, int(comb_eff_shards),
                                        comb_shs, sorted(s2_excl), p_inc_s2, repo_ids_s2, sel_stats_s2, ex_sum, round(ex_s, 2), None,
                                    )
                                else:
                                    extra_builder.close()
                                    ex_pkg = ("failed", 0, None, None, 1, None, None, None, None, None, None, round(ex_s, 2), ex_err or "empty_extra")
                            except Exception as _ex_exc:
                                traceback.print_exc()
                                try:
                                    extra_builder.close()
                                except Exception:
                                    pass
                                ex_pkg = ("failed", 0, None, None, 1, None, None, None, None, None, None, 0.0, repr(_ex_exc))
                        else:
                            ex_pkg = None
                        if use_ddp:
                            ex_list = [ex_pkg]
                            dist.broadcast_object_list(ex_list, src=0)
                            ex_pkg = ex_list[0]
                        extra_pending = False
                        if ex_pkg[0] == "mounted":
                            (
                                _, comb_tot_toks, comb_offs, comb_shard_of, comb_eff_shards,
                                comb_shs, s2_excl_l, p_inc_s2, repo_ids_s2, sel_stats_s2, extra_summary_info, ex_s_v, _,
                            ) = ex_pkg
                            s2_toks = np.memmap(
                                os.path.join(retok_tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(int(comb_tot_toks),)
                            )
                            s2_cats = np.memmap(
                                os.path.join(retok_tmp_dir, "merged_cats.u8"), dtype=np.uint8, mode="r", shape=(int(comb_tot_toks),)
                            )
                            s2_excl_set = set(s2_excl_l)
                            corpus_state["toks"] = s2_toks
                            corpus_state["cats"] = s2_cats
                            corpus_state["offs"] = comb_offs
                            corpus_state["shard_of"] = comb_shard_of
                            corpus_state["eff_shards"] = int(comb_eff_shards)
                            corpus_state["sess_hashes"] = comb_shs
                            repo_ids_box[0] = repo_ids_s2
                            resampler_box[0] = GoldenEpochResampler(p_inc_s2, repo_ids_s2, s2_excl_set, seed=args.seed + 1777)
                            eff_epoch_toks = _compute_eff_epoch_toks(comb_offs, p_inc_s2, s2_excl_set)
                            epoch_cache.clear()
                            ep_next = 0
                            frac_next = 0.0
                            extra_mounted = True
                            if rank == 0:
                                print(
                                    f"[extra_pool] mounted Stage-2 multi-repo pool in {ex_s_v:.1f}s: "
                                    f"extra_docs={extra_summary_info['n_docs']} extra_toks={extra_summary_info['total_toks']/1e9:.3f}B "
                                    f"eff_ep_toks={eff_epoch_toks/1e9:.3f}B sel_s2={sel_stats_s2} subsets={extra_summary_info['subsets']}",
                                    flush=True,
                                )
                        else:
                            if rank == 0:
                                print(
                                    f"[extra_pool] fallback_kept_primary elapsed={ex_pkg[11]:.1f}s err={ex_pkg[12]}",
                                    flush=True,
                                )

                    # Stage 2 -> Stage 3: Zero-I/O WSD Cooldown + SWA return to primary `/data/train` with `Res1-Target-Cooldown`!
                    elif extra_unmount_due or res1_cd_due:
                        corpus_state["toks"] = prim_stage_state["toks"]
                        corpus_state["cats"] = prim_stage_state["cats"]
                        corpus_state["offs"] = prim_stage_state["offs"]
                        corpus_state["shard_of"] = prim_stage_state["shard_of"]
                        corpus_state["eff_shards"] = prim_stage_state["eff_shards"]
                        corpus_state["sess_hashes"] = prim_stage_state["sess_hashes"]
                        s3_p_inc = prim_stage_state["p_inc"]
                        s3_repo_ids = prim_stage_state["repo_ids"]
                        s3_excl_set = prim_stage_state["train_excl_set"]
                        s3_cd_note = "kept_s1_plan"
                        if res1_cd_due:
                            if rank == 0:
                                try:
                                    if cur_prim_meta is not None:
                                        p_res_a, _, _ = cur_prim_meta
                                        lens_p = np.maximum(1.0, (offs[:, 1] - offs[:, 0]).astype(np.float64))
                                        is_h_p = np.array([i in s3_excl_set for i in range(len(offs))], dtype=bool)
                                        val_r_p = (p_res_a >= 0) & (~is_h_p)
                                        tot_tr_tok = float(lens_p[~is_h_p].sum())
                                        if int(val_r_p.sum()) >= int(0.5 * max(1, len(offs) - len(s3_excl_set))) and tot_tr_tok > 0.0:
                                            res1_tok_f = float(lens_p[(p_res_a == 1) & (~is_h_p)].sum()) / tot_tr_tok
                                        else:
                                            res1_tok_f = -1.0
                                        if 0.05 < res1_tok_f < 0.85:
                                            cd_ta = min(float(args.tier_a_frac), max(0.38, res1_tok_f + float(args.cd_res0_headroom)))
                                            cd_r0 = float(args.cd_res0_rel)
                                        else:
                                            cd_ta = float(args.tier_a_frac)
                                            cd_r0 = float(args.res0_rel)
                                        p_inc_s3, repo_ids_s3, sel_s3 = compute_selection_plan(
                                            offs, cur_prim_meta, prompt_hashes, s3_excl_set,
                                            T=args.seq_len,
                                            one_win_per_sess=bool(args.one_win_per_sess),
                                            tier_a_frac=cd_ta,
                                            repo_alpha=args.repo_alpha,
                                            res0_rel=cd_r0,
                                            dup_rel=args.dup_rel,
                                            golden_part_tile=bool(args.golden_part_tile),
                                        )
                                        sel_s3["cd_tier_a_frac"] = round(cd_ta, 4)
                                        sel_s3["cd_res0_rel"] = round(cd_r0, 4)
                                        sel_s3["res1_tok_frac"] = round(res1_tok_f, 4)
                                        cd_pkg = ("ok", p_inc_s3, repo_ids_s3, sel_s3, None)
                                    else:
                                        cd_pkg = ("fallback", None, None, None, "no_prim_meta")
                                except Exception as _cd_exc:
                                    traceback.print_exc()
                                    cd_pkg = ("failed", None, None, None, repr(_cd_exc))
                            else:
                                cd_pkg = None
                            if use_ddp:
                                cd_list = [cd_pkg]
                                dist.broadcast_object_list(cd_list, src=0)
                                cd_pkg = cd_list[0]
                            if cd_pkg[0] == "ok":
                                _, s3_p_inc, s3_repo_ids, sel_s3_info, _ = cd_pkg
                                sel_stats["stage3_cooldown"] = sel_s3_info
                                s3_cd_note = f"res1_cd(ta={sel_s3_info['cd_tier_a_frac']},r0={sel_s3_info['cd_res0_rel']})"
                            else:
                                s3_cd_note = f"cd_fallback({cd_pkg[4]})"
                        repo_ids_box[0] = s3_repo_ids
                        resampler_box[0] = GoldenEpochResampler(
                            s3_p_inc, s3_repo_ids, s3_excl_set, seed=args.seed + 2777,
                        )
                        eff_epoch_toks = _compute_eff_epoch_toks(offs, s3_p_inc, s3_excl_set)
                        epoch_cache.clear()
                        ep_next = 1
                        frac_next = 0.0
                        extra_mounted = False
                        if rank == 0:
                            print(
                                f"[extra_pool] stage3_wsd_unmount ({s3_cd_note}) -> restored 100% primary /data/train "
                                f"(eff_ep_toks={eff_epoch_toks/1e9:.3f}B, cum_passes={cum_passes:.3f})",
                                flush=True,
                            )

                    cur_stage_idx += 1
                    cur_T, cur_B, cur_end_frac = next_T, next_B, next_end_frac
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    if not same_loader_shape:
                        loader = StageLoader(
                            corpus_state["toks"], corpus_state["cats"], cur_T, cur_B, rank, world, args.seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next,
                            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                            exact_win_hygiene=bool(args.exact_win_hygiene), offs=corpus_state["offs"], canon_lut=tagger.canon_lut,
                        )
                    if rank == 0:
                        print(
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                            f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f}, seamless={same_loader_shape})",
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
            opt.sync_fp32_to_model(mode="raw")

        # Fold `@sr-51` / `@sr-26` compile-away DualSurface into `embed.weight` & `lm_head.weight` (0.0 logit diff!)
        model.fold_surface_rows()

        # KNOWN_FAILURES Item #2/#5: Cleanly barrier + destroy process group BEFORE rank-0-only disk serialization!
        if use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
            try:
                dist.destroy_process_group()
            except Exception:
                pass

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            cfg_out = {
                "model": mcfg,
                "tokenizer_path": tok_src_path,
                "train_summary": {
                    "steps": step,
                    "total_tokens": int(total_tokens),
                    "passes": round(float(cum_passes), 3),
                    "clock_s": round(t_train_done, 3),
                    "mean_step_s": round(mean_step_s, 5),
                    "tokens_per_s": int(round(overall_tok_s)),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "golden_part_tile": bool(args.golden_part_tile),
                    "head_dropout": float(args.head_dropout),
                    "wd_emb": float(args.wd_emb),
                    "stages": stage_log,
                    "smem_ce": bool(smem_ok),
                    "ce_chunk": int(ce_chunk_eff),
                    "triton_trunk": bool(M.TK._HAS_TRITON),
                    "conj_stats": conj_stats,
                    "selection": sel_stats,
                    "head_marginal": hm_info,
                    "extra_pool": extra_summary_info,
                    "mem_curve": mem_curve,
                    "ema": ema_info,
                    "b24_config": {
                        "sub10": bool(args.sub10),
                        "extra_repo_curric": bool(args.extra_repo_curric),
                        "extra_s2_rel": float(args.extra_s2_rel),
                        "extra_families": str(args.extra_families),
                        "extra_max_bash_kl": float(args.extra_max_bash_kl),
                        "extra_r01_cap": int(args.extra_r01_cap),
                        "extra_r2_cap": int(args.extra_r2_cap),
                        "extra_role_gate": bool(args.extra_role_gate),
                        "extra_off_prose_mult": float(args.extra_off_prose_mult),
                        "res1_cooldown": bool(args.res1_cooldown),
                        "cd_res0_rel": float(args.cd_res0_rel),
                        "cd_res0_headroom": float(args.cd_res0_headroom),
                        "z_loss": float(args.z_loss),
                        "repo_alpha": float(args.repo_alpha),
                        "lex_dmsnr": bool(args.lex_dmsnr),
                        "lex_dmsnr_emb": bool(args.lex_dmsnr_emb),
                        "row_eq_scale": float(args.row_eq_scale),
                        "pema_enable": bool(args.pema_enable),
                        "pema_gamma": float(args.pema_gamma),
                        "lex_beta": float(args.lex_beta),
                        "lex_w_min": float(args.lex_w_min),
                        "lex_fade_start": float(args.lex_fade_start),
                        "lex_end_fade": float(args.lex_end_fade),
                        "use_surface_emb": bool(args.use_surface_emb),
                        "use_surf_head": bool(args.use_surf_head),
                        "use_sys_macro": bool(args.use_sys_macro),
                        "n_sys_macros": int(len(getattr(ctok, "system_bodies", {}))),
                        "head_temp_cal": bool(args.head_temp_cal),
                        "repo_disjoint_halves": bool(args.repo_disjoint_halves),
                        "pass_ctx_ramp": bool(args.pass_ctx_ramp),
                        "orphan_p1_scale": float(args.orphan_p1_scale),
                        "orphan_scale": float(args.orphan_scale),
                        "stage3_b_mult": int(s3_mult),
                        "use_k_ro_bias": bool(args.use_k_ro_bias),
                        "mlp_x0_mode": int(args.mlp_x0_mode),
                        "head_marginal": str(args.head_marginal),
                        "head_marginal_mass": float(args.head_marginal_mass),
                    },
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] steps={step} toks={total_tokens/1e9:.3f}B({cum_passes:.2f}ep) "
                f"clock={t_train_done:.2f}s mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M "
                f"wall={time.perf_counter()-t_wall0:.1f}s stages={stage_log} swa={ema_info}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if meta_scanner is not None:
            meta_scanner.close()
        if extra_builder is not None:
            extra_builder.close()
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
