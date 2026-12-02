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
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,8192,2048,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=2048)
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
    ap.add_argument("--meta_timeout_s", type=float, default=260.0)
    ap.add_argument("--fix_sampler_inversion", type=int, default=1)
    ap.add_argument("--sub10", type=int, default=1)
    ap.add_argument("--sub10_prefix_docs", type=int, default=6500)
    ap.add_argument("--_sub10_worker", type=str, default="", help=argparse.SUPPRESS)
    ap.add_argument("--completep_alpha", type=float, default=0.5)
    ap.add_argument("--completep_ref_layers", type=float, default=12.0)
    ap.add_argument("--calib_tau", type=int, default=0)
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
    ap.add_argument("--dyn_eval", type=int, default=0)
    ap.add_argument("--dyn_holdout_docs", type=int, default=16)
    ap.add_argument("--dyn_chunk", type=int, default=128)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--ema_enable", type=int, default=1)
    ap.add_argument("--ema_start", type=float, default=0.80)
    ap.add_argument("--ema_decay", type=float, default=0.985)
    ap.add_argument("--ptr_enable", type=int, default=0)
    ap.add_argument("--ptr_fit_docs", type=int, default=96)
    ap.add_argument("--ptr_val_docs", type=int, default=16)
    ap.add_argument("--ptr_steps", type=int, default=160)
    ap.add_argument("--ptr_force_save", type=int, default=0)
    # Group B Unified Recipe: SpanDedup + DualSurfaceEmbedding + ChunkEMOMoE + CompleteP + Multi-Geom SWA + Static Tau
    ap.add_argument("--spandedup", type=int, default=1)
    ap.add_argument("--spandedup_sys_scale", type=float, default=0.25)
    ap.add_argument("--spandedup_lcp_scale", type=float, default=0.25)
    ap.add_argument("--spandedup_inbin_scale", type=float, default=0.50)
    ap.add_argument("--spandedup_cross_alpha", type=float, default=0.35)
    ap.add_argument("--spandedup_rare_floor", type=float, default=0.075)
    ap.add_argument("--dualsurf", type=int, default=0)
    ap.add_argument("--dualsurf_in_scale", type=float, default=0.30)
    ap.add_argument("--dualsurf_out_scale", type=float, default=0.35)
    ap.add_argument("--dualsurf_wd", type=float, default=0.01)
    ap.add_argument("--chunk_emo", type=int, default=0)
    ap.add_argument("--moe_first_k_dense", type=int, default=-1)
    ap.add_argument("--moe_num_experts", type=int, default=8)
    ap.add_argument("--moe_top_k", type=int, default=2)
    ap.add_argument("--moe_shared_dim", type=int, default=-1)
    ap.add_argument("--moe_exp_dim", type=int, default=-1)
    ap.add_argument("--moe_chunk_size", type=int, default=256)
    ap.add_argument("--moe_router_tau", type=float, default=8.0)
    ap.add_argument("--moe_bias_lr", type=float, default=2e-3)
    ap.add_argument("--moe_drop_max", type=float, default=0.05)
    ap.add_argument("--swa_enable", type=int, default=0)
    ap.add_argument("--swa_start", type=float, default=0.72)
    ap.add_argument("--swa_sphere", type=int, default=1)
    ap.add_argument("--gap_probe_every", type=int, default=800)
    ap.add_argument("--target_train_wall", type=float, default=772.0)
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
    fast_gz = shutil.which("igzip") or shutil.which("pigz")
    if fast_gz:
        p = subprocess.Popen([fast_gz, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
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
        with pa.input_stream(file_path, compression="gzip", buffer_size=8388608) as s:
            while True:
                buf = s.read(8388608)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    gz_bin = shutil.which("gzip")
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
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz", "raw.jsonl.gz"):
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
    allowed_src_indices=None,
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
    if allowed_src_indices is not None:
        base_pool = [int(i) for i in allowed_src_indices]
        avail = [i for i in base_pool if i not in excl]
        if not avail:
            avail = list(base_pool)
    else:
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
        except Exception as _rt_exc:
            traceback.print_exc()
            meta = [None, 0, 0.0, repr(_rt_exc)]
    else:
        meta = [None, 0, 0.0, None]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[3] is not None:
        raise RuntimeError(f"Rank-0 retokenize prep failed: {meta[3]}")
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


def pick_unseen_holdout_docs(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    k_holdout: int,
    seed: int,
    seq_len: int,
    forbidden_repos=None,
    forbidden_phs=None,
):
    """Picks up to `k_holdout` repo-unique small-repo (or singleton-prompt) sessions strictly from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < max(64, k_holdout * 6):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))
    rng = np.random.default_rng((seed, 271828))

    forb_r = set(forbidden_repos) if forbidden_repos else set()
    forb_p = {int(x) for x in forbidden_phs} if forbidden_phs else set()
    selected = []
    used_idx = set()
    used_repos = set(forb_r)
    if meta is not None:
        res_arr, repos, _ = meta
        rc = collections.Counter(r for r in repos if r)
        known_res = (res_arr >= 0) if res_arr is not None else np.zeros(n, dtype=bool)
        p_res1 = float(np.mean(res_arr[known_res] == 1)) if np.any(known_res) else -1.0
        prefer_res1 = (0.05 < p_res1 < 0.95)
        for max_rc in (1, 3, 6):
            if len(selected) >= k_holdout:
                break
            tier = [
                i for i in range(n)
                if repos[i] and (1 <= rc[repos[i]] <= max_rc)
                and (repos[i] not in used_repos) and (int(prompt_hashes[i]) not in forb_p)
                and (i not in used_idx) and (min_l <= lens[i] <= max_l)
            ]
            if not tier:
                continue
            rng.shuffle(tier)
            if prefer_res1:
                tier.sort(key=lambda idx_i: 0 if int(res_arr[idx_i]) == 1 else 1)
            for idx_i in tier:
                rk = repos[idx_i]
                if rk in used_repos or int(prompt_hashes[idx_i]) in forb_p:
                    continue
                used_repos.add(rk)
                used_idx.add(int(idx_i))
                selected.append(int(idx_i))
                if len(selected) >= k_holdout:
                    break

    repos_fb = meta[1] if meta is not None else None
    if len(selected) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        extra = [
            i for i in range(n)
            if pc[int(prompt_hashes[i])] == 1 and int(prompt_hashes[i]) not in forb_p
            and (repos_fb is None or not repos_fb[i] or repos_fb[i] not in used_repos)
            and min_l <= lens[i] <= max_l and i not in used_idx
        ]
        rng.shuffle(extra)
        for idx_i in extra:
            if repos_fb is not None and repos_fb[idx_i]:
                if repos_fb[idx_i] in used_repos:
                    continue
                used_repos.add(repos_fb[idx_i])
            used_idx.add(int(idx_i))
            selected.append(int(idx_i))
            if len(selected) >= k_holdout:
                break
    if len(selected) < k_holdout:
        extra2 = [
            i for i in range(n)
            if lens[i] >= min_l and i not in used_idx
            and int(prompt_hashes[i]) not in forb_p
            and (repos_fb is None or not repos_fb[i] or repos_fb[i] not in forb_r)
        ]
        rng.shuffle(extra2)
        for idx_i in extra2:
            used_idx.add(int(idx_i))
            selected.append(int(idx_i))
            if len(selected) >= k_holdout:
                break
    return sorted(selected[:k_holdout])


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

    q_raw = np.ones(N, dtype=np.float64)
    if use_res:
        q_raw[res_arr == 0] *= float(res0_rel)
    if use_inst:
        q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    if fix_sampler_inversion:
        score = repo_w[repo_ids] * q_raw
    else:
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


def compute_spandedup_tables(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    ctok,
    meta,
    train_excl_set: set,
):
    """Runtime-only (`--data` derived, zero hardcoded strings) system/instance LCP bounds + rare-identifier mask."""
    t0 = time.perf_counter()
    N = len(offs)
    V = int(ctok.vocab_size)
    sys_lcp = np.zeros(N, dtype=np.int32)
    inst_lcp = np.zeros(N, dtype=np.int32)
    is_lcp_prim = np.ones(N, dtype=bool)
    is_rare_tok = np.zeros(V, dtype=bool)
    if N == 0:
        return sys_lcp, inst_lcp, is_lcp_prim, is_rare_tok, {"n_docs": 0}

    MAX_P = 4096
    train_ids = [i for i in range(N) if i not in train_excl_set]
    if len(train_ids) >= 4:
        # 1. Sample up to 128 training trajectories to skip universal shared prefix during Timsort
        samp = train_ids[::max(1, len(train_ids) // 128)][:128]
        lo0 = int(offs[samp[0], 0])
        s0 = np.asarray(toks[lo0 : min(int(offs[samp[0], 1]), lo0 + MAX_P)])
        agree_lim = len(s0)
        for si in samp[1:]:
            loi = int(offs[si, 0])
            ai = np.asarray(toks[loi : min(int(offs[si, 1]), loi + agree_lim)])
            if len(ai) < agree_lim:
                agree_lim = len(ai)
            if agree_lim == 0:
                break
            df = np.flatnonzero(ai[:agree_lim] != s0[:agree_lim])
            if len(df) > 0:
                agree_lim = int(df[0])
        skip = max(0, agree_lim - 4)
        s0_pre_b = s0[:skip].tobytes() if skip > 0 else b""

        keys = []
        for i in train_ids:
            lo = int(offs[i, 0])
            hi = min(int(offs[i, 1]), lo + MAX_P)
            if skip > 0 and (hi - lo) >= skip and toks[lo : lo + skip].tobytes() == s0_pre_b:
                keys.append((1, toks[lo + skip : hi].tobytes()))
            else:
                keys.append((0, toks[lo:hi].tobytes()))
        order = sorted(range(len(train_ids)), key=keys.__getitem__)

        M_tr = len(order)
        adj_lcp = np.zeros(M_tr - 1, dtype=np.int32)
        for k in range(M_tr - 1):
            i1, i2 = order[k], order[k + 1]
            d1, d2 = train_ids[i1], train_ids[i2]
            lo1, hi1 = int(offs[d1, 0]), min(int(offs[d1, 1]), int(offs[d1, 0]) + MAX_P)
            lo2, hi2 = int(offs[d2, 0]), min(int(offs[d2, 1]), int(offs[d2, 0]) + MAX_P)
            if keys[i1][0] == 1 and keys[i2][0] == 1:
                a = toks[lo1 + skip : hi1]
                b = toks[lo2 + skip : hi2]
                m = min(len(a), len(b))
                df = np.flatnonzero(a[:m] != b[:m]) if m > 0 else ()
                adj_lcp[k] = skip + (int(df[0]) if len(df) > 0 else m)
            else:
                a = toks[lo1:hi1]
                b = toks[lo2:hi2]
                m = min(len(a), len(b))
                df = np.flatnonzero(a[:m] != b[:m]) if m > 0 else ()
                adj_lcp[k] = int(df[0]) if len(df) > 0 else m

        res_arr = meta[0] if meta is not None else np.full(N, -1, dtype=np.int8)
        inst_list = meta[2] if (meta is not None and len(meta) >= 3 and meta[2] is not None) else ([""] * N)
        has_inst_meta = sum(1 for i in train_ids if inst_list[i]) >= (len(train_ids) // 2)
        valid_r = np.array([res_arr[i] >= 0 for i in train_ids], dtype=bool)
        p_r1 = float(np.mean(res_arr[train_ids][valid_r] == 1)) if np.any(valid_r) else 0.5
        use_res = (int(valid_r.sum()) >= len(train_ids) // 2) and (0.05 < p_r1 < 0.95)
        lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
        med_len = int(np.median(lens[train_ids]))

        # `K_TMPL` (~16 neighbors, <= M_tr // 4) captures any corpus-wide shared system + Turn-1 template header
        # purely as a runtime function of `--data`, while never spanning an individual issue's multi-attempt cluster.
        K_TMPL = min(16, max(1, M_tr // 4))
        tmpl_lcp = np.zeros(N, dtype=np.int32)
        for k in range(M_tr):
            d_i = train_ids[order[k]]
            l_prev = int(adj_lcp[k - 1]) if k > 0 else 0
            l_next = int(adj_lcp[k]) if k + 1 < M_tr else 0
            best_s = 0
            if k >= K_TMPL:
                best_s = max(best_s, int(adj_lcp[k - K_TMPL : k].min()))
            if k + K_TMPL < M_tr:
                best_s = max(best_s, int(adj_lcp[k : k + K_TMPL].min()))
            # Cap `sys_lcp` at Turn-0 `cat == 1` boundary and `tmpl_lcp`/`inst_lcp` at Turn-1 assistant boundary
            lo_d = int(offs[d_i, 0])
            hi_d = min(int(offs[d_i, 1]), lo_d + MAX_P)
            c_head = np.asarray(cats_mmap[lo_d:hi_d], dtype=np.uint8)
            if len(c_head) > 2:
                asst_pos = np.flatnonzero((c_head >= 3) & (c_head <= 7))
                cap_inst = int(asst_pos[0]) if len(asst_pos) > 0 else len(c_head)
                usr_or_asst = np.flatnonzero((c_head == 2) | ((c_head >= 3) & (c_head <= 7)))
                search_end = int(usr_or_asst[0]) if len(usr_or_asst) > 0 else len(c_head)
                sys_pos = np.flatnonzero(c_head[:search_end] == 1)
                cap_sys = (int(sys_pos[-1]) + 1) if len(sys_pos) > 0 else 0
            else:
                cap_sys = cap_inst = len(c_head)
            sys_lcp[d_i] = min(best_s, cap_sys)
            tmpl_lcp[d_i] = max(sys_lcp[d_i], min(best_s, cap_inst))
            raw_inst = max(l_prev, l_next)
            inst_lcp[d_i] = min(raw_inst, cap_inst) if raw_inst > tmpl_lcp[d_i] + 32 else sys_lcp[d_i]

        # Connected shared-prompt components in sorted order (`adj_lcp[k] > max(tmpl_lcp) + 32` and matching `instance_id`
        # when metadata is present): mark 1 primary attempt per duplicate-prompt group
        is_lcp_prim[:] = False
        for h_i in train_excl_set:
            if 0 <= h_i < N:
                is_lcp_prim[h_i] = True
        g_start = 0
        while g_start < M_tr:
            g_end = g_start + 1
            while g_end < M_tr:
                d_prev = train_ids[order[g_end - 1]]
                d_cur = train_ids[order[g_end]]
                thr = max(int(tmpl_lcp[d_prev]), int(tmpl_lcp[d_cur])) + 32
                same_inst_ok = (
                    (inst_list[d_prev] == inst_list[d_cur] and bool(inst_list[d_prev]))
                    if has_inst_meta
                    else True
                )
                if same_inst_ok and int(adj_lcp[g_end - 1]) > thr:
                    g_end += 1
                else:
                    break
            grp_docs = [train_ids[order[q]] for q in range(g_start, g_end)]
            if len(grp_docs) == 1:
                is_lcp_prim[grp_docs[0]] = True
                inst_lcp[grp_docs[0]] = sys_lcp[grp_docs[0]]
            else:
                best_d = max(
                    grp_docs,
                    key=lambda idx: (
                        (1 if (use_res and res_arr[idx] == 1) else 0),
                        -abs(int(lens[idx]) - med_len),
                        -idx,
                    ),
                )
                is_lcp_prim[best_d] = True
            g_start = g_end

    # 2. Runtime rare-identifier vocabulary table (`zhongyu 2026`): bottom-65% frequency alphanumeric/identifier tokens
    has_ident_char = np.zeros(V, dtype=bool)
    for v_i in range(V):
        raw_b = ctok.id_to_bytes(v_i) if hasattr(ctok, "id_to_bytes") else b""
        if raw_b:
            for ch in raw_b:
                if (65 <= ch <= 90) or (97 <= ch <= 122) or (48 <= ch <= 57) or ch == 95:
                    has_ident_char[v_i] = True
                    break
    if not np.any(has_ident_char):
        # Fallback via decoded token strings on `CopyTikTok`
        for v_i in range(V):
            try:
                s_tok = ctok.decode([v_i])
            except Exception:
                s_tok = ""
            if any(c.isalnum() or c == "_" for c in s_tok):
                has_ident_char[v_i] = True

    tot_toks = len(toks)
    if tot_toks > 0 and len(train_ids) > 0:
        n_samp_docs = min(len(train_ids), 2048)
        samp_docs = train_ids[::max(1, len(train_ids) // n_samp_docs)][:n_samp_docs]
        cnts = np.zeros(V, dtype=np.int64)
        budget_toks = 16_000_000
        seen_t = 0
        for d_i in samp_docs:
            lo_d, hi_d = int(offs[d_i, 0]), int(offs[d_i, 1])
            sl_d = np.asarray(toks[lo_d : min(hi_d, lo_d + 16384)], dtype=np.int64)
            cnts += np.bincount(sl_d, minlength=V)[:V]
            seen_t += len(sl_d)
            if seen_t >= budget_toks:
                break
        ident_cnts = cnts[has_ident_char & (cnts > 0)]
        if len(ident_cnts) >= 16:
            f_cut = float(np.quantile(ident_cnts, 0.65))
            is_rare_tok = has_ident_char & (cnts <= max(1.0, f_cut))
        else:
            is_rare_tok = has_ident_char

    tr_mask = np.zeros(N, dtype=bool)
    tr_mask[train_ids] = True
    dup_inst_docs = int(np.sum(tr_mask & (inst_lcp > sys_lcp + 24)))
    stats = {
        "med_sys_lcp": int(np.median(sys_lcp[tr_mask])) if np.any(tr_mask) else 0,
        "med_inst_lcp_dup": int(np.median(inst_lcp[tr_mask & (inst_lcp > sys_lcp + 24)])) if dup_inst_docs > 0 else 0,
        "dup_inst_docs": dup_inst_docs,
        "non_prim_docs": int(np.sum(tr_mask & (~is_lcp_prim))),
        "rare_vocab": int(is_rare_tok.sum()),
        "lcp_s": round(time.perf_counter() - t0, 2),
    }
    return sys_lcp, inst_lcp, is_lcp_prim, is_rare_tok, stats


def select_seen_probe_docs(offs: np.ndarray, meta, p_inc: np.ndarray, val_docs, train_excl_set: set, seed: int):
    """Selects fixed Tier-A `resolved=1` training sessions length-matched to `val_docs` + `val_res1_set`."""
    N = len(offs)
    k_target = max(2, len(val_docs))
    res_arr = meta[0] if meta is not None else np.full(N, -1, dtype=np.int8)
    val_res1 = [int(d) for d in val_docs if 0 <= int(d) < N and res_arr[int(d)] == 1]
    val_res1_set = set(val_res1) if len(val_res1) >= max(1, len(val_docs) // 4) else set(int(d) for d in val_docs)

    lens = offs[:, 1] - offs[:, 0]
    if len(val_docs) > 0:
        v_lens = lens[np.asarray(val_docs, dtype=np.int64)]
        min_l = int(max(512, int(v_lens.min()) // 2))
        max_l = int(max(4096, int(float(v_lens.max()) * 1.25)))
    else:
        min_l, max_l = 512, 65536

    cands = [
        i for i in range(N)
        if (i not in train_excl_set)
        and (p_inc[i] >= 0.95)
        and (res_arr[i] == 1)
        and (min_l <= int(lens[i]) <= max_l)
    ]
    if len(cands) < k_target:
        cands = [
            i for i in range(N)
            if (i not in train_excl_set) and (p_inc[i] > 0.5) and (min_l <= int(lens[i]) <= max_l)
        ]
    if len(cands) < k_target:
        cands = [i for i in range(N) if i not in train_excl_set]
    rng = np.random.default_rng((int(seed), 606011))
    cands = list(cands)
    rng.shuffle(cands)
    seen_docs = sorted(int(x) for x in cands[:k_target])
    return seen_docs, sorted(val_res1_set)


def assemble_and_tag_bin_fast(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    segs,
    T: int,
    bos_id: int,
    eos_id: int,
    orphan_damp: bool = True,
    orphan_prefix: int = 4096,
    offs: np.ndarray = None,
    sys_lcp: np.ndarray = None,
    inst_lcp: np.ndarray = None,
    is_lcp_prim: np.ndarray = None,
    ep: int = 0,
):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` + `SpanDedup` prefix flags (`1=sys, 2=dup_lcp`)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    prefs = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    use_lcp = (offs is not None) and (sys_lcp is not None) and (inst_lcp is not None) and (is_lcp_prim is not None)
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
            if use_lcp:
                doc_lo = int(offs[s_idx, 0])
                rel_base = a_lo - doc_lo
                l_sys = int(sys_lcp[s_idx])
                k_sys_lo = max(sf, 64 - rel_base)
                k_sys_hi = min(L, l_sys - rel_base)
                if k_sys_hi > k_sys_lo:
                    prefs[pos + k_sys_lo : pos + k_sys_hi] = 1
                if (not bool(is_lcp_prim[s_idx])) or (ep >= 1):
                    l_inst = int(inst_lcp[s_idx])
                    k_dup_lo = max(sf, l_sys - rel_base)
                    k_dup_hi = min(L, l_inst - rel_base)
                    if k_dup_hi > k_dup_lo:
                        prefs[pos + k_dup_lo : pos + k_dup_hi] = 2
        elif sf < L:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = 6
        pos += L
    _pad_tail_2048(ids, pos, T, eos_id)
    return ids, cats, prefs, elig_tgt


def build_dense_targets(
    ids_2d: np.ndarray,
    cats_2d: np.ndarray,
    prefs_2d: np.ndarray,
    elig_tgt_2d: np.ndarray,
    eos_id: int,
):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    pref_tgt = np.roll(prefs_2d, -1, axis=1)
    elig_pred = np.roll(elig_tgt_2d, -1, axis=1)
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (~elig_pred)
    boundary[:, -1] = True
    valid = ~boundary
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), pref_tgt.reshape(-1), valid.reshape(-1)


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
        offs: np.ndarray = None,
        spandedup_box=None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.offs = offs
        self.spandedup_box = spandedup_box
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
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
                "pref": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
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
        prefs_2d = np.empty((self.bl, T), dtype=np.uint8)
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
                sd_tup = self.spandedup_box[0] if (self.spandedup_box is not None and self.spandedup_box[0] is not None) else None
                sys_l = sd_tup[0] if sd_tup is not None else None
                inst_l = sd_tup[1] if sd_tup is not None else None
                prim_l = sd_tup[2] if sd_tup is not None else None
                base = pos * self.B + self.lo
                for j in range(self.bl):
                    b_idx = int(self._perm[base + j])
                    ids_1d, cats_1d, prefs_1d, elig_1d = assemble_and_tag_bin_fast(
                        self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                        orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                        offs=self.offs, sys_lcp=sys_l, inst_lcp=inst_l, is_lcp_prim=prim_l, ep=ep,
                    )
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    prefs_2d[j] = prefs_1d
                    elig_2d[j] = elig_1d
                tgt_flat, cat_tgt_flat, pref_tgt_flat, valid_flat = build_dense_targets(
                    ids_2d, cats_2d, prefs_2d, elig_2d, self.eos_id
                )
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
                sl["pref"].numpy()[:] = pref_tgt_flat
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
                sl["pref"].to(device, non_blocking=True),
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
            sl["pref"].clone(),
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
        {"name": "2ts_128_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.12, "dec_fast": 0.085, "dec_slow": 0.006, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_conserv_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.22, "eta_fast": 0.24, "eta_slow": 0.10, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.28, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_mid_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_mid_tilt", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 0.72, "r0_pow": 0.90},
        {"name": "3ts_128_mid_tilt_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.72, "r0_pow": 0.90},
    ]
    if smoke_mode:
        candidates = [candidates[0], candidates[4], candidates[5], candidates[7]]

    n_cand = len(candidates)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    Wh0 = (model.effective_head_weight() if hasattr(model, "effective_head_weight") else model.lm_head.weight).detach().float()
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
            if smoke_mode and len(text) > seq_len * 24:
                text = text[:seq_len * 24]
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
                    h_static = model.hidden(
                        ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                        log_pos=log_pos_r, sink_local=sink_r,
                    )
                    w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
                    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                    sel_mask = torch.from_numpy(win_mask_np[sf:len(win_ids_list)]).to(device=device, dtype=torch.bool)
                    cached_windows.append((d_idx, sf, ids_1d, sel_mask, h_static, w_tgt, w_np, reset_np))
                if hi == n_tok:
                    break
                prev = hi
                lo += S

        for c_idx, c_cfg in enumerate(candidates):
            for (d_idx, sf, ids_1d, sel_mask, h_static, w_tgt, w_np, reset_np) in cached_windows:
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
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head"):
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
    src_toks, src_offs, src_dec, ctok, tagger, doc_indices, tmp_dir, file_prefix = _FUSED_SETUP_CTX
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    tok_sh_path = os.path.join(tmp_dir, f"{file_prefix}tok_{w_id}.u16")
    cat_sh_path = os.path.join(tmp_dir, f"{file_prefix}cat_{w_id}.u8")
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
    w_id, tok_off_elems, tok_len_elems, tmp_dir, file_prefix = task
    tok_sh_path = os.path.join(tmp_dir, f"{file_prefix}tok_{w_id}.u16")
    cat_sh_path = os.path.join(tmp_dir, f"{file_prefix}cat_{w_id}.u8")
    merged_u16 = os.path.join(tmp_dir, f"{file_prefix}merged.u16")
    merged_u8 = os.path.join(tmp_dir, f"{file_prefix}merged_cats.u8")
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


def _retokenize_subset(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    ctok: M.CopyTikTok,
    tagger: ToolArgsTokenTagger,
    doc_indices: np.ndarray,
    tmp_dir: str,
    file_prefix: str = "",
    max_workers: int = 64,
):
    global _FUSED_SETUP_CTX
    doc_indices = np.asarray(doc_indices, dtype=np.int64)
    eff_workers = min(int(max_workers), max(1, len(doc_indices)))
    bounds = np.linspace(0, len(doc_indices), eff_workers + 1, dtype=np.int64)
    tasks_p1 = [(w_i, int(bounds[w_i]), int(bounds[w_i + 1])) for w_i in range(eff_workers)]
    merged_u16 = os.path.join(tmp_dir, f"{file_prefix}merged.u16")
    merged_u8 = os.path.join(tmp_dir, f"{file_prefix}merged_cats.u8")
    _FUSED_SETUP_CTX = (src_toks, src_offs, src_dec, ctok, tagger, doc_indices, tmp_dir, file_prefix)
    try:
        if len(doc_indices) == 0:
            res_p1 = []
            total_toks = 0
            with open(merged_u16, "wb") as f_m16:
                f_m16.truncate(0)
            with open(merged_u8, "wb") as f_m8:
                f_m8.truncate(0)
        elif eff_workers > 1:
            mp_ctx = multiprocessing.get_context("fork")
            pool = mp_ctx.Pool(processes=eff_workers)
            try:
                res_p1 = pool.map(_fused_worker_pass1, tasks_p1)
                res_p1.sort(key=lambda x: x[0])
                sh_lens = [int(r[1].sum()) for r in res_p1]
                total_toks = int(sum(sh_lens))
                with open(merged_u16, "wb") as f_m16:
                    f_m16.truncate(total_toks * 2)
                with open(merged_u8, "wb") as f_m8:
                    f_m8.truncate(total_toks)
                sh_offs = np.cumsum([0] + sh_lens[:-1])
                tasks_p2 = [(w_i, int(sh_offs[w_i]), sh_lens[w_i], tmp_dir, file_prefix) for w_i in range(eff_workers)]
                pool.map(_fused_worker_merge, tasks_p2)
            finally:
                pool.close()
                pool.join()
        else:
            res_p1 = [_fused_worker_pass1(tasks_p1[0])]
            total_toks = int(res_p1[0][1].sum())
            with open(merged_u16, "wb") as f_m16:
                f_m16.truncate(total_toks * 2)
            with open(merged_u8, "wb") as f_m8:
                f_m8.truncate(total_toks)
            _fused_worker_merge((0, 0, total_toks, tmp_dir, file_prefix))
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
    np.save(os.path.join(tmp_dir, f"{file_prefix}offs.npy"), offs)
    np.save(os.path.join(tmp_dir, f"{file_prefix}doc_indices.npy"), doc_indices)
    np.save(os.path.join(tmp_dir, f"{file_prefix}prompt_hashes.npy"), prompt_hashes)
    np.save(os.path.join(tmp_dir, f"{file_prefix}sess_hashes.npy"), sess_hashes)
    return offs, prompt_hashes, sess_hashes, repo_fb_list, int(total_toks), int(eff_workers)


def _iter_gz_stream_chunks(file_path: str, buf_size: int = 16777216):
    fast_gz = shutil.which("igzip") or shutil.which("pigz")
    if fast_gz:
        p = subprocess.Popen([fast_gz, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            while True:
                buf = p.stdout.read(buf_size)
                if not buf:
                    break
                yield buf
            if p.wait() == 0:
                return
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if p.stdout is not None:
                p.stdout.close()
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip", buffer_size=buf_size) as s:
            while True:
                buf = s.read(buf_size)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    gz_bin = shutil.which("gzip")
    if gz_bin:
        p = subprocess.Popen([gz_bin, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            while True:
                buf = p.stdout.read(4194304)
                if not buf:
                    break
                yield buf
            if p.wait() == 0:
                return
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if p.stdout is not None:
                p.stdout.close()
    import zlib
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


def _atomic_write_json(path: str, obj: dict):
    tmp_p = f"{path}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp_p, path)


def _sub10_worker_main(cfg_path: str):
    """Non-CUDA background `sub10` streamer (crediting @sr-22 #7e48d0d progressive streaming concept):
    emits Stage-1 `sub10` prefix at `prefix_docs` (~15s) so 8xH100 Stage 1 starts immediately, then finishes
    scanning 100% of `sessions.jsonl.gz` and retokenizes the full `sub10` corpus for Stage 1->2 hot-swap.
    """
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    gz_path = str(cfg["gz_path"])
    train_dir = str(cfg["train_dir"])
    tok_src_path = str(cfg["tok_src_path"])
    expected_n = int(cfg["expected_n"])
    prefix_docs = int(cfg["prefix_docs"])
    tmp_dir = str(cfg["tmp_dir"])
    s1_json_path = str(cfg["s1_json_path"])
    tok_ready_path = str(cfg["tok_ready_path"])
    full_json_path = str(cfg["full_json_path"])
    timeout_s = float(cfg["timeout_s"])
    max_steps = int(cfg.get("max_steps", 0))
    batch = int(cfg.get("batch", 8))
    seq_len = int(cfg.get("seq_len", 32768))

    t0 = time.perf_counter()
    re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
    re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
    re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
    re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')

    first_line = bytearray()
    for u in _iter_gz_stream_chunks(gz_path):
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

    res_list = []
    repos_list = []
    insts_list = []
    matched = []
    repo_sub10_cache = {}
    s1_emitted = False

    def _record_row(rv: int, rk: str, ik: str):
        nonlocal s1_emitted
        idx_cur = len(res_list)
        if idx_cur >= expected_n:
            return
        res_list.append(int(rv))
        repos_list.append(rk)
        insts_list.append(ik)
        if rk:
            is_s10 = repo_sub10_cache.get(rk)
            if is_s10 is None:
                is_s10 = hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
                repo_sub10_cache[rk] = is_s10
            if is_s10:
                matched.append(idx_cur)
        if (
            not s1_emitted
            and prefix_docs < expected_n
            and len(res_list) >= prefix_docs
            and len(matched) >= 32
        ):
            _atomic_write_json(s1_json_path, {
                "is_complete": False,
                "n_scanned": int(len(res_list)),
                "scan_s": round(time.perf_counter() - t0, 2),
                "doc_indices": [int(x) for x in matched],
                "res": [int(res_list[x]) for x in matched],
                "repos": [repos_list[x] for x in matched],
                "insts": [insts_list[x] for x in matched],
            })
            s1_emitted = True

    def _emit_hdr_bytes(hdr: bytes):
        idx_t = hdr.find(b'"text":')
        if idx_t > 0:
            hdr = hdr[:idx_t]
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
        _record_row(rv, rk, ik)

    if fast_ok:
        need_hdr = True
        hdr_buf = bytearray()
        for chunk in _iter_gz_stream_chunks(gz_path):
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
                            _emit_hdr_bytes(bytes(hdr_buf))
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
                            _emit_hdr_bytes(bytes(hdr_buf))
                        hdr_buf.clear()
                        pos = nl + 1
                        need_hdr = True
                    else:
                        break
        if hdr_buf:
            _emit_hdr_bytes(bytes(hdr_buf))
    else:
        line_buf = bytearray()
        for chunk in _iter_gz_stream_chunks(gz_path):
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
                    _record_row(rvi, rk, ik)
                    line_buf.clear()
                pos = nl + 1
        if line_buf:
            d = json.loads(line_buf)
            rv = d.get("resolved")
            rvi = -1 if rv is None else int(bool(rv))
            rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
            ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
            _record_row(rvi, rk, ik)

    t_scan = time.perf_counter() - t0
    if len(matched) < 8 and expected_n > 0:
        matched = list(range(0, expected_n, max(1, min(10, expected_n // max(1, min(8, expected_n))))))
    while len(res_list) < expected_n:
        res_list.append(-1)
        repos_list.append("")
        insts_list.append("")

    if not s1_emitted:
        _atomic_write_json(s1_json_path, {
            "is_complete": True,
            "n_scanned": int(len(res_list)),
            "scan_s": round(t_scan, 2),
            "doc_indices": [int(x) for x in matched],
            "res": [int(res_list[x]) for x in matched],
            "repos": [repos_list[x] for x in matched],
            "insts": [insts_list[x] for x in matched],
        })
        return

    full_pool = np.asarray(matched, dtype=np.int64)
    if 0 < max_steps <= 16 and seq_len < 8192 and len(full_pool) > 96:
        sel_pos = np.linspace(0, len(full_pool) - 1, min(len(full_pool), max(96, max_steps * batch * 10)), dtype=np.int64)
        full_doc_indices = full_pool[sel_pos]
    else:
        full_doc_indices = full_pool

    t_wait_tok = time.perf_counter()
    tok_info = None
    while time.perf_counter() - t_wait_tok < max(60.0, timeout_s - (time.perf_counter() - t0)):
        if os.path.isfile(tok_ready_path):
            try:
                with open(tok_ready_path, "r", encoding="utf-8") as f_tr:
                    tok_info = json.load(f_tr)
                break
            except Exception:
                pass
        time.sleep(0.05)
    if tok_info is None:
        sys.exit(4)

    t_ret0 = time.perf_counter()
    ctok = M.CopyTikTok.load(str(tok_info["custom_tok_path"]))
    tagger = ToolArgsTokenTagger(ctok)
    src_toks, src_offs = load_source_tokens(train_dir)
    src_dec = SourceDecoder(tok_src_path)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    bg_workers = min(32, max(2, n_cpu // 2))
    _, _, _, _, total_toks, eff_w = _retokenize_subset(
        src_toks, src_offs, src_dec, ctok, tagger, full_doc_indices,
        tmp_dir=tmp_dir, file_prefix="full_", max_workers=bg_workers,
    )
    t_ret = time.perf_counter() - t_ret0
    _atomic_write_json(full_json_path, {
        "n_scanned": int(len(res_list)),
        "n_docs": int(len(full_doc_indices)),
        "total_toks": int(total_toks),
        "scan_s": round(t_scan, 2),
        "retok_s": round(t_ret, 2),
        "workers": int(eff_w),
        "res": [int(res_list[int(x)]) for x in full_doc_indices],
        "repos": [repos_list[int(x)] for x in full_doc_indices],
        "insts": [insts_list[int(x)] for x in full_doc_indices],
    })


class Sub10Streamer:
    """Rank-0 non-CUDA background controller for progressive `--sub10 1` setup & Stage 1->2 hot-swap."""

    def __init__(self, args, train_dir: str, tok_src_path: str, expected_n: int, prefix_docs: int, tmp_dir: str):
        self.tmp_dir = tmp_dir
        self.timeout_s = float(args.meta_timeout_s)
        self._t0 = time.perf_counter()
        self.s1_json_path = os.path.join(tmp_dir, "_sub10_s1.json")
        self.tok_ready_path = os.path.join(tmp_dir, "_sub10_tok_ready.json")
        self.full_json_path = os.path.join(tmp_dir, "_sub10_full.json")
        self.cfg_path = os.path.join(tmp_dir, "_sub10_worker_cfg.json")
        self._proc = None
        self.gz_path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz", "raw.jsonl.gz"):
            cand = os.path.join(train_dir, fn)
            if os.path.isfile(cand):
                self.gz_path = cand
                break
        if self.gz_path is not None and expected_n > 0:
            _atomic_write_json(self.cfg_path, {
                "gz_path": self.gz_path,
                "train_dir": train_dir,
                "tok_src_path": tok_src_path,
                "expected_n": int(expected_n),
                "prefix_docs": int(prefix_docs),
                "tmp_dir": tmp_dir,
                "s1_json_path": self.s1_json_path,
                "tok_ready_path": self.tok_ready_path,
                "full_json_path": self.full_json_path,
                "timeout_s": self.timeout_s,
                "max_steps": int(args.max_steps),
                "batch": int(args.batch),
                "seq_len": int(args.seq_len),
            })
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            for k_ddp in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "GROUP_RANK", "ROLE_RANK"):
                env.pop(k_ddp, None)
            self._proc = subprocess.Popen(
                [
                    sys.executable, os.path.abspath(__file__),
                    "--data", str(args.data), "--out", str(args.out),
                    "--_sub10_worker", self.cfg_path,
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    @property
    def has_source(self) -> bool:
        return self._proc is not None

    def wait_s1(self, max_wait_s: float = 240.0):
        if self._proc is None:
            return None, "no_source"
        t_w0 = time.perf_counter()
        while time.perf_counter() - t_w0 < max_wait_s:
            if os.path.isfile(self.s1_json_path):
                try:
                    with open(self.s1_json_path, "r", encoding="utf-8") as f:
                        return json.load(f), None
                except Exception:
                    pass
            rc = self._proc.poll()
            if rc is not None:
                if os.path.isfile(self.s1_json_path):
                    try:
                        with open(self.s1_json_path, "r", encoding="utf-8") as f:
                            return json.load(f), None
                    except Exception:
                        pass
                err_b = self._proc.stderr.read() if self._proc.stderr is not None else b""
                self._proc = None
                return None, f"rc={rc}:{(err_b or b'').decode('utf-8', 'ignore').strip()[:160]}"
            time.sleep(0.04)
        return None, "s1_timeout"

    def notify_tok_ready(self, custom_tok_path: str):
        _atomic_write_json(self.tok_ready_path, {"custom_tok_path": str(custom_tok_path), "ts": time.time()})

    def try_join_full(self, max_wait_s: float = 0.0):
        t_w0 = time.perf_counter()
        while True:
            if os.path.isfile(self.full_json_path):
                try:
                    with open(self.full_json_path, "r", encoding="utf-8") as f:
                        info = json.load(f)
                    if self._proc is not None:
                        try:
                            self._proc.wait(timeout=1.0)
                        except Exception:
                            pass
                        self._proc = None
                    return info, None
                except Exception:
                    pass
            if self._proc is None:
                return None, "closed"
            rc = self._proc.poll()
            if rc is not None:
                if os.path.isfile(self.full_json_path):
                    try:
                        with open(self.full_json_path, "r", encoding="utf-8") as f:
                            info = json.load(f)
                        self._proc = None
                        return info, None
                    except Exception:
                        pass
                err_b = self._proc.stderr.read() if self._proc.stderr is not None else b""
                self._proc = None
                return None, f"rc={rc}:{(err_b or b'').decode('utf-8', 'ignore').strip()[:160]}"
            if time.perf_counter() - t_w0 >= max_wait_s:
                return None, "running"
            time.sleep(0.05)

    def close(self):
        if self._proc is not None:
            if self._proc.poll() is None:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
                except Exception:
                    pass
            if self._proc.stderr is not None:
                try:
                    self._proc.stderr.close()
                except Exception:
                    pass
            self._proc = None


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
    forbidden_repos=None,
    forbidden_phs=None,
):
    """Selects (or refines on metadata hot-swap) strictly repo-disjoint `ptr_fit_docs`, `val_eval_docs`, and `train_excl`."""
    n = len(offs)
    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)

    if prev_fit is None and prev_val is None:
        k_tot = max(0, int(k_ptr_fit) + int(k_val))
        raw_hold = pick_unseen_holdout_docs(
            offs, meta, prompt_hashes, k_tot, seed, seq_len,
            forbidden_repos=forbidden_repos, forbidden_phs=forbidden_phs,
        )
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
        meta_scanner = None
        sub10_streamer = None
        sub10_s1_meta = None
        sub10_pending = False
        sub10_s1_scan_s = 0.0
        sub10_pool = None

        if args.sub10:
            # Optional [B][15m-sub10] strict zero-leakage subset: sessions where sha1(repo_key).hexdigest().endswith("0").
            # Uses progressive non-CUDA Sub10Streamer so Stage 1 launches in ~22s instead of stalling 8xH100 for ~115s.
            est_sub10_bytes = int(int(src_offs[-1, 1]) * 0.25 * 2.3) if n_total else (1 << 20)
            tmp_dir = _pick_retok_dir(est_sub10_bytes, args.out)
            has_stage_transition = (
                bool(args.prog_3stage)
                and int(args.seq_len) >= 512
                and (int(args.max_steps) == 0 or int(args.max_steps) >= 6)
            )
            eff_prefix = max(256, int(args.sub10_prefix_docs)) if has_stage_transition else n_total
            sub10_streamer = Sub10Streamer(args, train_dir, tok_src_path, n_total, eff_prefix, tmp_dir)
            s1_info = None
            if sub10_streamer.has_source:
                s1_info, _ = sub10_streamer.wait_s1(max_wait_s=float(args.meta_timeout_s))
            if s1_info is not None and len(s1_info.get("doc_indices", ())) > 0:
                sub10_pool = np.asarray(s1_info["doc_indices"], dtype=np.int64)
                sub10_s1_meta = (
                    np.asarray(s1_info["res"], dtype=np.int8),
                    list(s1_info["repos"]),
                    list(s1_info["insts"]),
                )
                sub10_pending = not bool(s1_info.get("is_complete", True))
                sub10_s1_scan_s = float(s1_info.get("scan_s", 0.0))
                if not sub10_pending:
                    sub10_streamer.close()
                    sub10_streamer = None
            else:
                if sub10_streamer is not None:
                    sub10_streamer.close()
                    sub10_streamer = None
                repos_sub = []
                for d_i in range(n_total):
                    s0, s1 = int(src_offs[d_i, 0]), int(src_offs[d_i, 1])
                    txt_h, _, _ = src_dec.decode_body(src_toks, s0, min(s1, s0 + 768))
                    m_r = REPO_RE.search(txt_h)
                    repos_sub.append(m_r.group(1) if m_r else "")
                matched = [
                    d_i for d_i, rk in enumerate(repos_sub)
                    if rk and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
                ]
                if len(matched) < 8 and n_total > 0:
                    matched = list(range(0, n_total, max(1, min(10, n_total // max(1, min(8, n_total))))))
                sub10_pool = np.asarray(matched, dtype=np.int64)
                sub10_s1_meta = (
                    np.full(len(sub10_pool), -1, dtype=np.int8),
                    [repos_sub[int(x)] for x in sub10_pool],
                    [""] * len(sub10_pool),
                )
                sub10_pending = False
        else:
            # 1. Launch PyArrow SIMD streaming metadata scanner IMMEDIATELY in background
            meta_scanner = AsyncMetadataScanner(train_dir, n_total, timeout_s=args.meta_timeout_s)
            tmp_dir = None

        # 2. Fit IsoHomoCopyTikTok BPE across all 96 CPU cores (strictly inside sub10_pool when --sub10 1)
        t_tok0 = time.perf_counter()
        need_hold = bool(args.dyn_eval or args.ptr_enable or args.ema_enable or args.swa_enable or args.calib_tau)
        if sub10_pool is not None:
            pre_hold_src = set()
            if need_hold and len(sub10_pool) >= 32:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(sub10_pool, size=min(32, max(2, len(sub10_pool) // 16)), replace=False)
                pre_hold_src.update(int(x) for x in cand_pool)
        else:
            pre_hold_src = set()
            if need_hold and n_total >= 128:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(n_total, size=min(128, n_total // 8), replace=False)
                pre_hold_src = set(int(x) for x in cand_pool)
        ctok = fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            exclude_src_set=pre_hold_src,
            allowed_src_indices=sub10_pool,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
        )
        custom_tok_path = os.path.join(args.out, "custom_tok.json")
        ctok.save(custom_tok_path)
        if sub10_streamer is not None and sub10_pending:
            sub10_streamer.notify_tok_ready(custom_tok_path)
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 9-cat pretag + hashes`
        t_retok0 = time.perf_counter()
        tagger = ToolArgsTokenTagger(ctok)
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers = min(64, max(1, n_cpu - 2))

        if sub10_pool is not None:
            cal_mb_s = 0.0
            if 0 < args.max_steps <= 16 and args.seq_len < 8192 and len(sub10_pool) > 96:
                sel_pos = np.linspace(0, len(sub10_pool) - 1, min(len(sub10_pool), max(96, args.max_steps * args.batch * 10)), dtype=np.int64)
                doc_indices = sub10_pool[sel_pos]
                if sub10_s1_meta is not None:
                    r_a, rp_l, in_l = sub10_s1_meta
                    sub10_s1_meta = (r_a[sel_pos], [rp_l[int(p)] for p in sel_pos], [in_l[int(p)] for p in sel_pos])
            else:
                doc_indices = sub10_pool
            n_use = len(doc_indices)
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
                eff_retok_max_s = max(float(args.retok_max_s), min(360.0, 0.12 * float(args.target_train_wall)))
                if est_wall_s <= eff_retok_max_s:
                    n_use = n_total
                else:
                    frac = max(0.55, min(1.0, eff_retok_max_s / est_wall_s))
                    n_use = min(n_total, max(1, int(round(n_total * frac))))

            doc_indices = (
                np.linspace(0, n_total - 1, n_use, dtype=np.int64)
                if n_use < n_total
                else np.arange(n_total, dtype=np.int64)
            )
            est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
            tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)

        offs, prompt_hashes, sess_hashes, repo_fb_list, total_toks, eff_workers = _retokenize_subset(
            src_toks, src_offs, src_dec, ctok, tagger, doc_indices,
            tmp_dir=tmp_dir, file_prefix="", max_workers=n_workers,
        )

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
            "sub10_pending": bool(sub10_pending),
            "sub10_s1_scan_s": round(sub10_s1_scan_s, 2),
        }
        _atomic_write_json(ready_flag, ready_info)
    else:
        meta_scanner = None
        sub10_streamer = None
        sub10_s1_meta = None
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
        repo_fb_list, meta_scanner, sub10_streamer, sub10_s1_meta, tmp_dir, ready_info,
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
    if args._sub10_worker:
        _sub10_worker_main(args._sub10_worker)
        return
    use_ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    meta_scanner = None
    sub10_streamer = None
    loader = None
    _run_ok = False
    try:
        # 1-3. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL!
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, sub10_streamer, sub10_s1_meta, retok_tmp_dir, retok_stats,
        ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        t_tok_fit = float(retok_stats["tok_fit_s"])
        sub10_pending = bool(retok_stats.get("sub10_pending", False))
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

        # 4. Zero-wait metadata poll + Unseen-Repo Holdout Split (`ptr_fit_docs` + `val_eval_docs`) + Selection Plan
        need_val_hold = bool(args.ptr_enable or args.ema_enable or args.swa_enable or args.calib_tau or args.dyn_eval)

        def _compute_holdout_counts(n_docs_cur: int):
            is_small = (0 < args.max_steps <= 16) or (n_docs_cur < 1024)
            if is_small:
                kp = min(8, max(2, n_docs_cur // 16)) if args.ptr_enable else 0
                kv = min(4, max(2, n_docs_cur // 32)) if need_val_hold else 0
            else:
                kp = int(args.ptr_fit_docs) if args.ptr_enable else 0
                kv = max(
                    int(args.ptr_val_docs) if (args.ptr_enable or args.ema_enable or args.swa_enable or args.calib_tau) else 0,
                    int(args.dyn_holdout_docs) if args.dyn_eval else 0,
                )
            return kp, kv

        k_ptr_fit, k_val_eval = _compute_holdout_counts(len(offs))

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        s1_all_repos = set()
        s1_train_repos = set()
        s1_train_phs = set()
        if rank == 0:
            try:
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                if sub10_s1_meta is not None:
                    active_meta = sub10_s1_meta
                    meta_pending = False
                    meta_s = float(retok_stats.get("sub10_s1_scan_s", 0.0))
                    meta_err = None
                elif meta_scanner is not None:
                    raw_meta, meta_s, meta_err = meta_scanner.try_join(max_wait_s=0.05, force_kill=False)
                    meta_pending = (meta_err == "running")
                    if raw_meta is not None:
                        active_meta = _slice_raw_meta(raw_meta)
                    else:
                        active_meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))
                else:
                    active_meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))
                    meta_pending = False
                    meta_s = 0.0
                    meta_err = None

                ptr_fit_docs, val_eval_docs, train_excl_set = split_and_guard_holdout_docs(
                    offs, active_meta, prompt_hashes, k_ptr_fit, k_val_eval, args.seed, args.seq_len
                )
                if sub10_pending:
                    s1_all_repos = {r for r in active_meta[1] if r}
                    s1_train_repos = {
                        active_meta[1][i] for i in range(len(offs))
                        if i not in train_excl_set and active_meta[1][i]
                    }
                    s1_train_phs = {
                        int(prompt_hashes[i]) for i in range(len(offs))
                        if i not in train_excl_set
                    }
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
                sel_stats["meta_pending_s1"] = bool(meta_pending)
                sel_stats["sub10_pending_s1"] = bool(sub10_pending)
                sel_stats["n_ptr_fit"] = len(ptr_fit_docs)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                seen_probe_docs, val_res1_list = select_seen_probe_docs(
                    offs, active_meta, p_inc, val_eval_docs, train_excl_set, args.seed
                )
                if args.spandedup:
                    sys_lcp, inst_lcp, is_lcp_prim, is_rare_tok, spandedup_stats = compute_spandedup_tables(
                        toks, cats_mmap, offs, ctok, active_meta, train_excl_set
                    )
                else:
                    sys_lcp = inst_lcp = is_lcp_prim = None
                    is_rare_tok = np.zeros(ctok.vocab_size, dtype=bool)
                    spandedup_stats = {"enabled": False}
                sel_stats["spandedup"] = spandedup_stats
                plan_pkg = (
                    "ok", shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, sorted(train_excl_set),
                    p_inc, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending),
                    seen_probe_docs, val_res1_list, sys_lcp, inst_lcp, is_lcp_prim, is_rare_tok,
                )
            except Exception as _pl_exc:
                traceback.print_exc()
                plan_pkg = ("failed", repr(_pl_exc))
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if plan_pkg[0] == "failed":
            raise RuntimeError(f"Rank-0 selection plan failed: {plan_pkg[1]}")
        (
            _, shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, train_excl_list,
            p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending,
            seen_probe_docs, val_res1_list, sys_lcp, inst_lcp, is_lcp_prim, is_rare_tok,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)
        holdout_docs = val_eval_docs
        spandedup_box = [(sys_lcp, inst_lcp, is_lcp_prim) if args.spandedup else None]
        gap_windows_box = [
            FP.build_gap_probe_windows(
                toks, cats_mmap, offs, val_eval_docs, set(val_res1_list), seen_probe_docs,
                int(ctok.eos_id), int(args.seq_len),
            )
        ]

        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)]

        holdout_texts = []
        if args.dyn_eval:
            for d_i in holdout_docs:
                src_i = int(doc_indices[d_i])
                slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                holdout_texts.append(s_txt)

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
            use_recency=bool(args.use_recency),
            use_lexsym_init=bool(args.use_lexsym_init),
            s_iso_init=float(args.s_iso_init),
            ctw0_diag_init=float(args.ctw0_diag_init),
            ctw0_bias_init=float(args.ctw0_bias_init),
            holo_gammas=holo_gammas,
            atom_init=float(args.atom_init),
            chunk_emo=bool(args.chunk_emo),
            moe_first_k_dense=int(args.moe_first_k_dense),
            moe_num_experts=int(args.moe_num_experts),
            moe_top_k=int(args.moe_top_k),
            moe_shared_dim=int(args.moe_shared_dim),
            moe_exp_dim=int(args.moe_exp_dim),
            moe_chunk_size=int(args.moe_chunk_size),
            moe_router_tau=float(args.moe_router_tau),
            moe_drop_max=float(args.moe_drop_max),
            completep_alpha=float(args.completep_alpha),
            completep_ref_layers=float(args.completep_ref_layers),
            logit_scale=1.0,
        )
        model = M.MHGAU(mcfg).to(device)
        model.reset_parameters(args.seed)
        moe_stats = model.moe_param_summary() if hasattr(model, "moe_param_summary") else {"enabled": False}
        t_ds0 = time.perf_counter()
        if args.dualsurf:
            dualsurf_stats = model.init_dual_surface_embeddings(
                ctok,
                gamma_in=float(args.dualsurf_in_scale),
                gamma_out=float(args.dualsurf_out_scale),
            )
            dualsurf_stats["wd"] = float(args.dualsurf_wd)
            dualsurf_stats["build_s"] = round(time.perf_counter() - t_ds0, 3)
        else:
            dualsurf_stats = {"enabled": False}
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
            surf_wd=float(args.dualsurf_wd),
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
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, True, True, True, True],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)

        # Group B SpanDedup GPU state: 2^21-slot cross-trajectory/cross-pass count sketch + rare-identifier LUT
        use_spandedup = bool(args.spandedup)
        sub10_swap_toks = 0
        if use_spandedup:
            spandedup_sketch = torch.zeros(1 << 21, dtype=torch.int32, device=device)
            spandedup_delta = torch.zeros(1 << 21, dtype=torch.int32, device=device)
            is_rare_gpu = torch.from_numpy(np.asarray(is_rare_tok, dtype=bool)).to(device=device, dtype=torch.bool)
            # Never damp `cat == 8` (`w_copy_src` hindsight copy sources) or `cat == 7` (`copy` tool_args)
            ctx_rep_cat_lut = torch.tensor(
                [True, True, True, True, False, False, False, False, False, False],
                dtype=torch.bool, device=device,
            )
            inbin_cat_lut = torch.tensor(
                [True, True, False, False, False, False, False, False, False, False],
                dtype=torch.bool, device=device,
            )
            sketch_cat_lut = torch.tensor(
                [True, True, True, True, False, False, True, False, False, False],
                dtype=torch.bool, device=device,
            )
            rare_floor_cat_lut = torch.tensor(
                [True, False, True, False, False, False, False, False, False, False],
                dtype=torch.bool, device=device,
            )
            _sd_c1 = -7046029254386353131   # 0x9E3779B185EBCA87 signed int64
            _sd_c2 = -4417276706812531889   # 0xC2B2AE3D27D4EB4F signed int64
            _sd_c4 = 1609587929392839161    # 0x165667B19E3779F9 signed int64
            _sd_c8 = -8796714831421723037   # 0x85EBCA77C2B2AE63 signed int64
            _sd_cm = 2870177450012600261    # 0x27D4EB2F165667C5 signed int64
        else:
            spandedup_sketch = spandedup_delta = is_rare_gpu = ctx_rep_cat_lut = inbin_cat_lut = sketch_cat_lut = rare_floor_cat_lut = None

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=world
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
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

        def run_step(
            batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, T_cur: int = 32768, toks_so_far: int = 0, prof_tag=None,
        ):
            ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, pref_tgt, valid = batch_tuple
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
            if use_spandedup and T_cur >= 16 and ids.numel() >= T_cur:
                w_base_sum = w_tot.sum()
                bl_cur = max(1, ids.numel() // T_cur)
                ids_2d = ids.view(bl_cur, T_cur)
                pos_2d = pos_ids.view(bl_cur, T_cur)
                dk_2d = doc_keep.view(bl_cur, T_cur)
                h2 = (ids_2d[:, :-1] * _sd_c1) ^ ids_2d[:, 1:]
                h4 = (h2[:, :-2] * _sd_c2) ^ h2[:, 2:]
                h8 = (h4[:, :-4] * _sd_c4) ^ h4[:, 4:]
                h16 = ((h8[:, :-8] * _sd_c8) ^ h8[:, 8:]) * _sd_cm
                ord_16 = torch.argsort(h16, dim=1, stable=True)
                hs_16 = h16.gather(1, ord_16)
                dup_s = torch.zeros_like(hs_16, dtype=torch.bool)
                dup_s[:, 1:] = (hs_16[:, 1:] == hs_16[:, :-1])
                in_bin_dup = torch.zeros((bl_cur, T_cur), dtype=torch.bool, device=device)
                in_bin_dup[:, 15:].scatter_(1, ord_16, dup_s)
                same_doc_16 = torch.zeros((bl_cur, T_cur), dtype=torch.bool, device=device)
                same_doc_16[:, 15:] = ((pos_2d[:, 15:] - pos_2d[:, :-15]) == 15) & dk_2d[:, 15:]

                same_flat = same_doc_16.reshape(-1)
                in_bin_flat = in_bin_dup.reshape(-1) & same_flat
                ctx_rep = ctx_rep_cat_lut.index_select(0, cat_idx) & valid
                inbin_rep = inbin_cat_lut.index_select(0, cat_idx) & valid
                synth_rep = (cat_tgt == 6) & valid

                slots_16 = ((h16 >> 43) & 0x1FFFFF).reshape(-1)
                # Gate cross-pass damping on global 8-GPU `k_prev >= 2` (3rd+ exposure) so Pass 0-1 stay 1.0x while
                # multi-epoch replays damp repeated context (`cat 0..3`) and memorized synthetic spans (`cat == 6`).
                k_tot_16 = (
                    spandedup_sketch.index_select(0, slots_16)
                    + spandedup_delta.index_select(0, slots_16)
                ).view(bl_cur, T_cur - 15)
                excess_k = (k_tot_16 - 1).clamp(min=0, max=64).to(torch.float32)
                c_alpha = float(args.spandedup_cross_alpha)
                cross_ctx_2d = torch.ones((bl_cur, T_cur), dtype=torch.float32, device=device)
                cross_ctx_2d[:, 15:] = torch.rsqrt(1.0 + c_alpha * excess_k)
                cross_syn_2d = torch.ones((bl_cur, T_cur), dtype=torch.float32, device=device)
                cross_syn_2d[:, 15:] = torch.rsqrt(1.0 + (0.85 * c_alpha) * excess_k)

                cross_mul = torch.where(
                    ctx_rep & same_flat,
                    cross_ctx_2d.reshape(-1),
                    torch.where(synth_rep & same_flat, cross_syn_2d.reshape(-1), 1.0),
                )
                inbin_mul = torch.where(inbin_rep & in_bin_flat, float(args.spandedup_inbin_scale), 1.0)
                multi_pass_now = (not sub10_pending) and ((toks_so_far - sub10_swap_toks) >= int(len(toks)))
                sys_sc = float(args.spandedup_sys_scale) if multi_pass_now else 1.0
                sys_mul = torch.where((pref_tgt == 1) & (cat_tgt == 1), sys_sc, 1.0)
                lcp_mul = torch.where((pref_tgt == 2) & ((cat_tgt == 1) | (cat_tgt == 2)), float(args.spandedup_lcp_scale), 1.0)
                w_tot = w_tot * (cross_mul * inbin_mul * sys_mul * lcp_mul)

                if t_frac_cur > args.anneal_start and float(args.spandedup_rare_floor) > 0.0:
                    first_uniq = (~in_bin_flat) & (pref_tgt == 0) & (cross_mul > 0.85)
                    rare_m = (
                        first_uniq
                        & rare_floor_cat_lut.index_select(0, cat_idx)
                        & is_rare_gpu.index_select(0, tgt)
                        & valid
                    )
                    w_tot = torch.where(rare_m, torch.clamp(w_tot, min=float(args.spandedup_rare_floor)), w_tot)

                # Conserve exact weighted token mass per rank so trunk/head effective LR and MTP balance stay invariant
                w_tot = w_tot * (w_base_sum / w_tot.sum().clamp(min=1e-6))

                if lr_cur > 0.0:
                    sk_rep = sketch_cat_lut.index_select(0, cat_idx) & valid
                    first_16 = (sk_rep.view(bl_cur, T_cur)[:, 15:] & same_doc_16[:, 15:] & (~in_bin_dup[:, 15:])).reshape(-1)
                    upd_sl = slots_16[first_16]
                    if upd_sl.numel() > 0:
                        spandedup_delta.scatter_add_(0, upd_sl, torch.ones_like(upd_sl, dtype=torch.int32))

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

            if getattr(model, "_any_moe", False):
                if lr_cur > 0.0:
                    avg_st = min(
                        float(args.ema_start) if args.ema_enable else 1.0,
                        float(args.swa_start) if args.swa_enable else 1.0,
                    )
                    if t_frac_cur >= avg_st:
                        moe_bias_lr_cur = 0.0
                    else:
                        moe_bias_lr_cur = float(args.moe_bias_lr) * max(0.2, 1.0 - 0.8 * (t_frac_cur / max(1e-6, avg_st)))
                    eff_corp_toks = max(1e6, float(sel_stats.get("exp_kept_B", 1.0)) * 1e9)
                    eff_passes = float(toks_so_far) / eff_corp_toks
                    if eff_passes <= 1.0 or float(args.moe_drop_max) <= 0.0:
                        p_drop_cur = 0.0
                    else:
                        p_pass = float(args.moe_drop_max) * min(1.0, (eff_passes - 1.0) / 1.5)
                        if t_frac_cur >= avg_st:
                            cd_rem = max(0.0, 1.0 - (t_frac_cur - avg_st) / max(1e-6, 1.0 - avg_st))
                            p_drop_cur = p_pass * cd_rem
                        else:
                            p_drop_cur = p_pass
                else:
                    moe_bias_lr_cur = 0.0
                    p_drop_cur = 0.0
                model.set_moe_drop_prob(p_drop_cur)
            else:
                moe_bias_lr_cur = 0.0
                p_drop_cur = 0.0

            if use_direct_leaf:
                h = model.hidden(
                    ids, cos, sin, doc_keep, cu, mx,
                    log_pos=log_pos, sink_local=sink_local,
                    bf16_layer_views=opt.bf16_layer_views,
                    w_ve_all_leaf=opt.w_ve_all_leaf,
                )
            else:
                h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)
            if getattr(model, "_any_moe", False):
                model.set_moe_drop_prob(0.0)
            if do_prof:
                ev1.record()

            loss_main = CK.FusedDenseBF16CE.apply(
                h, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True,
            )

            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                emb_det = (
                    model.effective_embed_weight(h.dtype).detach()
                    if getattr(model, "_surf_enabled", False)
                    else model.embed.weight.detach()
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
                moe_bias_lr=moe_bias_lr_cur,
            )
            if args.ema_enable and lr_cur > 0.0 and t_frac_cur >= float(args.ema_start):
                opt.update_ema(float(args.ema_decay))
            if args.swa_enable and lr_cur > 0.0 and t_frac_cur >= float(args.swa_start):
                opt.update_swa()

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
            return loss_main, st

        # 7. Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes
        init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        for s_i, (T_s, B_s, _) in enumerate(stages):
            if device.type != "cuda" and s_i > 0:
                break
            n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
            warm_tf = 0.05 if s_i < 2 else 0.80
            warm_loader = StageLoader(
                toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                offs=offs, spandedup_box=spandedup_box,
            )
            for _ in range(n_warm):
                b_warm = warm_loader.next(device)
                run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf, T_cur=T_s)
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
            offs=offs, spandedup_box=spandedup_box,
        )
        first_batch = loader.next(device)

        if rank == 0:
            n_surf_p = sum(p.numel() for p in list(model.surf_in_parameters()) + list(model.surf_out_parameters()))
            n_params = sum(p.numel() for p in model.parameters()) - n_surf_p
            n_mtp_p = sum(p.numel() for p in mtp_params)
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={conj_stats} "
                f"params={n_params/1e6:.2f}M(+surf={n_surf_p/1e6:.2f}M,+mtp={n_mtp_p/1e6:.2f}M) "
                f"moe={moe_stats} dualsurf={dualsurf_stats} "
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
        post_cal_reserve_s = (
            6.5 if (args.ptr_enable or args.ema_enable or args.swa_enable or args.calib_tau or args.gap_probe_every > 0) else 0.0
        ) + (18.0 if args.dyn_eval else 0.0)
        step_budget_s = max(10.0, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"train_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s sub10={int(bool(args.sub10))}",
                flush=True,
            )

        # 8. Clocked Speedrun Training Loop + Strictly In-Clock Multi-Geometry Cooldown Selection + Static Tau Calibration
        step = 0
        stage_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        stage_log = []
        gap_curve = []
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
        elapsed_s = 0.0
        avg_dt = 0.08
        last_sync_step = 0
        last_sync_tot = 0.0
        finalized_in_clock = False
        folded_in_clock = False
        dyn_cfg = {"enabled": False, "lr_head": 0.0}
        dyn_info = {"status": "disabled" if not args.dyn_eval else "pending"}
        ema_info = {"enabled": bool(args.ema_enable or args.swa_enable), "chosen_mode": "raw", "used_ema": False, "used_swa": False}
        tau_info = {"enabled": bool(args.calib_tau), "applied": False, "logit_scale": 1.0}
        ptr_info = {"enabled": bool(args.ptr_enable), "saved": False}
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
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, T_cur=cur_T, toks_so_far=total_tokens, prof_tag=prof_tag,
            )
            if use_spandedup and (step % 25 == 0):
                if use_ddp:
                    dist.all_reduce(spandedup_delta, op=dist.ReduceOp.SUM)
                spandedup_sketch.add_(spandedup_delta)
                spandedup_delta.zero_()

            should_finalize_now = (not finalized_in_clock) and (
                (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )
            if (
                not should_finalize_now
                and args.gap_probe_every > 0
                and (step % int(args.gap_probe_every) == 0)
                and len(gap_windows_box[0]) > 0
            ):
                gp_rec = FP.eval_gap_probe(
                    model, ctok, toks, cats_mmap, gap_windows_box[0], rank, world,
                    opt=opt, use_direct_leaf=use_direct_leaf,
                )
                gp_rec["tag"] = f"step_{step}"
                gp_rec["step"] = int(step)
                gp_rec["tokens"] = int(total_tokens)
                gp_rec["t_s"] = round(float(clock.total()) if rank == 0 else elapsed_s, 2)
                gap_curve.append(gp_rec)
                if rank == 0:
                    print(f"[gap_probe] {gp_rec}", flush=True)

            if should_finalize_now:
                model.eval()
                row_nu_raw = opt.sync_fp32_to_model(use_ema=False)
                if len(gap_windows_box[0]) > 0:
                    gp_raw = FP.eval_gap_probe(
                        model, ctok, toks, cats_mmap, gap_windows_box[0], rank, world,
                        opt=None, use_direct_leaf=False,
                    )
                    gp_raw["tag"] = "final_raw"
                    gp_raw["step"] = int(step)
                    gp_raw["tokens"] = int(total_tokens)
                    gp_raw["t_s"] = round(float(clock.total()) if rank == 0 else elapsed_s, 2)
                    gap_curve.append(gp_raw)
                    if rank == 0:
                        print(f"[gap_probe] {gp_raw}", flush=True)
                else:
                    gp_raw = None

                has_ema_cand = bool(args.ema_enable and getattr(opt, "_ema_steps", 0) > 0)
                has_swa_cand = bool(args.swa_enable and getattr(opt, "_swa_steps", 0) > 0)
                if (has_ema_cand or has_swa_cand) and len(val_eval_docs) > 0:
                    t_ema0 = time.perf_counter()

                    def _pick_probe_metric(gp_d):
                        if gp_d is not None and int(gp_d.get("val_res1_bytes", 0)) >= 2048:
                            return float(gp_d["val_res1_bpb"]), int(gp_d["val_res1_bytes"]), "val_res1_bpb"
                        if gp_d is not None and int(gp_d.get("val_bytes", 0)) > 0:
                            return float(gp_d["val_all_bpb"]), int(gp_d["val_bytes"]), "val_all_bpb"
                        return None, 0, "trunk_bpb"

                    bpb_raw, val_b, metric_name = _pick_probe_metric(gp_raw)
                    if bpb_raw is None:
                        bpb_raw, val_b = FP.eval_trunk_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                        metric_name = "trunk_bpb"

                    cand_modes = []
                    if has_ema_cand:
                        cand_modes.extend(["ema_chord", "ema_sphere"])
                    if has_swa_cand:
                        if args.swa_sphere:
                            cand_modes.extend(["swa_chord", "swa_sphere", "swa_ts_hc", "bema_sphere"])
                        else:
                            cand_modes.extend(["swa_chord"])

                    cand_scores = {"raw": round(bpb_raw, 6)}
                    best_mode = "raw"
                    best_bpb = bpb_raw
                    for c_mode in cand_modes:
                        opt.sync_fp32_to_model(avg_mode=c_mode)
                        if len(gap_windows_box[0]) > 0:
                            gp_c = FP.eval_gap_probe(
                                model, ctok, toks, cats_mmap, gap_windows_box[0], rank, world,
                                opt=None, use_direct_leaf=False,
                            )
                            gp_c["tag"] = f"final_{c_mode}"
                            gp_c["step"] = int(step)
                            gp_c["tokens"] = int(total_tokens)
                            gp_c["t_s"] = round(float(clock.total()) if rank == 0 else elapsed_s, 2)
                            gap_curve.append(gp_c)
                            if rank == 0:
                                print(f"[gap_probe] {gp_c}", flush=True)
                            if metric_name == "val_res1_bpb":
                                c_bpb = float(gp_c["val_res1_bpb"])
                            else:
                                c_bpb = float(gp_c["val_all_bpb"])
                        else:
                            c_bpb, _ = FP.eval_trunk_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                        cand_scores[c_mode] = round(c_bpb, 6)
                        if val_b > 0 and c_bpb < best_bpb - 1e-5:
                            best_mode = c_mode
                            best_bpb = c_bpb

                    row_nu_final = opt.sync_fp32_to_model(avg_mode=best_mode)
                    ema_info = {
                        "enabled": True,
                        "metric": metric_name,
                        "chosen_mode": best_mode,
                        "used_ema": bool(best_mode.startswith("ema")),
                        "used_swa": bool(best_mode.startswith("swa") or best_mode.startswith("bema")),
                        "raw_bpb": round(bpb_raw, 6),
                        "best_bpb": round(best_bpb, 6),
                        "candidates": cand_scores,
                        "delta_bpb": round(best_bpb - bpb_raw, 6),
                        "val_bytes": int(val_b),
                        "eval_s": round(time.perf_counter() - t_ema0, 2),
                    }
                    if rank == 0:
                        print(f"[ema_select] {ema_info}", flush=True)
                else:
                    row_nu_final = row_nu_raw

                # Fold DualSurfaceEmbedding inside the clock BEFORE OOS static temperature calibration
                fold_info = model.fold_dual_surface_embeddings() if hasattr(model, "fold_dual_surface_embeddings") else {"folded": False}
                dualsurf_stats.update(fold_info)
                folded_in_clock = True

                if args.calib_tau and len(gap_windows_box[0]) > 0:
                    tau_info = FP.calibrate_static_logit_scale(
                        model, ctok, toks, cats_mmap, gap_windows_box[0], rank, world,
                    )
                    mcfg["logit_scale"] = float(tau_info["logit_scale"])
                    if rank == 0:
                        print(f"[calib_tau] {tau_info}", flush=True)

                head_fisher = build_head_fisher_precond(
                    row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
                )
                if args.dyn_eval:
                    smoke_mode = 0 < args.max_steps <= 16
                    dyn_cfg, dyn_info = calibrate_dynamic_eval(
                        model, ctok, head_fisher, holdout_texts,
                        seq_len=T_final, dyn_chunk=args.dyn_chunk,
                        device=device, rank=rank, world=world, use_ddp=use_ddp,
                        smoke_mode=smoke_mode,
                    )
                if args.ptr_enable:
                    eff_ptr_steps = min(int(args.ptr_steps), 20) if (0 < args.max_steps <= 16 and device.type != "cuda") else int(args.ptr_steps)
                    _, ptr_info = FP.fit(
                        model, ctok, toks, cats_mmap, offs, tagger,
                        rank, world, args.seed, ptr_fit_docs, val_eval_docs,
                        args.out, n_steps=eff_ptr_steps, force_save=bool(args.ptr_force_save),
                    )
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
                if "moe_max_load" in st and "moe_min_load" in st:
                    ml_str = f" mload=({float(st['moe_max_load']):.2f},{float(st['moe_min_load']):.2f})"
                elif "moe_max_load" in st:
                    ml_str = f" mload={float(st['moe_max_load']):.2f}"
                else:
                    ml_str = ""
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f}){ml_str}",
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

                    # Hot-swap completed background `Sub10Streamer` full `sub10` corpus at Stage 1->2 (`0s` stall on 8xH100)
                    if sub10_pending:
                        t_hs0 = time.perf_counter()
                        if rank == 0:
                            try:
                                wait_lim = 45.0 if cur_stage_idx == 0 else 5.0
                                full_info, sub10_err = sub10_streamer.try_join_full(max_wait_s=wait_lim)
                                if full_info is not None:
                                    tot_f = int(full_info["total_toks"])
                                    offs_f = np.load(os.path.join(retok_tmp_dir, "full_offs.npy"))
                                    phs_f = np.load(os.path.join(retok_tmp_dir, "full_prompt_hashes.npy"))
                                    toks_f = np.memmap(os.path.join(retok_tmp_dir, "full_merged.u16"), dtype=np.uint16, mode="r", shape=(tot_f,))
                                    cats_f = np.memmap(os.path.join(retok_tmp_dir, "full_merged_cats.u8"), dtype=np.uint8, mode="r", shape=(tot_f,))
                                    act_mf = (
                                        np.asarray(full_info["res"], dtype=np.int8),
                                        list(full_info["repos"]),
                                        list(full_info["insts"]),
                                    )
                                    shard_f, n_pr_f, eff_sh_f = assign_shards_from_prompt_hashes(
                                        phs_f, args.stratify_shards, args.seed + 1000
                                    )
                                    kp_f, kv_f = _compute_holdout_counts(len(offs_f))
                                    rem_unseen_repos = {r for r in act_mf[1] if r} - s1_all_repos
                                    forb_repos_use = (
                                        s1_all_repos
                                        if len(rem_unseen_repos) >= max(4, (kp_f + kv_f) * 2)
                                        else s1_train_repos
                                    )
                                    fit_f, val_f, excl_f = split_and_guard_holdout_docs(
                                        offs_f, act_mf, phs_f, kp_f, kv_f, args.seed, args.seq_len,
                                        forbidden_repos=forb_repos_use, forbidden_phs=s1_train_phs,
                                    )
                                    p_inc_f, repo_ids_f, sel_st_f = compute_selection_plan(
                                        offs_f, act_mf, phs_f, excl_f,
                                        T=args.seq_len,
                                        one_win_per_sess=bool(args.one_win_per_sess),
                                        tier_a_frac=args.tier_a_frac,
                                        repo_alpha=args.repo_alpha,
                                        res0_rel=args.res0_rel,
                                        dup_rel=args.dup_rel,
                                        fix_sampler_inversion=bool(args.fix_sampler_inversion),
                                    )
                                    sel_st_f["sub10_hotswapped"] = True
                                    sel_st_f["sub10_scan_s"] = float(full_info.get("scan_s", 0.0))
                                    sel_st_f["sub10_retok_s"] = float(full_info.get("retok_s", 0.0))
                                    sel_st_f["n_ptr_fit"] = len(fit_f)
                                    sel_st_f["n_val_eval"] = len(val_f)
                                    seen_f, val_r1_f = select_seen_probe_docs(
                                        offs_f, act_mf, p_inc_f, val_f, excl_f, args.seed
                                    )
                                    if args.spandedup:
                                        sys_f, inst_f, prim_f, rare_f, sd_st_f = compute_spandedup_tables(
                                            toks_f, cats_f, offs_f, ctok, act_mf, excl_f
                                        )
                                        sel_st_f["spandedup"] = sd_st_f
                                    else:
                                        sys_f = inst_f = prim_f = rare_f = None
                                    sub10_pkg = (
                                        "swapped", tot_f, shard_f, n_pr_f, eff_sh_f, kp_f, kv_f,
                                        fit_f, val_f, sorted(excl_f), p_inc_f, repo_ids_f, sel_st_f,
                                        seen_f, val_r1_f, sys_f, inst_f, prim_f, rare_f,
                                    )
                                elif sub10_err == "running":
                                    sub10_pkg = ("running", sub10_err)
                                else:
                                    sub10_pkg = ("failed", sub10_err)
                            except Exception as _s10_exc:
                                traceback.print_exc()
                                sub10_pkg = ("failed", repr(_s10_exc))
                        else:
                            sub10_pkg = None
                        if use_ddp:
                            s10_list = [sub10_pkg]
                            dist.broadcast_object_list(s10_list, src=0)
                            sub10_pkg = s10_list[0]
                        if sub10_pkg[0] == "swapped":
                            sub10_pending = False
                            sub10_swap_toks = int(total_tokens)
                            (
                                _, tot_f, shard_of, n_prompts, eff_shards, k_ptr_fit, k_val_eval,
                                ptr_fit_docs, val_eval_docs, excl_fl, p_inc, repo_ids, sel_stats,
                                seen_probe_docs, val_res1_list, sys_f, inst_f, prim_f, rare_f,
                            ) = sub10_pkg
                            toks = np.memmap(os.path.join(retok_tmp_dir, "full_merged.u16"), dtype=np.uint16, mode="r", shape=(int(tot_f),))
                            cats_mmap = np.memmap(os.path.join(retok_tmp_dir, "full_merged_cats.u8"), dtype=np.uint8, mode="r", shape=(int(tot_f),))
                            offs = np.load(os.path.join(retok_tmp_dir, "full_offs.npy"))
                            doc_indices = np.load(os.path.join(retok_tmp_dir, "full_doc_indices.npy"))
                            prompt_hashes = np.load(os.path.join(retok_tmp_dir, "full_prompt_hashes.npy"))
                            sess_hashes = np.load(os.path.join(retok_tmp_dir, "full_sess_hashes.npy"))
                            train_excl_set = set(excl_fl)
                            holdout_docs = val_eval_docs
                            resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                            if args.spandedup and sys_f is not None:
                                spandedup_box[0] = (sys_f, inst_f, prim_f)
                                if is_rare_gpu is not None and rare_f is not None:
                                    is_rare_gpu.copy_(torch.from_numpy(np.asarray(rare_f, dtype=bool)))
                                if spandedup_sketch is not None:
                                    spandedup_sketch.zero_()
                                if spandedup_delta is not None:
                                    spandedup_delta.zero_()
                            gap_windows_box[0] = FP.build_gap_probe_windows(
                                toks, cats_mmap, offs, val_eval_docs, set(val_res1_list), seen_probe_docs,
                                int(ctok.eos_id), int(args.seq_len),
                            )
                            epoch_cache.clear()
                            ep_next, frac_next = 0, 0.0
                            if args.dyn_eval:
                                holdout_texts = [
                                    src_dec.decode_body(src_toks, int(src_offs[int(doc_indices[d_i]), 0]), int(src_offs[int(doc_indices[d_i]), 1]))[0]
                                    for d_i in val_eval_docs
                                ]
                            dt_hs = time.perf_counter() - t_hs0
                            dt_t = torch.tensor([dt_hs], dtype=torch.float32, device=device)
                            if use_ddp:
                                dist.broadcast(dt_t, src=0)
                            dt_hs = float(dt_t.item())
                            if dt_hs > 0.5 and args.target_train_wall > 0.0 and math.isfinite(budget_s):
                                budget_s = max(10.0, budget_s - dt_hs)
                                step_budget_s = max(10.0, step_budget_s - dt_hs)
                            if rank == 0:
                                print(
                                    f"[sub10_hotswap] docs={len(offs)} toks={tot_f/1e6:.2f}M wait={dt_hs:.2f}s sel={sel_stats}",
                                    flush=True,
                                )
                        elif sub10_pkg[0] == "failed":
                            sub10_pending = False
                            if rank == 0:
                                print(f"[sub10_hotswap] kept_s1 err={sub10_pkg[1]}", flush=True)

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
                                        fix_sampler_inversion=bool(args.fix_sampler_inversion),
                                    )
                                    sel_stats2["meta_hotswapped"] = True
                                    sel_stats2["n_ptr_fit"] = len(fit2)
                                    sel_stats2["n_val_eval"] = len(val2)
                                    seen2, val_r1_2 = select_seen_probe_docs(
                                        offs, act_m2, p_inc2, val2, excl2, args.seed
                                    )
                                    if args.spandedup:
                                        sys2, inst2, prim2, _, sd_st2 = compute_spandedup_tables(
                                            toks, cats_mmap, offs, ctok, act_m2, excl2
                                        )
                                        sel_stats2["spandedup"] = sd_st2
                                    else:
                                        sys2 = inst2 = prim2 = None
                                    hs_pkg = (
                                        "swapped", fit2, val2, sorted(excl2), p_inc2, repo_ids2, sel_stats2,
                                        round(meta_s2, 2), meta_err2, seen2, val_r1_2, sys2, inst2, prim2,
                                    )
                                elif still_running:
                                    hs_pkg = ("running", None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                                else:
                                    hs_pkg = ("failed", None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                            except Exception as _mh_exc:
                                traceback.print_exc()
                                hs_pkg = ("failed", None, None, None, None, None, None, 0.0, repr(_mh_exc))
                        else:
                            hs_pkg = None
                        if use_ddp:
                            hs_list = [hs_pkg]
                            dist.broadcast_object_list(hs_list, src=0)
                            hs_pkg = hs_list[0]
                        if hs_pkg[0] == "swapped":
                            meta_pending = False
                            (
                                _, ptr_fit_docs, val_eval_docs, excl2_l, p_inc, repo_ids, sel_stats,
                                meta_s, meta_err, seen_probe_docs, val_res1_list, sys2, inst2, prim2,
                            ) = hs_pkg
                            train_excl_set = set(excl2_l)
                            resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                            if args.spandedup and sys2 is not None:
                                spandedup_box[0] = (sys2, inst2, prim2)
                            gap_windows_box[0] = FP.build_gap_probe_windows(
                                toks, cats_mmap, offs, val_eval_docs, set(val_res1_list), seen_probe_docs,
                                int(ctok.eos_id), int(args.seq_len),
                            )
                            epoch_cache.clear()
                            if args.dyn_eval:
                                holdout_texts = [
                                    src_dec.decode_body(src_toks, int(src_offs[int(doc_indices[d_i]), 0]), int(src_offs[int(doc_indices[d_i]), 1]))[0]
                                    for d_i in val_eval_docs
                                ]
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
                    cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                        offs=offs, spandedup_box=spandedup_box,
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
            row_nu_final = opt.sync_fp32_to_model(use_ema=False)
            head_fisher = build_head_fisher_precond(
                row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
            )

        if not folded_in_clock:
            fold_info = model.fold_dual_surface_embeddings() if hasattr(model, "fold_dual_surface_embeddings") else {"folded": False}
            dualsurf_stats.update(fold_info)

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
                    "moe": moe_stats,
                    "dualsurf": dualsurf_stats,
                    "ema": ema_info,
                    "calib_tau": tau_info,
                    "sub10": bool(args.sub10),
                    "gap_curve": gap_curve,
                    "pointer": ptr_info,
                    "dyn_calibration": dyn_info,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                f"stages={stage_log} ema={ema_info} ptr={ptr_info}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if meta_scanner is not None:
            meta_scanner.close()
        if sub10_streamer is not None:
            sub10_streamer.close()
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
