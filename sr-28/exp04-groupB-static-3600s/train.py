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
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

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
import fit_pointer
import lexical
import model as M
import optim_zero1 as OZ
import rendercopy
import suffix_prior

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
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,-1")
    ap.add_argument("--holo_period", type=int, default=8)
    ap.add_argument("--depth_alpha", type=float, default=0.0)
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
    # 3-Stage Native-32K Critical-Batch + SDE Step/Beta2 Scaling + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=-1)
    ap.add_argument("--stage1_end", type=float, default=0.18)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.76)
    ap.add_argument("--wsd_power", type=float, default=1.5)
    ap.add_argument("--min_lr_frac", type=float, default=0.008)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--b2_cd_target", type=float, default=0.995)
    ap.add_argument("--muon_b2_cd_target", type=float, default=0.985)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Unbiased res0_rel + Golden-Phase Exact Partition Tiling FFD
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--golden_part_tile", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--orphan_damp_win", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--fast_setup", type=int, default=1)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.78)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--fix_res0_pps", type=int, default=1)
    ap.add_argument("--datadecide_frac", type=float, default=1.0)
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--meta_timeout_s", type=float, default=270.0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=3600)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=64.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # Cooldown-Annealed Context-Token Loss + Pass-2+-Gated 12-Category IBD-Mask + HomoConj-CE + TF-MTP-{2,3}
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_copy_src", type=float, default=0.48)
    ap.add_argument("--w_tc_shell", type=float, default=0.38)
    ap.add_argument("--w_reply", type=float, default=0.40)
    ap.add_argument("--w_think", type=float, default=0.40)
    ap.add_argument("--w_user", type=float, default=0.40)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.28)
    ap.add_argument("--ibd_pass2_only", type=int, default=1)
    ap.add_argument("--dup_prompt_mask", type=int, default=1)
    ap.add_argument("--dup_sys_scale", type=float, default=0.10)
    ap.add_argument("--dup_sys_start", type=float, default=0.15)
    ap.add_argument("--ibd_dup_dead", type=float, default=0.20)
    ap.add_argument("--ibd_dup_src", type=float, default=0.30)
    ap.add_argument("--anneal_start", type=float, default=0.60)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--anneal_min_dead", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Pure-Static Surface Emb + FreqBand-WD + Annealed Emb/Head Dropout + Recency Frobenius-Sphere SWA + TempCal
    ap.add_argument("--use_fbt", type=int, default=0)
    ap.add_argument("--fbt_start", type=float, default=0.58)
    ap.add_argument("--fbt_prefix_min", type=float, default=0.20)
    ap.add_argument("--fbt_prefix_max", type=float, default=0.35)
    ap.add_argument("--use_pointer", type=int, default=0)
    ap.add_argument("--pointer_d_qk", type=int, default=64)
    ap.add_argument("--pointer_iters", type=int, default=280)
    ap.add_argument("--holdout_docs", type=int, default=152)
    ap.add_argument("--val_holdout_docs", type=int, default=24)
    ap.add_argument("--train_probe_docs", type=int, default=24)
    ap.add_argument("--mem_probe", type=int, default=1)
    ap.add_argument("--probe_eq_step", type=int, default=0)
    ap.add_argument("--probe_steps", type=str, default="4000,8000,11500")
    ap.add_argument("--use_rendercopy", type=int, default=0)
    ap.add_argument("--rendercopy_min_gain", type=float, default=0.00020)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--freq_wd_mode", type=int, default=1)
    ap.add_argument("--wd_emb", type=float, default=0.06)
    ap.add_argument("--wd_head", type=float, default=0.015)
    ap.add_argument("--emb_dropout", type=float, default=0.020)
    ap.add_argument("--head_dropout", type=float, default=0.045)
    ap.add_argument("--drop_anneal_start", type=float, default=0.65)
    ap.add_argument("--drop_off_frac", type=float, default=0.88)
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.68)
    ap.add_argument("--swa_count_target", type=int, default=48)
    ap.add_argument("--swa_power", type=float, default=1.5)
    ap.add_argument("--cal_head_temp", type=int, default=1)
    ap.add_argument("--head_temp_min_gain", type=float, default=0.00010)
    ap.add_argument("--use_suffix_prior", type=int, default=0)
    ap.add_argument("--suffix_prior_start", type=float, default=0.16)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Speedrun Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--dyn_eval", type=int, default=0)
    ap.add_argument("--dyn_holdout_docs", type=int, default=24)
    ap.add_argument("--dyn_chunk", type=int, default=512)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--target_train_wall", type=float, default=3344.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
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

def iter_chunks(file_path):
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip", buffer_size=16777216) as s:
            while True:
                buf = s.read(16777216)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    pigz_bin = shutil.which("pigz")
    if pigz_bin:
        p = subprocess.Popen([pigz_bin, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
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

stream_it = iter(iter_chunks(path))
pref_chunks = []
first_line = bytearray()
for u in stream_it:
    pref_chunks.append(u)
    nl = u.find(b"\n")
    if nl >= 0:
        first_line.extend(u[:nl])
        break
    first_line.extend(u)
    if len(first_line) > 262144:
        break

if not first_line:
    sys.exit(2)

full_stream = itertools.chain(pref_chunks, stream_it)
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
    for chunk in full_stream:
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
                    need_hdr = (len(hdr_buf) < 2048)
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
    for chunk in full_stream:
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
                    self._proc.wait()
            except Exception:
                pass
            self._proc = None
        self.cleanup_tmp()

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
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,95})(?:/|\b)"
)
_WS_REPO_STR_RE = re.compile(
    r"/(?:workspace|testbed)/([A-Za-z0-9_.\-]+__[A-Za-z0-9_.\-]+)(?=[/\s\"'`)\]}:;,\n]|$)"
)
_WS_REPO_BYTES_RE = re.compile(
    rb"/(?:workspace|testbed)/([A-Za-z0-9_.\-]+__[A-Za-z0-9_.\-]+)(?=[/\s\"'`)\]}:;,\n])"
)
_FAST_REPO_SCAN_CTX = None


def _canon_workspace_slug(slug: str) -> str:
    parts = slug.split("__")
    return f"{parts[0]}_{parts[1]}".lower() if len(parts) >= 2 else slug.lower()


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    """Zero-gzip repository fingerprint strictly after the shared system header."""
    scan = s[user_start:user_start + 32768] if user_start > 0 else s[:32768]
    m_ws = _WS_REPO_STR_RE.search(scan)
    if m_ws:
        return _hash64_nonzero(_canon_workspace_slug(m_ws.group(1)).encode("utf-8"))
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = _canon_workspace_slug(m.group(1))
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return 0
    return _hash64_nonzero(c.most_common(1)[0][0].encode("utf-8"))


def _extract_repo_name_str(s: str) -> str:
    """Extracts canonical repository identifier from raw text at ~0 cost during fused setup."""
    m_ws = _WS_REPO_STR_RE.search(s[:32768])
    if m_ws:
        return _canon_workspace_slug(m_ws.group(1))
    m_repo = REPO_RE.search(s[:16384])
    if m_repo:
        return _canon_workspace_slug(m_repo.group(1).replace("/", "__"))
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(s[:32768]):
        name = _canon_workspace_slug(m.group(1))
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    return c.most_common(1)[0][0] if c else ""


def _fast_repo_key_worker(rng_tuple):
    lo_i, hi_i = rng_tuple
    src_toks, src_offs, pb, bos_id, eot_id = _FAST_REPO_SCAN_CTX
    out = []
    for i in range(lo_i, hi_i):
        slo = int(src_offs[i, 0])
        shi = int(src_offs[i, 1])
        lo = slo + (1 if (shi > slo and int(src_toks[slo]) == bos_id) else 0)
        m = None
        if eot_id is not None:
            head_ids = src_toks[lo:min(shi, lo + 2500)]
            eots = np.flatnonzero(head_ids == eot_id)
            if len(eots) > 0:
                u0 = lo + int(eots[0]) + 1
                raw_b = b"".join(map(pb.__getitem__, src_toks[u0:min(shi, u0 + 384)].tolist()))
                m = _WS_REPO_BYTES_RE.search(raw_b)
        if m is None:
            raw_b2 = b"".join(map(pb.__getitem__, src_toks[lo:min(shi, lo + 8192)].tolist()))
            m = _WS_REPO_BYTES_RE.search(raw_b2)
            if m is None and shi > lo + 8192:
                raw_b3 = b"".join(map(pb.__getitem__, src_toks[lo + 8190:min(shi, lo + 32768)].tolist()))
                m = _WS_REPO_BYTES_RE.search(raw_b3)
        if m is not None:
            rk = _canon_workspace_slug(m.group(1).decode("utf-8", "ignore"))
        else:
            rk = ""
        out.append(rk)
    return lo_i, out


def extract_fast_repo_keys_parallel(src_toks, src_offs: np.ndarray, src_dec: SourceDecoder, n_workers: int = 16) -> list:
    """Extracts exact canonical `repo_key` directly from `tokens.bin` (`~2s` on 64-core CPU vs `~115s` gzip)."""
    global _FAST_REPO_SCAN_CTX
    n_tot = len(src_offs)
    if n_tot == 0:
        return []
    eff_w = min(max(1, int(n_workers)), max(1, n_tot // 64))
    bounds = np.linspace(0, n_tot, eff_w + 1, dtype=np.int64)
    tasks = [(int(bounds[w]), int(bounds[w + 1])) for w in range(eff_w) if bounds[w + 1] > bounds[w]]
    _FAST_REPO_SCAN_CTX = (src_toks, src_offs, src_dec.pb, src_dec.bos_id, src_dec.eot_id)
    try:
        if len(tasks) > 1:
            mp_ctx = multiprocessing.get_context("fork")
            with mp_ctx.Pool(processes=len(tasks)) as pool:
                parts = pool.map(_fast_repo_key_worker, tasks)
        else:
            parts = [_fast_repo_key_worker(tasks[0])]
    finally:
        _FAST_REPO_SCAN_CTX = None
    parts.sort(key=lambda x: x[0])
    repos = []
    for _, sub in parts:
        repos.extend(sub)
    return repos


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
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.lf = tok.token_to_id("\n")
        self.slow_think = np.array([not p or b"<" in p for p in tok.pb], dtype=bool)
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.tool_ids = tok.encode("tool")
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

    def _think_prefix(self, body: np.ndarray) -> int:
        if self.think_open is None or self.think_close is None or len(body) == 0:
            return 0
        i = int(body[0] == self.lf)
        if len(body) <= i or body[i] != self.think_open:
            return 0
        close = np.flatnonzero(body[i + 1:] == self.think_close)
        end = i + 1 + int(close[0]) if len(close) else len(body)
        if self.slow_think[body[i + 1:end]].any():
            return 0
        return end + int(end < len(body))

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
        dup_tool_mask = np.zeros(n_ids, dtype=bool)
        has_dup_tool = False
        seen_tool_lines = set()
        pb_get = self.pb.__getitem__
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
                    skip = self._think_prefix(body_ids)
                    if skip:
                        loc_cat[:skip] = 3
                        body_ids = body_ids[skip:]
                    if len(body_ids) > 0:
                        b_raw = b"".join(map(pb_get, body_ids.tolist()))
                        lens = pb_lens[body_ids]
                        ends = np.cumsum(lens, dtype=np.int64)

                        pos = 0
                        if not skip and b_raw.startswith(b"\n"):
                            pos = 1
                        if not skip and b_raw.startswith(b"<think>", pos):
                            mt = THINK_B.match(b_raw, pos)
                            pos = mt.end() if mt else len(b_raw)

                        body_cat = loc_cat[skip:skip + len(body_ids)]
                        if pos:
                            body_cat[:ends.searchsorted(pos, side="right")] = 3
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

            elif len(self.tool_ids) > 0 and self._match_role(ids_no_eos, p, self.tool_ids, eh):
                c_start = p + 2 + len(self.tool_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                has_eot = eot_ptr < len(eots)
                q = int(eots[eot_ptr]) if has_eot else (n_ids - 1)
                body_end = q if has_eot else (q + 1)
                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    b_raw = b"".join(map(pb_get, body_ids.tolist()))
                    if len(b_raw) >= 24 and b"\n" in b_raw:
                        dup_spans = []
                        cur_b = 0
                        for raw_ln in b_raw.splitlines(keepends=True):
                            nxt_b = cur_b + len(raw_ln)
                            s_ln = raw_ln.strip()
                            if len(s_ln) >= 24:
                                tab_i = s_ln.find(b"\t")
                                if 0 < tab_i <= 8 and s_ln[:tab_i].isdigit():
                                    s_ln = s_ln[tab_i + 1:].strip()
                                if len(s_ln) >= 24:
                                    if s_ln in seen_tool_lines:
                                        if dup_spans and dup_spans[-1][1] == cur_b:
                                            dup_spans[-1] = (dup_spans[-1][0], nxt_b)
                                        else:
                                            dup_spans.append((cur_b, nxt_b))
                                    else:
                                        seen_tool_lines.add(s_ln)
                            cur_b = nxt_b
                        if dup_spans:
                            lens = pb_lens[body_ids]
                            ends = np.cumsum(lens, dtype=np.int64)
                            is_dup_t = np.zeros(len(body_ids), dtype=bool)
                            for a, b in dup_spans:
                                i_d, j_d = ends.searchsorted((a, b), side="right")
                                is_dup_t[i_d:j_d] = True
                            is_dup_t[lens == 0] = False
                            if np.any(is_dup_t):
                                dup_tool_mask[c_start:body_end] = is_dup_t
                                has_dup_tool = True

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

        if has_dup_tool:
            cat_slice = full_cat[:n_ids]
            cat_slice[dup_tool_mask & (cat_slice == 0)] = 10
            cat_slice[dup_tool_mask & (cat_slice == 8)] = 11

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
    """12-category corpus probe (`0s` overhead via pre-tagged `cats_mmap`) with dataset-agnostic fallback."""
    n_probe = min(len(offs), 64)
    counts = np.zeros(12, dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            counts += np.bincount(cats_mmap[slo:shi], minlength=12)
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
    max_repo_count: int = 8,
):
    """Picks up to `k_holdout` unseen-repo (`rc <= max_repo_count`) `resolved=1` sessions strictly from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < max(96, k_holdout * 8):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))
    rng = np.random.default_rng((seed, 271828))
    max_rc_cap = max(1, int(max_repo_count))
    has_repo_meta = False

    if meta is not None:
        res_arr, repos, _ = meta
        non_empty_r = sum(1 for r in repos if r)
        rc = collections.Counter(r for r in repos if r)
        has_repo_meta = (non_empty_r >= int(0.80 * n)) and (len(rc) >= 8)
        res1_sing = [
            i for i in range(n)
            if repos[i] and rc[repos[i]] == 1 and int(res_arr[i]) == 1 and min_l <= lens[i] <= max_l
        ]
        other_sing = [
            i for i in range(n)
            if repos[i] and rc[repos[i]] == 1 and int(res_arr[i]) != 1 and min_l <= lens[i] <= max_l
        ]
        rng.shuffle(res1_sing)
        rng.shuffle(other_sing)
        singletons = res1_sing + other_sing
        if len(singletons) < k_holdout and max_rc_cap >= 2:
            seen_repos = {repos[i] for i in singletons if repos[i]}
            by_small_repo = collections.defaultdict(list)
            for i in range(n):
                rk = repos[i]
                if rk and (rk not in seen_repos) and (2 <= rc[rk] <= max_rc_cap) and (min_l <= lens[i] <= max_l):
                    by_small_repo[rk].append(i)
            med_l = float(np.median(lens))
            for max_rc in tuple(c for c in (2, 4, 8) if c <= max_rc_cap):
                if len(singletons) >= k_holdout:
                    break
                tier_res1, tier_other = [], []
                for rk, idxs in list(by_small_repo.items()):
                    if rc[rk] > max_rc:
                        continue
                    del by_small_repo[rk]
                    best_i = max(
                        idxs,
                        key=lambda idx: (
                            1 if int(res_arr[idx]) == 1 else 0,
                            -abs(float(lens[idx]) - med_l),
                            -idx,
                        ),
                    )
                    if int(res_arr[best_i]) == 1:
                        tier_res1.append(best_i)
                    else:
                        tier_other.append(best_i)
                rng.shuffle(tier_res1)
                rng.shuffle(tier_other)
                singletons.extend(tier_res1 + tier_other)
    else:
        res_arr = None
        singletons = []

    if (not has_repo_meta) and len(singletons) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        seen_s = set(singletons)
        extra_res1 = [
            i for i in range(n)
            if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in seen_s
            and (res_arr is None or int(res_arr[i]) == 1)
        ]
        extra_rest = [
            i for i in range(n)
            if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in seen_s
            and (res_arr is not None and int(res_arr[i]) != 1)
        ]
        rng.shuffle(extra_res1)
        rng.shuffle(extra_rest)
        singletons.extend(extra_res1 + extra_rest)
    if (not has_repo_meta) and len(singletons) < k_holdout:
        seen_s = set(singletons)
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in seen_s]
        rng.shuffle(extra2)
        singletons.extend(extra2)
    if not singletons:
        return []

    return sorted(int(x) for x in singletons[:k_holdout])


def pick_in_train_probe_docs(
    offs: np.ndarray, meta, holdout_set: set, p_inc: np.ndarray, k_probe: int, seed: int, seq_len: int
):
    """Picks up to `k_probe` active in-train `resolved=1` sessions (`p_inc >= 0.8`) to measure exact `train_res1_bpb`."""
    n = len(offs)
    if k_probe <= 0 or n < 16:
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))
    res_arr = meta[0] if meta is not None else None
    repos = meta[1] if meta is not None else ([""] * n)
    cands_r1 = [
        i for i in range(n)
        if (i not in holdout_set)
        and float(p_inc[i]) >= 0.80
        and min_l <= lens[i] <= max_l
        and (res_arr is None or int(res_arr[i]) == 1)
    ]
    if len(cands_r1) < k_probe:
        seen_c = set(cands_r1)
        cands_r1.extend(
            i for i in range(n)
            if (i not in holdout_set) and (i not in seen_c) and float(p_inc[i]) > 0.0 and lens[i] >= min_l
        )
    if not cands_r1:
        return []
    rng = np.random.default_rng((int(seed), 515151))
    rng.shuffle(cands_r1)
    picked = []
    seen_repos = set()
    for idx in cands_r1:
        rk = repos[idx]
        if rk and rk in seen_repos:
            continue
        if rk:
            seen_repos.add(rk)
        picked.append(int(idx))
        if len(picked) >= k_probe:
            break
    if len(picked) < k_probe:
        seen_p = set(picked)
        for idx in cands_r1:
            if idx not in seen_p:
                picked.append(int(idx))
                if len(picked) >= k_probe:
                    break
    return sorted(picked)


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
    fix_res0_pps: bool = True,
    datadecide_frac: float = 1.0,
    seed: int = 0,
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

    if fix_res0_pps:
        q_inst = np.ones(N, dtype=np.float64)
        if use_inst:
            q_inst[~is_prim] *= float(dup_rel)
        q_inst[is_hold] = 0.0
        repo_num = np.bincount(repo_ids, weights=eff_L_train * q_inst, minlength=n_repos)
        mean_q = repo_num / np.maximum(repo_toks, 1.0)
        res_mult = np.where(res_arr == 0, float(res0_rel), 1.0) if use_res else np.ones(N, dtype=np.float64)
        score = repo_w[repo_ids] * (q_inst / np.maximum(mean_q[repo_ids], 1e-6)) * res_mult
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

    dd_frac = float(datadecide_frac)
    if 0.05 <= dd_frac < 0.999 and N >= 128:
        rng_dd = np.random.default_rng((int(seed), 60606))
        if use_repo and n_repos >= 16:
            active_rids = [r for r in range(n_repos) if repo_toks[r] > 0]
            rng_dd.shuffle(active_rids)
            keep_r = set(active_rids[:max(4, int(round(len(active_rids) * dd_frac)))])
            dd_mask = np.array([int(repo_ids[i]) in keep_r for i in range(N)], dtype=bool)
        else:
            dd_mask = rng_dd.random(N) < dd_frac
        p_inc = np.where(dd_mask & (~is_hold), p_inc, np.float32(0.0))

    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(float(np.sum(p_inc.astype(np.float64) * eff_L_train)) / 1e9, 4),
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "fix_res0_pps": bool(fix_res0_pps),
        "golden_part_tile": bool(golden_part_tile),
        "datadecide_frac": round(dd_frac, 4),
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
            u0 = float(rng.random())
            if float(p_inc[grp[0]]) >= 0.999:
                always_list.append(grp[0])
                grp_rest = grp[1:]
            else:
                grp_rest = grp
            if len(grp_rest) > 0:
                r_idxs = np.asarray(grp_rest, dtype=np.int64)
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
    golden_part_tile: bool = False,
):
    """Packs `<=T` sessions intact and `>T` sessions via Golden-Phase Exact Partition Tiling (`golden_part_tile`)
    or 1-Window Rotating Eval-Aligned FFD (`one_win_per_sess`)."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    warm_tile = min(4096 if T >= 32768 else max(256, T // 8), max(1, T // 4))
    stride_tile = max(1, T - warm_tile)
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
            if int(epoch) <= 0:
                shift = 0
            else:
                u_ep = ((float(epoch) * GoldenEpochResampler.PHI + (hv / 2147483648.0)) % 1.0)
                shift = int(round(u_ep * (stride_tile // 2)))
            full_bins.append([(s_idx, slo, slo + T, 0)])
            prev_hi = T
            first_tail = True
            while prev_hi < n:
                lo_w = (T - warm_tile - shift) if first_tail else (prev_hi - warm_tile)
                first_tail = False
                lo_w = max(0, lo_w)
                hi_w = min(n, lo_w + T)
                seg_len = hi_w - lo_w
                sf_w = prev_hi - lo_w
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo_w, slo + hi_w, sf_w)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + lo_w, slo + hi_w, sf_w))
                prev_hi = hi_w
        elif one_win_per_sess:
            n_win = (n - T + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            if n_win > 2:
                win_order = list(range(0, n_win, 2)) + list(range(1, n_win, 2))
                w = win_order[(int(epoch) + hv) % n_win]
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
    offs: np.ndarray,
    segs,
    T: int,
    bos_id: int,
    eos_id: int,
    orphan_damp_win: int = 4096,
):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` with rotated-prefix orphan-copy damping (`cat=9`)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    od_win = int(orphan_damp_win)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]
            if offs is not None and a_lo > int(offs[s_idx, 0]):
                full_sub = cats[pos + sf:pos + L]
                full_sub[full_sub == 11] = 8
                if od_win > sf:
                    od_end = min(L, od_win)
                    if od_end > sf:
                        sub = cats[pos + sf:pos + od_end]
                        sub[sub == 7] = 9
                        sub[sub == 10] = 0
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
        offs: np.ndarray,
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
        orphan_damp_win: int = 4096,
        start_ep: int = 0,
        start_frac: float = 0.0,
        autostart: bool = True,
    ):
        self.toks, self.cats_mmap, self.offs = toks, cats_mmap, offs
        self.orphan_damp_win = int(orphan_damp_win)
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
        self._init_n_ep_steps = n_ep_steps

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

    def is_pass2_plus(self, step_idx0: int) -> bool:
        """Lock-free O(1) check whether 0-indexed batch `step_idx0` is in integer epoch >= 1."""
        if self._init_ep >= 1:
            return True
        return int(step_idx0) >= max(1, self._init_n_ep_steps - self._init_ep_step)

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
                        self.toks, self.cats_mmap, self.offs, self.bins[b_idx], T,
                        self.bos_id, self.eos_id, orphan_damp_win=self.orphan_damp_win,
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
    wsd_decay: float = 0.76,
    min_lr_frac: float = 0.008,
    anneal_start: float = 0.68,
    anneal_min: float = 0.30,
    mom_cooldown: bool = True,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    crit_batch_exp: float = 0.35,
    sde_ramp_steps: int = 32,
    wsd_power: float = 1.5,
):
    """Continuous clock-fraction Power-WSD (`(1 - cd_prog) ** wsd_power`) + smooth SDE critical-batch compensation
    (`R_B ** crit_batch_exp` across the `262K -> 524K` Stage-3 batch-token doubling) + target annealing + MomCooldown.
    """
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        rem = (1.0 - cd_prog) ** max(0.25, float(wsd_power))
        wsd_f = max(min_lr_frac, min_lr_frac + (1.0 - min_lr_frac) * rem)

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


def build_freq_band_wd_masks(train_tok_counts: np.ndarray, ctok: M.CopyTikTok, mode: int = 1):
    """Builds separate decoupled WD masks `(emb_mask, head_mask, stats)` `[V]`:
    - `emb_mask`: unit-mean over non-specials, targeting mid/high-freq repo tokens so `tok_emb` decays toward `SurfaceEmbedding`.
    - `head_mask`: strictly `0.0` above `q82` and on specials so bias-free `lm_head` radial norms for ubiquitous cross-repo
      JSON/Python/Bash syntax tokens remain completely unthrottled while repo-idiosyncratic `[q10, q72]` rows gently decay.
    """
    V = int(ctok.vocab_size)
    emb_mask = np.ones(V, dtype=np.float32)
    head_mask = np.ones(V, dtype=np.float32)
    spec_ids = set(int(v) for v in ctok.special_tokens.values())
    spec_ids.add(int(ctok.bos_id))
    spec_ids.add(int(ctok.eos_id))
    is_spec = np.zeros(V, dtype=bool)
    for sid in spec_ids:
        if 0 <= sid < V:
            is_spec[sid] = True
    emb_mask[is_spec] = 0.0
    head_mask[is_spec] = 0.0
    non_spec = ~is_spec
    stats = {"mode": int(mode), "n_special": int(is_spec.sum()), "mean_non_spec": 1.0, "head_zero_above_q82": False}
    if int(mode) <= 0 or train_tok_counts is None or int(non_spec.sum()) < 16:
        t_em = torch.from_numpy(emb_mask)
        return t_em, torch.from_numpy(head_mask), stats

    cnt = np.asarray(train_tok_counts[:V], dtype=np.float64)
    log_c = np.log1p(np.maximum(cnt, 0.0))
    pos_lc = log_c[non_spec & (cnt > 0)]
    if len(pos_lc) < 32:
        t_em = torch.from_numpy(emb_mask)
        return t_em, torch.from_numpy(head_mask), stats

    q10, q15, q35, q45, q72, q82, q90, q995 = np.quantile(
        pos_lc, [0.10, 0.15, 0.35, 0.45, 0.72, 0.82, 0.90, 0.995]
    )
    if q90 <= q15 + 1e-6:
        t_em = torch.from_numpy(emb_mask)
        return t_em, torch.from_numpy(head_mask), stats

    raw_e = np.full(V, 0.20, dtype=np.float64)
    x = log_c
    m_up = (x > q15) & (x < q45)
    if q45 > q15 + 1e-6 and np.any(m_up):
        u = (x[m_up] - q15) / (q45 - q15)
        raw_e[m_up] = 0.20 + (1.60 - 0.20) * 0.5 * (1.0 - np.cos(np.pi * u))
    raw_e[(x >= q45) & (x <= q90)] = 1.60
    m_dn = (x > q90) & (x < q995)
    if q995 > q90 + 1e-6 and np.any(m_dn):
        u = (x[m_dn] - q90) / (q995 - q90)
        raw_e[m_dn] = 1.60 - (1.60 - 0.35) * 0.5 * (1.0 - np.cos(np.pi * u))
    raw_e[x >= q995] = 0.35
    raw_e[cnt <= 0] = 0.0
    raw_e[is_spec] = 0.0
    pos_ns = non_spec & (cnt > 0)
    mean_ns = float(raw_e[pos_ns].mean()) if np.any(pos_ns) else float(raw_e[non_spec].mean())
    if mean_ns > 1e-6:
        raw_e[pos_ns] /= mean_ns
    emb_mask = raw_e.astype(np.float32)
    emb_mask[is_spec] = 0.0

    # Bias-free `lm_head` syntax-preserving band: peak 1.0 on [q35, q72], strictly 0.0 above q82, on unseen, and on specials
    raw_h = np.zeros(V, dtype=np.float64)
    raw_h[(cnt > 0) & (x <= q10)] = 0.15
    mh_up = (cnt > 0) & (x > q10) & (x < q35)
    if q35 > q10 + 1e-6 and np.any(mh_up):
        uh = (x[mh_up] - q10) / (q35 - q10)
        raw_h[mh_up] = 0.15 + (1.00 - 0.15) * 0.5 * (1.0 - np.cos(np.pi * uh))
    raw_h[(x >= q35) & (x <= q72)] = 1.00
    mh_dn = (x > q72) & (x < q82)
    if q82 > q72 + 1e-6 and np.any(mh_dn):
        uh = (x[mh_dn] - q72) / (q82 - q72)
        raw_h[mh_dn] = 0.5 * (1.0 + np.cos(np.pi * uh))
    raw_h[x >= q82] = 0.0
    raw_h[cnt <= 0] = 0.0
    raw_h[is_spec] = 0.0
    head_mask = raw_h.astype(np.float32)

    stats = {
        "mode": int(mode),
        "n_special": int(is_spec.sum()),
        "q_cnt": [round(float(np.expm1(q)), 1) for q in (q15, q45, q82, q90, q995)],
        "emb_min_ns": round(float(emb_mask[non_spec].min()), 4),
        "emb_max_ns": round(float(emb_mask[non_spec].max()), 4),
        "mean_non_spec": round(float(emb_mask[non_spec].mean()), 6),
        "head_mean_ns": round(float(head_mask[non_spec].mean()), 4),
        "head_zero_frac_ns": round(float(np.mean(head_mask[non_spec] == 0.0)), 4),
        "head_zero_above_q82": True,
    }
    return torch.from_numpy(emb_mask), torch.from_numpy(head_mask), stats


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


def build_holdout_windows(
    w_helper,
    holdout_texts: list,
    seq_len: int,
    min_doc_toks: int,
    rank: int,
    world: int,
    smoke_mode: bool = False,
):
    """Tokenizes unseen-repo holdout texts and shards sliding 32K windows longest-first across ranks (KNOWN_FAILURES #2)."""
    n_docs = len(holdout_texts)
    doc_bytes_np = np.zeros((n_docs,), dtype=np.float64)
    all_win_specs = []
    max_wins = 2 if smoke_mode else 12
    S = max(1, seq_len // 2)

    for d_idx, text in enumerate(holdout_texts):
        if not text:
            continue
        if smoke_mode and len(text) > max(seq_len * 24, 65536):
            text = text[:max(seq_len * 24, 65536)]
        ids_list = w_helper.tokenize(text)
        if len(ids_list) <= min_doc_toks:
            continue
        offs_list = w_helper.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        if not a_spans or not offs_list:
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        lo, prev, w_cnt, last_hi = 0, 0, 0, 0
        n_tok = len(ids_list)
        doc_wins = []
        while lo < n_tok and w_cnt < max_wins:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids_list = ids_list[lo:hi]
            win_mask_np = a_mask[lo:hi]
            if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                doc_wins.append((len(win_ids_list), d_idx, lo, sf, win_ids_list, win_mask_np[sf:len(win_ids_list)].copy()))
                last_hi = hi
                w_cnt += 1
            elif not smoke_mode:
                last_hi = hi
                w_cnt += 1
            if hi == n_tok:
                break
            prev = hi
            lo += S
        if not doc_wins:
            continue
        if smoke_mode:
            # Exact evaluated-window byte denominator in smoke mode when early prompt-only windows were skipped
            eval_spans = []
            for (_, _, w_lo_i, sf_i, win_ids_i, _) in doc_wins:
                c0 = int(offs_np[w_lo_i + sf_i, 0])
                c1 = int(offs_np[w_lo_i + len(win_ids_i) - 1, 1])
                for (a, b) in a_spans:
                    if b > c0 and a < c1:
                        eval_spans.append((max(a, c0), min(b, c1)))
            a_bytes = span_bytes(text, eval_spans)
        elif last_hi < n_tok:
            char_hi = int(offs_np[last_hi - 1, 1])
            clipped_spans = [(a, min(b, char_hi)) for (a, b) in a_spans if a < char_hi]
            a_bytes = span_bytes(text, clipped_spans)
        else:
            a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0:
            continue
        doc_bytes_np[d_idx] = float(a_bytes)
        all_win_specs.extend(doc_wins)

    all_win_specs.sort(key=lambda x: (-x[0], x[1], x[2]))
    my_win_specs = [(d_idx, sf, win_ids_list, sel_np) for (_, d_idx, _, sf, win_ids_list, sel_np) in all_win_specs[rank::world]]
    return doc_bytes_np, my_win_specs, len(all_win_specs)


@torch.no_grad()
def eval_static_holdout_bpb(
    model,
    doc_bytes_np: np.ndarray,
    my_win_specs: list,
    seq_len: int,
    eot_id_h: int,
    device: torch.device,
    use_ddp: bool,
) -> float:
    """Computes exact window-sharded static holdout `tool_args` BPB across all ranks."""
    valid_d = doc_bytes_np > 0
    total_bytes = float(doc_bytes_np[valid_d].sum())
    if total_bytes <= 0:
        return 0.0
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    W_fp32 = model.lm_head.weight.detach().float()
    ln2 = math.log(2.0)
    bits_acc = torch.zeros(1, dtype=torch.float64, device=device)

    for (_d_idx, sf, win_ids_list, sel_np) in my_win_specs:
        ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        cos_r = rope_cos.index_select(0, pos_r)
        sin_r = rope_sin.index_select(0, pos_r)
        ids_1d = ids_2d.reshape(-1)
        log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
        if bool(model.use_fbt and model.fbt is not None):
            _, h_st = model.hidden_dual(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                log_pos=log_pos_r, sink_local=sink_r,
            )
        else:
            h_st = model.hidden(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                log_pos=log_pos_r, sink_local=sink_r,
            )
        T_w = ids_1d.shape[0]
        sel_mask = torch.from_numpy(sel_np).to(device=device, dtype=torch.bool)
        tgt_sel = ids_1d[sf:T_w][sel_mask]
        if tgt_sel.numel() > 0:
            logits_sel = torch.mm(h_st[sf - 1:T_w - 1][sel_mask].float(), W_fp32.t())
            nll_bits = F.cross_entropy(logits_sel, tgt_sel, reduction="none").double().sum() / ln2
            bits_acc[0] += nll_bits

    if use_ddp:
        dist.all_reduce(bits_acc, op=dist.ReduceOp.SUM)
    return float(bits_acc.item()) / total_bytes


def select_swa_or_last(
    model,
    opt: OZ.ShardedSplitMuonH,
    ctok: M.CopyTikTok,
    holdout_texts: list,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Evaluates `last` vs `swa` weights on unseen-repo holdout windows before folding surface rows; keeps better."""
    t0 = time.perf_counter()
    row_nu_final = opt.sync_fp32_to_model()
    if opt.swa_count < 2 or len(holdout_texts) == 0:
        return row_nu_final, {"status": "kept_last_no_swa", "swa_count": int(opt.swa_count)}

    static_cfg = {"enabled": False, "chunk": int(dyn_chunk)}
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=None)
    min_doc_toks = max(64, int(dyn_chunk))
    doc_bytes_np, my_win_specs, n_wins = build_holdout_windows(
        w_helper, holdout_texts, seq_len, min_doc_toks, rank, world, smoke_mode=smoke_mode
    )
    if float(doc_bytes_np.sum()) <= 0 or n_wins == 0:
        return row_nu_final, {"status": "kept_last_empty_holdout", "swa_count": int(opt.swa_count)}

    last_bpb = eval_static_holdout_bpb(model, doc_bytes_np, my_win_specs, seq_len, int(w_helper.eot_id), device, use_ddp)
    last_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    opt.swap_swa_shards()
    row_nu_swa = opt.sync_fp32_to_model()
    swa_raw_bpb = eval_static_holdout_bpb(model, doc_bytes_np, my_win_specs, seq_len, int(w_helper.eot_id), device, use_ddp)
    swa_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Frobenius Hyperball SWA (`alpha=1.0` and `alpha=0.7`): restores Muon / lm_head Frobenius sphere radius
    def _make_frob_swa_sd(alpha: float):
        out_sd = {}
        with torch.no_grad():
            for k, v in swa_sd.items():
                v_last = last_sd[k]
                if not v.is_floating_point():
                    out_sd[k] = v_last
                    continue
                v_mix = v.float() if alpha >= 0.9999 else (alpha * v.float() + (1.0 - alpha) * v_last.float())
                if v.ndim >= 2 and ("embed" not in k) and ("surface" not in k):
                    fn_last = v_last.float().norm()
                    fn_mix = v_mix.norm().clamp_min(1e-12)
                    out_sd[k] = (v_mix * (fn_last / fn_mix)).to(v.dtype)
                else:
                    out_sd[k] = v_mix.to(v.dtype)
        return out_sd

    sph_sd = _make_frob_swa_sd(1.0)
    model.load_state_dict(sph_sd)
    model.mark_weights_dirty()
    swa_sph_bpb = eval_static_holdout_bpb(model, doc_bytes_np, my_win_specs, seq_len, int(w_helper.eot_id), device, use_ddp)

    sph085_sd = _make_frob_swa_sd(0.85)
    model.load_state_dict(sph085_sd)
    model.mark_weights_dirty()
    swa_sph085_bpb = eval_static_holdout_bpb(model, doc_bytes_np, my_win_specs, seq_len, int(w_helper.eot_id), device, use_ddp)

    sph07_sd = _make_frob_swa_sd(0.7)
    model.load_state_dict(sph07_sd)
    model.mark_weights_dirty()
    swa_sph07_bpb = eval_static_holdout_bpb(model, doc_bytes_np, my_win_specs, seq_len, int(w_helper.eot_id), device, use_ddp)

    sph05_sd = _make_frob_swa_sd(0.5)
    model.load_state_dict(sph05_sd)
    model.mark_weights_dirty()
    swa_sph05_bpb = eval_static_holdout_bpb(model, doc_bytes_np, my_win_specs, seq_len, int(w_helper.eot_id), device, use_ddp)

    # Restore optimizer FP32 shards to non-SWA state for cleanliness; load winning state_dict into model
    opt.swap_swa_shards()

    cands_swa = [
        ("swa_raw", swa_raw_bpb, swa_sd),
        ("swa_sph", swa_sph_bpb, sph_sd),
        ("swa_sph085", swa_sph085_bpb, sph085_sd),
        ("swa_sph07", swa_sph07_bpb, sph07_sd),
        ("swa_sph05", swa_sph05_bpb, sph05_sd),
    ]
    finite_cands = [c for c in cands_swa if math.isfinite(c[1])]
    best_swa_name, best_swa_bpb, best_swa_sd = min(finite_cands, key=lambda x: x[1]) if finite_cands else ("swa_raw", float("inf"), swa_sd)
    swa_gain = last_bpb - best_swa_bpb
    if math.isfinite(best_swa_bpb) and swa_gain > 2e-5:
        chosen = best_swa_name
        model.load_state_dict(best_swa_sd)
        model.mark_weights_dirty()
        row_nu_out = row_nu_swa
    else:
        chosen = "last"
        model.load_state_dict(last_sd)
        model.mark_weights_dirty()
        row_nu_out = row_nu_final

    del last_sd, swa_sd, sph_sd, sph085_sd, sph07_sd, sph05_sd
    swa_info = {
        "status": f"selected_{chosen}",
        "selected": chosen,
        "swa_count": int(opt.swa_count),
        "swa_power": round(float(opt.swa_power), 3),
        "n_windows": int(n_wins),
        "last_bpb": round(last_bpb, 6),
        "swa_raw_bpb": round(swa_raw_bpb, 6),
        "swa_sph_bpb": round(swa_sph_bpb, 6),
        "swa_sph085_bpb": round(swa_sph085_bpb, 6),
        "swa_sph07_bpb": round(swa_sph07_bpb, 6),
        "swa_sph05_bpb": round(swa_sph05_bpb, 6),
        "swa_gain_bpb": round(max(0.0, swa_gain), 6),
        "eval_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[swa holdout] {swa_info}", flush=True)
    return row_nu_out, swa_info


@torch.no_grad()
def eval_static_holdout_bpb_grid(
    model,
    doc_bytes_np: np.ndarray,
    my_win_specs: list,
    seq_len: int,
    eot_id_h: int,
    taus: list,
    device: torch.device,
    use_ddp: bool,
) -> np.ndarray:
    """Computes exact window-sharded static holdout `tool_args` BPB across a grid of scalar temperatures `taus`."""
    K = len(taus)
    valid_d = doc_bytes_np > 0
    total_bytes = float(doc_bytes_np[valid_d].sum())
    if total_bytes <= 0 or K == 0:
        return np.zeros(K, dtype=np.float64)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    W_fp32 = model.lm_head.weight.detach().float()
    inv_taus = [1.0 / float(t) for t in taus]
    ln2 = math.log(2.0)
    bits_acc = torch.zeros(K, dtype=torch.float64, device=device)

    for (_d_idx, sf, win_ids_list, sel_np) in my_win_specs:
        ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        cos_r = rope_cos.index_select(0, pos_r)
        sin_r = rope_sin.index_select(0, pos_r)
        ids_1d = ids_2d.reshape(-1)
        log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
        if bool(model.use_fbt and model.fbt is not None):
            _, h_st = model.hidden_dual(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                log_pos=log_pos_r, sink_local=sink_r,
            )
        else:
            h_st = model.hidden(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                log_pos=log_pos_r, sink_local=sink_r,
            )
        T_w = ids_1d.shape[0]
        sel_mask = torch.from_numpy(sel_np).to(device=device, dtype=torch.bool)
        tgt_sel = ids_1d[sf:T_w][sel_mask]
        if tgt_sel.numel() > 0:
            logits_sel = torch.mm(h_st[sf - 1:T_w - 1][sel_mask].float(), W_fp32.t())
            tgt_log = logits_sel.gather(1, tgt_sel.unsqueeze(1)).squeeze(1)
            for k_i, inv_t in enumerate(inv_taus):
                lse = torch.logsumexp(logits_sel * inv_t, dim=-1)
                bits_acc[k_i] += (lse - tgt_log * inv_t).double().sum() / ln2

    if use_ddp:
        dist.all_reduce(bits_acc, op=dist.ReduceOp.SUM)
    return (bits_acc.cpu().numpy() / total_bytes).astype(np.float64)


@torch.no_grad()
def calibrate_static_head_temp(
    model,
    ctok: M.CopyTikTok,
    fit_texts: list,
    val_texts: list,
    seq_len: int,
    dyn_chunk: int,
    min_gain: float,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
) -> dict:
    """Zero-FLOP post-SWA readout temperature calibration (`Guo et al., ICML 2017`):
    fits 1 scalar `tau*` on unseen-repo `fit_texts`, verifies out-of-sample gain on disjoint `val_texts`,
    and folds `1/tau*` in-place into `model.lm_head.weight` (`0.0s` Dev scoring cost).
    """
    t0 = time.perf_counter()
    if len(fit_texts) == 0 and len(val_texts) == 0:
        return {"status": "skipped_empty_holdout", "applied": False, "tau": 1.0}
    static_cfg = {"enabled": False, "chunk": int(dyn_chunk)}
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=None)
    min_doc_toks = 16 if smoke_mode else max(64, int(dyn_chunk))
    eff_fit = fit_texts if len(fit_texts) > 0 else val_texts
    eff_val = val_texts if len(val_texts) > 0 else fit_texts
    fit_bytes, fit_wins, n_fit_w = build_holdout_windows(
        w_helper, eff_fit, seq_len, min_doc_toks, rank, world, smoke_mode=smoke_mode
    )
    val_bytes, val_wins, n_val_w = build_holdout_windows(
        w_helper, eff_val, seq_len, min_doc_toks, rank, world, smoke_mode=smoke_mode
    )
    if float(fit_bytes.sum()) <= 0 or float(val_bytes.sum()) <= 0 or n_fit_w == 0 or n_val_w == 0:
        return {"status": "skipped_no_windows", "applied": False, "tau": 1.0}

    taus = [round(0.84 + 0.02 * j, 4) for j in range(36)]
    idx_1 = taus.index(1.0)
    fit_bpbs = eval_static_holdout_bpb_grid(
        model, fit_bytes, fit_wins, seq_len, int(w_helper.eot_id), taus, device, use_ddp
    )
    val_bpbs = eval_static_holdout_bpb_grid(
        model, val_bytes, val_wins, seq_len, int(w_helper.eot_id), taus, device, use_ddp
    )
    dec_t = torch.tensor([1.0, 0.0], dtype=torch.float32, device=device)
    best_j = int(np.argmin(fit_bpbs))
    tau_cand = float(taus[best_j])
    fit_base = float(fit_bpbs[idx_1])
    val_base = float(val_bpbs[idx_1])
    fit_gain = fit_base - float(fit_bpbs[best_j])
    val_gain = val_base - float(val_bpbs[best_j])
    if rank == 0:
        if (
            best_j != idx_1
            and math.isfinite(fit_gain)
            and math.isfinite(val_gain)
            and fit_gain >= float(min_gain)
            and val_gain >= float(min_gain)
        ):
            dec_t[0] = tau_cand
            dec_t[1] = 1.0
    if use_ddp:
        dist.broadcast(dec_t, src=0)
    tau_star = float(dec_t[0].item())
    applied = bool(dec_t[1].item() > 0.5)
    if applied:
        model.lm_head.weight.data.mul_(1.0 / tau_star)
        model.mark_weights_dirty()
    info = {
        "status": "applied" if applied else "kept_unit_temp",
        "applied": applied,
        "tau": round(tau_star, 4),
        "tau_cand": round(tau_cand, 4),
        "fit_base_bpb": round(fit_base, 6),
        "fit_cal_bpb": round(float(fit_bpbs[best_j]), 6),
        "fit_gain_bpb": round(fit_gain, 6),
        "val_base_bpb": round(val_base, 6),
        "val_cal_bpb": round(float(val_bpbs[best_j]), 6),
        "val_gain_bpb": round(val_gain, 6),
        "n_fit_wins": int(n_fit_w),
        "n_val_wins": int(n_val_w),
        "eval_s": round(time.perf_counter() - t0, 3),
    }
    if rank == 0:
        print(f"[head_temp_cal] {info}", flush=True)
    return info


def calibrate_rendercopy(
    model,
    ctok: M.CopyTikTok,
    dyn_cfg: dict,
    head_fisher: torch.Tensor,
    pointer,
    fit_texts: list,
    val_texts: list,
    seq_len: int,
    seed: int,
    min_gain: float,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Window-sharded OOS calibration of <eos>-safe rendercopy.Bonus on top of (FBT + 3TS + Pointer) logits.
    Fits Bonus (~600 params) on trunk-unseen `fit_texts` and gates on strictly disjoint unseen-repo `val_texts`.
    """
    t0 = time.perf_counter()
    wrap = M._M(model, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=pointer, bonus=None)
    totals_bytes = np.zeros(2, dtype=np.float64)
    all_rc_wins = []
    S = max(1, seq_len // 2)

    for part, texts_p in ((0, fit_texts), (1, val_texts)):
        for d_idx, raw_txt in enumerate(texts_p):
            if not raw_txt:
                continue
            txt = raw_txt[:seq_len * 24] if (smoke_mode and len(raw_txt) > seq_len * 24) else raw_txt
            ids = ctok.encode(txt)
            if len(ids) < 8:
                continue
            offs_list = ctok.token_offsets(txt)
            if not offs_list:
                continue
            spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
            ab = span_bytes(txt, spans)
            if ab <= 0:
                continue
            totals_bytes[part] += float(ab)
            mask = model_output_mask(txt, np.asarray(offs_list, dtype=np.int64), spans)
            prev = 0
            for lo in range(0, len(ids), S):
                hi = min(lo + seq_len, len(ids))
                y = ids[lo:hi]
                idx = np.nonzero(mask[lo + 1:hi])[0]
                idx = idx[idx + lo + 1 >= prev]
                prev = hi
                if len(idx) > 0:
                    all_rc_wins.append((len(y), part, d_idx, lo, y, idx))
                if hi == len(ids):
                    break

    # Shard across ranks by WINDOW sorted longest-first (KNOWN_FAILURES #2)
    all_rc_wins.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))
    my_rc_wins = all_rc_wins[rank::world]

    samples = [[], []]
    totals_nll = torch.zeros(2, dtype=torch.float64, device=device)
    with torch.no_grad():
        for (_, part, _d_idx, _lo, y, idx) in my_rc_wins:
            y_t = torch.as_tensor(y, dtype=torch.long, device=device)
            logits = wrap.logits(y_t[None])[0]
            p, c, f = rendercopy.candidates(y, ctok)
            sel = np.isin(p, idx)
            p, c, f = p[sel], c[sel], f[sel]
            for i in range(0, len(idx), 256):
                z = torch.as_tensor(idx[i:i + 256], dtype=torch.long, device=device)
                lg = logits.index_select(0, z)
                totals_nll[part] += F.cross_entropy(lg, y_t[z + 1], reduction="none").double().sum()
            for i in range(0, len(p), 512):
                z = torch.as_tensor(p[i:i + 512], dtype=torch.long, device=device)
                ck = torch.as_tensor(c[i:i + 512], dtype=torch.long, device=device)
                fk = torch.as_tensor(f[i:i + 512], dtype=torch.float32, device=device)
                lg = logits.index_select(0, z).float()
                g, lse, _lp = rendercopy.enrich(lg, ck, fk)
                tgt = y_t[z + 1, None]
                ll = lg.gather(1, tgt) - lse
                hit = (ck == tgt) & (fk[:, :, 0] != 0)
                samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
            del logits

    def _flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v, dim=0) for v in zip(*rows))

    if use_ddp:
        dist.all_reduce(totals_nll, op=dist.ReduceOp.SUM)
        local_pkg = (_flatten(samples[0]), _flatten(samples[1]))
        all_pkgs = [None] * world
        dist.all_gather_object(all_pkgs, local_pkg)
    else:
        all_pkgs = [(_flatten(samples[0]), _flatten(samples[1]))]

    rc_cfg = {"enabled": False}
    rc_info = {"status": "no_candidates", "cal_s": round(time.perf_counter() - t0, 2)}
    if rank == 0:
        tr_flat = _flatten([pkg[0] for pkg in all_pkgs if pkg is not None and pkg[0] is not None])
        va_flat = _flatten([pkg[1] for pkg in all_pkgs if pkg is not None and pkg[1] is not None])
        ln2 = math.log(2.0)
        val_b = max(1.0, float(totals_bytes[1]))
        base_val_bpb = float(totals_nll[1].item()) / (val_b * ln2)
        if tr_flat is not None and va_flat is not None and len(tr_flat[0]) > 0 and len(va_flat[0]) > 0:
            data = tuple(v.to(device) for v in tr_flat)
            valid = tuple(v.to(device) for v in va_flat)
            torch.manual_seed(int(seed) + 8080)
            net = rendercopy.Bonus().to(device)
            opt_rc = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.005)

            def _cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1))

            n_rc_iters = 20 if smoke_mode else 400
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed) + 8081)
            with torch.enable_grad():
                for _ in range(n_rc_iters):
                    bsz = min(512, len(data[0]))
                    ind = torch.randint(len(data[0]), (bsz,), generator=gen, device=device)
                    loss_rc = _cost(*(v.index_select(0, ind) for v in data)).mean()
                    opt_rc.zero_grad(set_to_none=True)
                    loss_rc.backward()
                    opt_rc.step()

            net.eval()
            with torch.no_grad():
                gain_nats = -sum(
                    _cost(*(v[i:i + 1024] for v in valid)).double().sum().item()
                    for i in range(0, len(valid[0]), 1024)
                )
            val_gain_bpb = gain_nats / (val_b * ln2)
            eff_min_gain = -1.0 if smoke_mode else float(min_gain)
            keep_rc = bool(math.isfinite(val_gain_bpb) and val_gain_bpb >= eff_min_gain)
            if keep_rc:
                rc_cfg = {
                    "enabled": True,
                    "bonus": {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()},
                }
            rc_info = {
                "status": "enabled" if keep_rc else "rejected_below_min_gain",
                "kept": keep_rc,
                "fit_docs": int(len(fit_texts)),
                "val_docs": int(len(val_texts)),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
                "val_base_bpb": round(base_val_bpb, 6),
                "val_gain_bpb": round(val_gain_bpb, 6),
                "val_after_bpb": round(base_val_bpb - (val_gain_bpb if keep_rc else 0.0), 6),
                "min_gain_bpb": float(eff_min_gain),
                "cal_s": round(time.perf_counter() - t0, 2),
            }
        print(f"[rendercopy holdout] {rc_info}", flush=True)
    return rc_cfg, rc_info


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
    """Strictly IN-CLOCK 8-GPU window-sharded calibration of Fused 2TS/3TS Krause-RMS Spherical DynEval (`C=256/512`,
    `gamma_neg=1.0`, bijective escape-conjugate) on unseen `--data/train` singleton repos.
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
        {"name": "2ts_512_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.14, "eta_slow": 0.06, "dec_fast": 0.16, "dec_slow": 0.014, "max_rel_tan": 0.25, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_low", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.22, "eta_slow": 0.09, "dec_fast": 0.18, "dec_slow": 0.015, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.30, "eta_slow": 0.12, "dec_fast": 0.19, "dec_slow": 0.016, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_512_low_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.18, "eta_fast": 0.24, "eta_slow": 0.10, "dec_ultra": 0.54, "dec_fast": 0.18, "dec_slow": 0.015, "max_rel_tan": 0.28, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_512_bal", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.24, "eta_fast": 0.32, "eta_slow": 0.13, "dec_ultra": 0.56, "dec_fast": 0.19, "dec_slow": 0.017, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_512_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.24, "eta_fast": 0.32, "eta_slow": 0.13, "dec_ultra": 0.56, "dec_fast": 0.19, "dec_slow": 0.017, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_256_low", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.0, "eta_fast": 0.22, "eta_slow": 0.09, "dec_fast": 0.11, "dec_slow": 0.009, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
    ]
    if smoke_mode:
        candidates = [candidates[0], candidates[2], candidates[6], candidates[7]]

    n_cand = len(candidates)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    Wh0 = model.lm_head.weight.detach().float()
    min_doc_toks = max(64, int(dyn_chunk))

    doc_bytes_np, my_win_specs, n_all_wins = build_holdout_windows(
        w_helper, holdout_texts, seq_len, min_doc_toks, rank, world, smoke_mode=smoke_mode
    )
    doc_bytes = torch.from_numpy(doc_bytes_np).to(device=device, dtype=torch.float64)
    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)

    cached_windows = []
    with torch.no_grad():
        for (d_idx, sf, win_ids_list, sel_np) in my_win_specs:
            ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            cos_r = rope_cos.index_select(0, pos_r)
            sin_r = rope_sin.index_select(0, pos_r)
            ids_1d = ids_2d.reshape(-1)
            log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
            if bool(model.use_fbt and model.fbt is not None):
                _, h_static = model.hidden_dual(
                    ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                    log_pos=log_pos_r, sink_local=sink_r,
                )
            else:
                h_static = model.hidden(
                    ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                    log_pos=log_pos_r, sink_local=sink_r,
                )
            w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            sel_mask = torch.from_numpy(sel_np).to(device=device, dtype=torch.bool)
            cached_windows.append((d_idx, sf, ids_1d, sel_mask, h_static, w_tgt, w_np, reset_np))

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
        "n_windows": int(n_all_wins),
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
    vocab_sz = int(ctok.vocab_size)
    w_tok_counts = np.zeros(vocab_sz, dtype=np.int64)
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
                cat_arr = np.concatenate(tok_buf)
                w_tok_counts += np.bincount(cat_arr, minlength=vocab_sz)
                f_tok.write(cat_arr.tobytes())
                f_cat.write(np.concatenate(cat_buf).tobytes())
                tok_buf.clear()
                cat_buf.clear()
                buf_toks = 0
        if tok_buf:
            cat_arr = np.concatenate(tok_buf)
            w_tok_counts += np.bincount(cat_arr, minlength=vocab_sz)
            f_tok.write(cat_arr.tobytes())
            f_cat.write(np.concatenate(cat_buf).tobytes())
    return w_id, lens, phs, shs, repo_fbs, w_tok_counts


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
    max_repo_count: int = 8,
):
    """Selects strictly repo- and prompt-disjoint `fit_docs`, `val_docs`, and `train_excl` from `--data/train`."""
    n = len(offs)
    if (k_ptr_fit <= 0 and k_val <= 0) or n < 32:
        return [], [], set()
    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)
    k_tot = max(0, int(k_ptr_fit) + int(k_val))
    max_rc_cap = max(1, int(max_repo_count))
    raw_hold = pick_unseen_holdout_docs(
        offs, meta, prompt_hashes, k_tot, seed, seq_len, max_repo_count=max_rc_cap
    )
    if len(raw_hold) < 4:
        return list(raw_hold), list(raw_hold), set(raw_hold)
    rng_sp = np.random.default_rng((int(seed), 88881))
    shuf = list(raw_hold)
    rng_sp.shuffle(shuf)
    eff_val = min(int(k_val), max(2, len(shuf) // 2))
    val_docs = sorted(int(x) for x in shuf[:eff_val])
    val_repos = {repos[d] for d in val_docs if repos[d]}
    val_phs = {int(prompt_hashes[d]) for d in val_docs}
    fit_cands = [
        int(x) for x in shuf[eff_val:]
        if (not repos[int(x)] or repos[int(x)] not in val_repos)
        and (int(prompt_hashes[int(x)]) not in val_phs)
    ]
    fit_docs = sorted(fit_cands[:max(0, int(k_ptr_fit))]) if int(k_ptr_fit) > 0 else []
    if not fit_docs and int(k_ptr_fit) > 0:
        fit_docs = sorted(int(x) for x in shuf[eff_val:])

    core_hold = set(val_docs) | set(fit_docs)
    hold_repos = {repos[d] for d in core_hold if repos[d] and rc[repos[d]] <= max_rc_cap}
    hold_phs = {int(prompt_hashes[d]) for d in core_hold}
    train_excl = set(core_hold)
    if hold_repos or hold_phs:
        max_extra = max(128, n // 20)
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
    train_dir = args.data if os.path.isfile(os.path.join(args.data, "tokens.bin")) else os.path.join(args.data, "train")
    data_root = os.path.dirname(os.path.abspath(train_dir))
    tok_src_path = M.resolve_tokenizer_path(os.path.join(data_root, "tokenizer.json"), data_root)
    src_toks, src_offs = load_source_tokens(train_dir)
    ready_flag = os.path.join(args.out, "_setup_ready.json")

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        if os.path.exists(ready_flag):
            try:
                os.unlink(ready_flag)
            except OSError:
                pass

        # 1. Start C `pyarrow`/`pigz` streaming metadata scan immediately in background (overlapped with SourceDecoder!)
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)
        src_dec = SourceDecoder(tok_src_path)
        n_cpu_pre = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers_pre = min(64, max(1, n_cpu_pre - 2))
        sub10_doc_indices = None
        non_sub10_set = set()
        fast_sub10_s = 0.0
        if int(getattr(args, "sub10_proxy", 0)) == 1 and len(src_offs) >= 128:
            t_fs0 = time.perf_counter()
            fast_repos_all = extract_fast_repo_keys_parallel(src_toks, src_offs, src_dec, n_workers=n_workers_pre)
            fast_sub10_s = round(time.perf_counter() - t_fs0, 2)
            non_empty_fast = sum(1 for rk in fast_repos_all if rk)
            if non_empty_fast >= int(0.90 * len(src_offs)):
                kept_s10 = [
                    i for i, rk in enumerate(fast_repos_all)
                    if rk and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
                ]
                if len(kept_s10) >= 16:
                    sub10_doc_indices = np.asarray(kept_s10, dtype=np.int64)
                    kept_s10_set = set(kept_s10)
                    non_sub10_set = {i for i in range(len(src_offs)) if i not in kept_s10_set}
            meta_err_s10 = "fast_tokens_fallback"
            if sub10_doc_indices is None:
                raw_m_s10, _, meta_err_s10 = meta_scanner.join()
                if raw_m_s10 is not None:
                    _, repos_s10, _ = raw_m_s10
                    kept_s10 = [
                        i for i, rk in enumerate(repos_s10)
                        if rk and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
                    ]
                    if len(kept_s10) >= 16:
                        sub10_doc_indices = np.asarray(kept_s10, dtype=np.int64)
                        kept_s10_set = set(kept_s10)
                        non_sub10_set = {i for i in range(len(src_offs)) if i not in kept_s10_set}
            if len(src_offs) >= 1000 and sub10_doc_indices is None:
                raise RuntimeError(f"sub10_proxy=1 failed to load canonical 10% subset metadata (err={meta_err_s10})")

        # 2. Fit IsoHomoCopyTikTok BPE across all CPU cores on `--data/train`
        t_tok0 = time.perf_counter()
        pre_hold_src = set(non_sub10_set)
        want_holdout = (
            bool(args.use_pointer)
            or bool(args.dyn_eval)
            or bool(args.use_swa)
            or bool(args.use_rendercopy)
            or bool(args.mem_probe)
            or bool(args.cal_head_temp)
        )
        cand_src_arr = sub10_doc_indices if sub10_doc_indices is not None else np.arange(len(src_offs), dtype=np.int64)
        if want_holdout and max(int(args.holdout_docs), int(args.dyn_holdout_docs)) > 0 and len(cand_src_arr) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            n_pre = min(max(48, int(args.holdout_docs) + 12), len(cand_src_arr) // 8)
            cand_pool = rng_h.choice(cand_src_arr, size=n_pre, replace=False)
            pre_hold_src.update(int(x) for x in cand_pool)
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
        ctok.save(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 9-cat pretag + hashes`
        t_retok0 = time.perf_counter()
        tagger = ToolArgsTokenTagger(ctok)
        n_total = len(src_offs)
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers = min(64, max(1, n_cpu - 2))

        if sub10_doc_indices is not None:
            if 0 < args.max_steps <= 16 and args.seq_len < 8192:
                n_sub_use = min(len(sub10_doc_indices), max(64, args.max_steps * args.batch * 10))
                doc_indices = sub10_doc_indices[:n_sub_use]
            else:
                doc_indices = sub10_doc_indices
            n_use = len(doc_indices)
            cal_mb_s = 0.0
        elif 0 < args.max_steps <= 16 and args.seq_len < 8192:
            n_use = min(n_total, max(96, args.max_steps * args.batch * 10))
            cal_mb_s = 0.0
            doc_indices = (
                np.linspace(0, n_total - 1, n_use, dtype=np.int64)
                if n_use < n_total
                else np.arange(n_total, dtype=np.int64)
            )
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
        tok_counts_all = np.zeros(int(ctok.vocab_size), dtype=np.int64)
        for r in res_p1:
            repo_fb_list.extend(r[4])
            tok_counts_all += r[5]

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
            "fast_sub10_s": fast_sub10_s,
            "workers": int(eff_workers),
            "cal_mb_s_1c": round(cal_mb_s, 2),
        }
        tmp_flag = ready_flag + f".tmp.{os.getpid()}"
        with open(tmp_flag, "w", encoding="utf-8") as f_rf:
            json.dump(ready_info, f_rf)
        os.replace(tmp_flag, ready_flag)
    else:
        src_dec = SourceDecoder(tok_src_path)
        meta_scanner = None
        repo_fb_list = None
        tok_counts_all = None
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
        repo_fb_list, tok_counts_all, meta_scanner, tmp_dir, ready_info,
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
    pre_rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    pre_world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    loader = None
    meta_scanner = None
    _run_ok = False
    device = torch.device("cpu")
    rank, world = pre_rank, pre_world
    try:
        if args.fast_setup:
            # 1-3. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL
            (
                tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
                toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
                repo_fb_list, tok_counts_all, meta_scanner, retok_tmp_dir, retok_stats,
            ) = run_pre_cuda_fused_setup(args, pre_rank, pre_world, t_start_epoch)
            t_tok_fit = float(retok_stats["tok_fit_s"])
            pretag_s = 0.0

            if use_ddp:
                if torch.cuda.is_available():
                    local_rank = int(os.environ["LOCAL_RANK"])
                    torch.cuda.set_device(local_rank)
                    device = torch.device("cuda", local_rank)
                    dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=120))
                else:
                    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=120))
                    device = torch.device("cpu")
                rank, world = dist.get_rank(), dist.get_world_size()
                dist.barrier()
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
        else:
            if use_ddp:
                if torch.cuda.is_available():
                    local_rank = int(os.environ["LOCAL_RANK"])
                    torch.cuda.set_device(local_rank)
                    device = torch.device("cuda", local_rank)
                    dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=120))
                else:
                    dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=120))
                    device = torch.device("cpu")
                rank, world = dist.get_rank(), dist.get_world_size()
            else:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            torch.manual_seed(args.seed)
            if device.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            train_dir = args.data if os.path.isfile(os.path.join(args.data, "tokens.bin")) else os.path.join(args.data, "train")
            data_root = os.path.dirname(os.path.abspath(train_dir))
            tok_src_path = M.resolve_tokenizer_path(os.path.join(data_root, "tokenizer.json"), data_root)
            src_toks, src_offs = load_source_tokens(train_dir)
            src_dec = SourceDecoder(tok_src_path)
            meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None
            pre_hold_src = set()
            want_holdout = (
            bool(args.use_pointer)
            or bool(args.dyn_eval)
            or bool(args.use_swa)
            or bool(args.use_rendercopy)
            or bool(args.mem_probe)
            or bool(args.cal_head_temp)
        )
            if want_holdout and max(int(args.holdout_docs), int(args.dyn_holdout_docs)) > 0 and len(src_offs) >= 128:
                rng_h = np.random.default_rng((args.seed, 9911))
                n_pre = min(max(96, int(args.holdout_docs) + 16), len(src_offs) // 8)
                cand_pool = rng_h.choice(len(src_offs), size=n_pre, replace=False)
                pre_hold_src = set(int(x) for x in cand_pool)
            t_tok0 = time.perf_counter()
            if rank == 0:
                os.makedirs(args.out, exist_ok=True)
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
                ctok.save(os.path.join(args.out, "custom_tok.json"))
            if use_ddp:
                dist.barrier()
            if rank != 0:
                ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
            t_tok_fit = time.perf_counter() - t_tok0
            toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
                src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
            )
            tagger = ToolArgsTokenTagger(ctok)
            cats_mmap, pretag_s = pretag_corpus_parallel(
                toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
            )
            prompt_hashes = sess_hashes = repo_fb_list = tok_counts_all = None

        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        def _build_meta_tuple(raw_m):
            if raw_m is not None and len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                m = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            else:
                m = raw_m
            if repo_fb_list is not None:
                if m is None:
                    m = (np.full(len(offs), -1, dtype=np.int8), list(repo_fb_list), [""] * len(offs))
                else:
                    res_m, repos_m, insts_m = m
                    merged_repos = [repos_m[i] if repos_m[i] else repo_fb_list[i] for i in range(len(offs))]
                    m = (res_m, merged_repos, insts_m)
            return m

        # 4. Join or overlap metadata scan + Within-Repo PPS (pure fraction) + Strictly Repo-Disjoint Holdout Split
        if rank == 0:
            if repo_fb_list is not None:
                raw_meta, meta_s, meta_err = meta_scanner.try_join(max_wait_s=0.10, force_kill=False)
                meta_pending = (meta_err == "running")
            else:
                raw_meta, meta_s, meta_err = meta_scanner.join()
                meta_pending = False
            meta = _build_meta_tuple(raw_meta)
            if prompt_hashes is not None and sess_hashes is not None:
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
            else:
                prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                    toks, offs, tagger, args.stratify_shards, args.seed + 1000
                )
            want_oos_fit = (
                bool(args.use_pointer)
                or bool(args.use_swa)
                or bool(args.use_rendercopy)
                or bool(args.mem_probe)
                or bool(args.cal_head_temp)
            )
            want_val = want_oos_fit or bool(args.dyn_eval) or bool(args.mem_probe)
            if 0 < args.max_steps <= 16:
                k_val_req = min(4, max(2, len(offs) // 32)) if want_val else 0
                k_fit_req = min(6, max(2, len(offs) // 24)) if want_oos_fit else 0
                k_probe_req = min(4, max(2, len(offs) // 32)) if args.mem_probe else 0
            else:
                k_val_req = max(
                    int(args.val_holdout_docs) if want_val else 0,
                    int(args.dyn_holdout_docs) if args.dyn_eval else 0,
                )
                k_fit_req = max(0, int(args.holdout_docs) - k_val_req) if want_oos_fit else 0
                k_probe_req = int(args.train_probe_docs) if args.mem_probe else 0
            k_fit_orig, k_val_orig, k_probe_orig = int(k_fit_req), int(k_val_req), int(k_probe_req)
            max_rc_hold = 2 if int(getattr(args, "sub10_proxy", 0)) == 1 else 8
            n_elig_repos_est = 0
            if meta is not None:
                rc_pre = collections.Counter(r for r in meta[1] if r)
                n_elig_repos_est = sum(1 for r, c in rc_pre.items() if c <= max_rc_hold)
            want_pool2 = (
                meta_pending
                and not (0 < args.max_steps <= 16)
                and (n_elig_repos_est == 0 or n_elig_repos_est >= 2 * max(1, k_fit_orig + k_val_orig))
            )
            pool_mult = 2 if want_pool2 else 1
            oos_fit_pool, val_holdout_pool, holdout_set = split_and_guard_holdout_docs(
                offs, meta, prompt_hashes, k_fit_orig * pool_mult, k_val_orig * pool_mult,
                args.seed, args.seq_len, max_repo_count=max_rc_hold,
            )
            oos_fit_docs = oos_fit_pool[:k_fit_orig]
            val_holdout_docs = val_holdout_pool[:k_val_orig]
            p_inc, repo_ids, sel_stats = compute_selection_plan(
                offs, meta, prompt_hashes, holdout_set,
                T=args.seq_len,
                one_win_per_sess=bool(args.one_win_per_sess),
                golden_part_tile=bool(args.golden_part_tile),
                tier_a_frac=args.tier_a_frac,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
                fix_res0_pps=bool(args.fix_res0_pps),
                datadecide_frac=float(args.datadecide_frac),
                seed=int(args.seed),
            )
            train_probe_docs = (
                pick_in_train_probe_docs(offs, meta, holdout_set, p_inc, k_probe_req, args.seed, args.seq_len)
                if k_probe_req > 0
                else []
            )
            if tok_counts_all is not None:
                train_tok_counts = tok_counts_all.copy()
                for d_h in holdout_set:
                    hlo, hhi = int(offs[d_h, 0]), int(offs[d_h, 1])
                    if hhi > hlo:
                        train_tok_counts -= np.bincount(toks[hlo:hhi], minlength=int(ctok.vocab_size))
                np.maximum(train_tok_counts, 0, out=train_tok_counts)
            else:
                train_tok_counts = np.zeros(int(ctok.vocab_size), dtype=np.int64)
                step_d = max(1, len(offs) // 512)
                for d_i in range(0, len(offs), step_d):
                    if d_i not in holdout_set:
                        slo_c, shi_c = int(offs[d_i, 0]), int(offs[d_i, 1])
                        if shi_c > slo_c:
                            train_tok_counts += np.bincount(toks[slo_c:shi_c], minlength=int(ctok.vocab_size))
            sel_stats["meta_pending_s1"] = bool(meta_pending)
            sel_stats["n_train_probe"] = int(len(train_probe_docs))
            plan_pkg = (
                sess_hashes, shard_of, n_prompts, eff_shards,
                oos_fit_docs, val_holdout_docs, train_probe_docs, sorted(int(x) for x in holdout_set),
                p_inc, repo_ids, train_tok_counts, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending),
            )
        else:
            k_fit_orig = k_val_orig = k_probe_orig = 0
            oos_fit_pool = val_holdout_pool = []
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            sess_hashes, shard_of, n_prompts, eff_shards,
            oos_fit_docs, val_holdout_docs, train_probe_docs, holdout_excl_list,
            p_inc, repo_ids, train_tok_counts, sel_stats, meta_s, meta_err, meta_pending,
        ) = plan_pkg
        holdout_set = set(holdout_excl_list)

        resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)

        def _decode_eval_doc_lists(val_docs_in, fit_docs_in, probe_docs_in):
            vt, ft, pt = [], [], []
            if args.use_pointer or args.dyn_eval or args.use_swa or args.use_rendercopy or args.mem_probe or args.cal_head_temp:
                for d_i in val_docs_in:
                    src_i = int(doc_indices[d_i])
                    slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                    s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                    vt.append(s_txt)
                for d_i in fit_docs_in:
                    src_i = int(doc_indices[d_i])
                    slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                    s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                    ft.append(s_txt)
                for d_i in probe_docs_in:
                    src_i = int(doc_indices[d_i])
                    slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                    s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                    pt.append(s_txt)
            return vt, ft, pt

        val_holdout_texts, oos_fit_texts, train_probe_texts = _decode_eval_doc_lists(
            val_holdout_docs, oos_fit_docs, train_probe_docs
        )

        # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            act_cost = float(args.layers) * (1.0 + float(args.mlp_dim) / 4096.0)
            s3_dbl = (act_cost <= 22.0) if int(args.stage3_double_batch) < 0 else bool(args.stage3_double_batch)
            if T_final <= 32768:
                # Native 32K speedrun stages: 16K x 16 (262K) -> 32K x 8 (262K) [-> 32K x 16 if s3_dbl]
                # Auto-caps Stage 3 at B_local=1 (N=32768/GPU) on >=16L x 3072 trunks to prevent 80GB H100 OOM.
                T1 = max(128, T_final // 2)
                B1 = B_final * 2
                T2 = T_final
                B2 = B_final
                T3 = T_final
                B3 = (B_final * 2) if s3_dbl else B_final
            else:
                T1 = max(128, T_final // 4)
                B1 = B_final * 2
                T2 = max(256, T_final // 2)
                B2 = B_final
                T3 = T_final
                B3 = B_final
            if T3 == T2 and B3 == B2:
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, 2.0),
                ]
            else:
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
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=layer_windows,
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
            holo_period=int(args.holo_period),
            depth_alpha=float(args.depth_alpha),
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
            use_fbt=bool(args.use_fbt),
            use_pointer=bool(args.use_pointer),
        )
        model = M.MHGAU(mcfg).to(device)
        model.reset_parameters(args.seed)
        if args.use_surface_emb:
            spec_ids = list(ctok.special_tokens.values())
            model.surface_rows = lexical.surface_rows(ctok.pb, tagger.canon_lut, spec_ids).to(device)
        _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if args.smem_ce else False

        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()

        emb_wd_mask, head_wd_mask, freq_wd_stats = build_freq_band_wd_masks(
            train_tok_counts, ctok, mode=int(args.freq_wd_mode)
        )

        opt = OZ.ShardedSplitMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            wd_emb=float(args.wd_emb),
            wd_head=float(args.wd_head),
            b2_cd_target=float(args.b2_cd_target),
            muon_b2_cd_target=float(args.muon_b2_cd_target),
            swa_power=float(args.swa_power),
        )
        opt.set_freq_wd_masks(emb_wd_mask, head_wd_mask)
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

        # 12-Category LUTs (`0:tool_dead, 1:sys, 2:user, 3:think_dead, 4:reply, 5:tc_shell, 6:args_synth, 7:args_copy, 8:copy_src, 9:orphan_copy_damp, 10:tool_dead_dup, 11:copy_src_dup`)
        orphan_sc = float(args.orphan_scale)
        ibd_dead = float(args.ibd_dup_dead)
        ibd_src = float(args.ibd_dup_src)
        w_dead_lut_p1 = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_tool, 0.0],
            dtype=torch.float32, device=device,
        )
        w_dead_lut_p2 = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_tool * ibd_dead, 0.0],
            dtype=torch.float32, device=device,
        )
        w_sys_lut = torch.tensor(
            [0.0, args.w_sys, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [0.0, 0.0, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_src_lut_p1 = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0, 0.0, args.w_copy_src],
            dtype=torch.float32, device=device,
        )
        w_src_lut_p2 = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0, 0.0, args.w_copy_src * ibd_src],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_sc, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_sc, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, True, True, True, True, True, True],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        if args.use_suffix_prior:
            from pointer import build_pointer_lexical_tables
            _lex_sp = build_pointer_lexical_tables(ctok.pb, eos_id=ctok.eos_id)
            sp_canon_gpu = _lex_sp["canon_lut"].to(device=device, dtype=torch.long)
            sp_esc_gpu = _lex_sp["escaped_map"][:, 1].to(device=device, dtype=torch.long)
        else:
            sp_canon_gpu = sp_esc_gpu = None
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)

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
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else float(args.anneal_min_dead)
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

        def compute_dropout_mult(t_frac: float, lr_cur_val: float) -> float:
            if lr_cur_val <= 0.0:
                return 0.0
            d_off = float(args.drop_off_frac)
            d_st = float(args.drop_anneal_start)
            if t_frac >= d_off:
                return 0.0
            if t_frac <= d_st or d_off <= d_st + 1e-6:
                return 1.0
            u_d = (t_frac - d_st) / (d_off - d_st)
            return 0.5 * (1.0 + math.cos(math.pi * u_d))

        def run_step(
            batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, in_pass2: bool = True, prof_tag=None,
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

            dup_gate = bool(in_pass2) if bool(args.ibd_pass2_only) else (t_frac_cur >= float(args.dup_sys_start))
            sys_mult = (
                float(args.dup_sys_scale)
                if (bool(args.dup_prompt_mask) and dup_gate)
                else 1.0
            )
            w_dead_cur = w_dead_lut_p2 if dup_gate else w_dead_lut_p1
            w_src_cur = w_src_lut_p2 if dup_gate else w_src_lut_p1
            w_lut_cur = (
                af_dead * w_dead_cur
                + af_cur * (sys_mult * w_sys_lut + w_ctx_lut)
                + af_src * w_src_cur
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )
            w_tot = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf

            use_sp = bool(args.use_suffix_prior) and (sp_canon_gpu is not None) and (t_frac_cur > float(args.suffix_prior_start))
            if use_sp:
                odds = suffix_prior.target_odds(ids, tgt, pos_ids, sp_canon_gpu, sp_esc_gpu)
                a_mask_ce = a_mask + a_mask * odds
            else:
                odds = None
                a_mask_ce = a_mask

            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt)
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                if odds is not None:
                    use_conj = use_conj & ~((a_mask > 0.0) & (odds > 0.0))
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

            drop_mult = compute_dropout_mult(t_frac_cur, lr_cur)
            emb_drop_cur = float(args.emb_dropout) * drop_mult
            head_drop_cur = float(args.head_dropout) * drop_mult

            fbt_active = bool(model.use_fbt and model.fbt is not None) and (t_frac_cur >= float(args.fbt_start))
            if fbt_active:
                seg_lens = (cu[1:] - cu[:-1]).long()
                n_seg = int(seg_lens.numel())
                u_mix = torch.empty(n_seg, dtype=torch.float32, device=device).uniform_(
                    float(args.fbt_prefix_min), float(args.fbt_prefix_max)
                )
                seg_starts = cu[:-1].long()
                seg_cuts = seg_starts + (seg_lens.float() * u_mix).long()
                tok_cuts = torch.repeat_interleave(seg_cuts, seg_lens)
                tok_idx = torch.arange(ids.shape[0], device=device, dtype=torch.long)
                fbt_mask = (tok_idx >= tok_cuts).to(torch.float32)
                if use_direct_leaf:
                    _, h = model.hidden_dual(
                        ids, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local, fbt_mask=fbt_mask,
                        bf16_layer_views=opt.bf16_layer_views,
                        w_ve_all_leaf=opt.w_ve_all_leaf,
                        emb_dropout=emb_drop_cur,
                    )
                else:
                    _, h = model.hidden_dual(
                        ids, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local, fbt_mask=fbt_mask,
                        emb_dropout=emb_drop_cur,
                    )
            else:
                if use_direct_leaf:
                    h = model.hidden(
                        ids, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local,
                        bf16_layer_views=opt.bf16_layer_views,
                        w_ve_all_leaf=opt.w_ve_all_leaf,
                        emb_dropout=emb_drop_cur,
                    )
                else:
                    h = model.hidden(
                        ids, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local,
                        emb_dropout=emb_drop_cur,
                    )
            if do_prof:
                ev1.record()

            h_ce = (
                F.dropout(h, p=head_drop_cur, training=True)
                if head_drop_cur > 1e-6
                else h
            )
            loss_main = CK.FusedDenseBF16CE.apply(
                h_ce, opt.head_act, tgt, w_tot, a_mask_ce,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True,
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
                fbt_active=fbt_active,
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
                toks, cats_mmap, offs, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                orphan_damp_win=args.orphan_damp_win,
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
        opt.set_freq_wd_masks(emb_wd_mask, head_wd_mask)
        opt.zero_grads()

        smoke_probe = 0 < args.max_steps <= 16
        min_probe_toks = 16 if smoke_probe else 128

        def _rebuild_probe_windows(tr_txts, va_txts):
            if args.mem_probe and (len(tr_txts) > 0 or len(va_txts) > 0):
                w_ph = M._M(model, ctok, device, T_final, dyn_cfg={"enabled": False})
                tb, tw, tn = build_holdout_windows(
                    w_ph, tr_txts, T_final, min_probe_toks, rank, world, smoke_mode=smoke_probe
                )
                vb, vw, vn = build_holdout_windows(
                    w_ph, va_txts, T_final, min_probe_toks, rank, world, smoke_mode=smoke_probe
                )
                del w_ph
                return tb, tw, tn, vb, vw, vn
            return None, [], 0, None, [], 0

        tr_p_bytes, tr_p_wins, tr_p_nwins, va_p_bytes, va_p_wins, va_p_nwins = _rebuild_probe_windows(
            train_probe_texts, val_holdout_texts
        )

        def _eval_mem_probe(tag_name: str, sync_weights: bool = False) -> dict:
            if not args.mem_probe or (tr_p_nwins == 0 and va_p_nwins == 0):
                return {}
            t_mp0 = time.perf_counter()
            was_train = model.training
            model.eval()
            if sync_weights:
                opt.sync_fp32_to_model()
            tr_bpb = (
                eval_static_holdout_bpb(model, tr_p_bytes, tr_p_wins, T_final, eot_id, device, use_ddp)
                if tr_p_nwins > 0
                else 0.0
            )
            va_bpb = (
                eval_static_holdout_bpb(model, va_p_bytes, va_p_wins, T_final, eot_id, device, use_ddp)
                if va_p_nwins > 0
                else 0.0
            )
            if was_train:
                model.train()
            dt_mp = time.perf_counter() - t_mp0
            res_mp = {
                "train_res1_bpb": round(float(tr_bpb), 6),
                "val_res1_bpb": round(float(va_bpb), 6),
                "mem_gap_bpb": round(float(va_bpb - tr_bpb), 6),
                "n_tr_wins": int(tr_p_nwins),
                "n_va_wins": int(va_p_nwins),
                "probe_s": round(dt_mp, 3),
            }
            if rank == 0:
                print(
                    f"[mem_probe:{tag_name}] train_res1_bpb={tr_bpb:.5f} val_res1_bpb={va_bpb:.5f} "
                    f"gap={va_bpb - tr_bpb:+.5f} ({dt_mp:.2f}s)",
                    flush=True,
                )
            return res_mp

        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac = stages[0]
        base_bt = float(max(1, cur_T * cur_B))
        cur_batch_mult = 1.0
        loader = StageLoader(
            toks, cats_mmap, offs, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            orphan_damp_win=args.orphan_damp_win,
            start_ep=0, start_frac=0.0,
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
                f"probe12={[int(x) for x in probe_counts.tolist()]} freq_wd={freq_wd_stats} "
                f"stages={[(t, b, e) for (t, b, e) in stages]} sel={sel_stats}",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        if args.use_pointer and args.use_rendercopy:
            post_reserve_s = 54.0
        elif args.use_pointer or args.use_rendercopy:
            post_reserve_s = 44.0
        elif args.dyn_eval:
            post_reserve_s = 24.0
        elif args.use_swa or args.mem_probe or args.cal_head_temp:
            post_reserve_s = 13.0
        else:
            post_reserve_s = 10.0
        eff_raw_budget = max(10.0, raw_budget_s - post_reserve_s) if math.isfinite(raw_budget_s) else raw_budget_s
        if args.target_train_wall > 0.0:
            wall_so_far = time.perf_counter() - t_wall0
            tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(tw_t, src=0)
            wall_so_far = float(tw_t.item())
            budget_s = min(eff_raw_budget, max(30.0, float(args.target_train_wall) - wall_so_far - post_reserve_s))
        else:
            budget_s = eff_raw_budget
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"post_reserve={post_reserve_s:.1f}s train_budget={budget_s:.1f}s surface_emb={bool(args.use_surface_emb)}",
                flush=True,
            )

        # 8. Clocked Training Loop + Cooldown FP32 SWA + Post-Loop SWA/Fold/3TS/Pointer Pipeline
        step = 0
        stage_steps = 0
        loader_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        stage_log = []
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
        elapsed_s = 0.0
        avg_dt = 0.08
        last_sync_step = 0
        last_sync_tot = 0.0
        probe_dt_since_sync = 0.0
        dyn_cfg = {"enabled": False, "lr_head": 0.0}
        dyn_info = {"status": "disabled" if not args.dyn_eval else "pending"}
        mem_probe_log = {}
        did_mid_probe = False
        probe_step_set = {
            int(x.strip()) for x in str(args.probe_steps).split(",")
            if x.strip().isdigit() and int(x.strip()) > 0
        }
        if int(args.probe_eq_step) > 0:
            probe_step_set.add(int(args.probe_eq_step))
        head_fisher = None

        def _poll_and_apply_meta_hotswap(wait_s: float, restart_loader: bool, t_log_s: float):
            nonlocal meta_pending, p_inc, repo_ids, sel_stats, meta_s, meta_err, resampler
            nonlocal oos_fit_docs, val_holdout_docs, train_probe_docs
            nonlocal val_holdout_texts, oos_fit_texts, train_probe_texts
            nonlocal tr_p_bytes, tr_p_wins, tr_p_nwins, va_p_bytes, va_p_wins, va_p_nwins
            nonlocal loader, loader_steps
            if not meta_pending:
                return False
            if rank == 0:
                raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=wait_s, force_kill=False)
                if raw_m2 is not None:
                    meta2 = _build_meta_tuple(raw_m2)
                    res2 = meta2[0]
                    fit_r1 = [d for d in oos_fit_pool if res2[d] == 1]
                    val_r1 = [d for d in val_holdout_pool if res2[d] == 1]
                    oos_fit2 = fit_r1[:k_fit_orig] if len(fit_r1) >= max(4, k_fit_orig // 2) else oos_fit_pool[:k_fit_orig]
                    val_hold2 = val_r1[:k_val_orig] if len(val_r1) >= max(4, k_val_orig // 2) else val_holdout_pool[:k_val_orig]
                    p_inc2, repo_ids2, sel_stats2 = compute_selection_plan(
                        offs, meta2, prompt_hashes, holdout_set,
                        T=args.seq_len,
                        one_win_per_sess=bool(args.one_win_per_sess),
                        golden_part_tile=bool(args.golden_part_tile),
                        tier_a_frac=args.tier_a_frac,
                        repo_alpha=args.repo_alpha,
                        res0_rel=args.res0_rel,
                        dup_rel=args.dup_rel,
                        fix_res0_pps=bool(args.fix_res0_pps),
                        datadecide_frac=float(args.datadecide_frac),
                        seed=int(args.seed),
                    )
                    tr_probe2 = (
                        pick_in_train_probe_docs(offs, meta2, holdout_set, p_inc2, k_probe_orig, args.seed, args.seq_len)
                        if k_probe_orig > 0
                        else []
                    )
                    sel_stats2["meta_hotswapped"] = True
                    sel_stats2["n_train_probe"] = int(len(tr_probe2))
                    sel_stats2["n_val_r1"] = int(sum(1 for d in val_hold2 if res2[d] == 1))
                    sel_stats2["n_fit_r1"] = int(sum(1 for d in oos_fit2 if res2[d] == 1))
                    hs_pkg = (
                        "swapped", p_inc2, repo_ids2, oos_fit2, val_hold2, tr_probe2,
                        sel_stats2, round(meta_s2, 2), meta_err2,
                    )
                elif meta_err2 == "running":
                    hs_pkg = ("running",)
                else:
                    hs_pkg = ("failed", round(meta_s2, 2), meta_err2)
            else:
                hs_pkg = None
            if use_ddp:
                hs_list = [hs_pkg]
                dist.broadcast_object_list(hs_list, src=0)
                hs_pkg = hs_list[0]
            if hs_pkg[0] == "swapped":
                _, p_inc, repo_ids, oos_fit_docs, val_holdout_docs, train_probe_docs, sel_stats, meta_s, meta_err = hs_pkg
                meta_pending = False
                ep_hs, frac_hs = 0, 0.0
                if restart_loader and loader is not None:
                    loader.stop()
                    ep_hs, frac_hs = loader.cursor_state(loader_steps)
                    loader = None
                    loader_steps = 0
                val_holdout_texts, oos_fit_texts, train_probe_texts = _decode_eval_doc_lists(
                    val_holdout_docs, oos_fit_docs, train_probe_docs
                )
                tr_p_bytes, tr_p_wins, tr_p_nwins, va_p_bytes, va_p_wins, va_p_nwins = _rebuild_probe_windows(
                    train_probe_texts, val_holdout_texts
                )
                resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)
                epoch_cache.clear()
                if restart_loader:
                    loader = StageLoader(
                        toks, cats_mmap, offs, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        orphan_damp_win=args.orphan_damp_win,
                        start_ep=ep_hs, start_frac=frac_hs,
                    )
                if rank == 0:
                    print(f"[meta hotswap] t={t_log_s:.2f}s meta_s={meta_s:.1f}s sel={sel_stats}", flush=True)
                return True
            if hs_pkg[0] == "failed":
                meta_pending = False
            return False

        while True:
            step += 1
            stage_steps += 1
            loader_steps += 1
            total_tokens += cur_B * cur_T
            in_pass2_cur = loader.is_pass2_plus(loader_steps - 1)
            batch_cur = first_batch if step == 1 else loader.next(device)
            if step == 1:
                first_batch = None

            clock.start()

            if args.max_steps > 0:
                t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
            else:
                est_tot = last_sync_tot + probe_dt_since_sync + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / max(1.0, budget_s))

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
                wsd_power=float(args.wsd_power),
            )
            ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * ratio

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, in_pass2=in_pass2_cur, prof_tag=prof_tag,
            )

            if args.use_swa:
                smoke_swa = (0 < args.max_steps <= 16) and (step >= max(1, args.max_steps - 1))
                n_swa_tgt = max(1, int(args.swa_count_target))
                next_swa_frac = float(args.swa_start) + (1.0 - float(args.swa_start)) * (opt.swa_count + 0.5) / float(n_swa_tgt)
                if smoke_swa or (opt.swa_count < n_swa_tgt and t_frac_sched >= next_swa_frac):
                    opt.accumulate_swa()

            # Strictly collective-safe mid-training & equal-step memorization probes
            if (not did_mid_probe) and bool(args.mem_probe) and (
                (smoke_probe and step == max(1, args.max_steps // 2))
                or (args.max_steps == 0 and (step % 32 == 0) and last_sync_tot >= 0.50 * budget_s)
            ):
                did_mid_probe = True
                mp_mid = _eval_mem_probe("mid50", sync_weights=True)
                if mp_mid:
                    probe_dt_since_sync += float(mp_mid.get("probe_s", 0.0))
                    mp_mid["step"] = int(step)
                    mp_mid["total_tokens"] = int(total_tokens)
                    mp_mid["elapsed_s"] = round(float(last_sync_tot), 2)
                    mem_probe_log["mid50"] = mp_mid
            if bool(args.mem_probe) and step in probe_step_set:
                mp_eq = _eval_mem_probe(f"step{step}", sync_weights=True)
                if mp_eq:
                    probe_dt_since_sync += float(mp_eq.get("probe_s", 0.0))
                    mp_eq["step"] = int(step)
                    mp_eq["total_tokens"] = int(total_tokens)
                    mp_eq["elapsed_s"] = round(float(last_sync_tot), 2)
                    mem_probe_log[f"step{step}"] = mp_eq

            go = clock.stop()

            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (not go)
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (args.max_steps == 0 and elapsed_s >= max(0.0, budget_s - 24.0))
            )
            if near_boundary:
                if rank == 0:
                    ctrl_t[0] = float(clock.total())
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t.item())
                if step > last_sync_step:
                    pure_step_dt = max(1e-4, new_tot - last_sync_tot - probe_dt_since_sync)
                    avg_dt = max(1e-4, pure_step_dt / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                probe_dt_since_sync = 0.0
                elapsed_s = new_tot
            else:
                elapsed_s = last_sync_tot + probe_dt_since_sync + (step - last_sync_step) * avg_dt

            if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = clock.total()
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                fbt_a = float(model.fbt.fbt_alpha.abs().mean().item()) if (model.use_fbt and model.fbt is not None) else 0.0
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                    f"fbt_a={fbt_a:.4f} gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f},{float(st.get('gnorm_fbt', 0.0)):.2f})",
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
                    ep_next, frac_next = loader.cursor_state(loader_steps)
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
                    loader = None

                    # Hot-swap completed background `AsyncMetadataScanner` plan at stage boundary (`~2ms`)!
                    if meta_pending:
                        _poll_and_apply_meta_hotswap(wait_s=0.25, restart_loader=False, t_log_s=elapsed_s)

                    cur_stage_idx += 1
                    cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    loader_steps = 0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        toks, cats_mmap, offs, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        orphan_damp_win=args.orphan_damp_win,
                        start_ep=ep_next, start_frac=frac_next,
                    )
                    if rank == 0:
                        print(
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                            f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                            flush=True,
                        )
                elif meta_pending and (step % 64 == 0):
                    _poll_and_apply_meta_hotswap(wait_s=0.01, restart_loader=True, t_log_s=elapsed_s)
            elif meta_pending and (step % 64 == 0):
                _poll_and_apply_meta_hotswap(wait_s=0.01, restart_loader=True, t_log_s=elapsed_s)

        if loader is not None:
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

        # Strictly IN-CLOCK Post-Loop Pipeline:
        # Spherical SWA vs Last (OOS) -> Fold Surface Emb -> Fused 3TS Cal (Val) -> OOS-Calibrated Pointer -> OOS RenderCopy
        model.eval()
        smoke_post = 0 < args.max_steps <= 16
        swa_info = {"status": "disabled" if not args.use_swa else "skipped_clock_exhausted", "swa_count": int(opt.swa_count)}
        head_temp_info = {"status": "disabled" if not args.cal_head_temp else "skipped_clock_exhausted"}
        ptr_info = {"status": "disabled"}
        ptr_save_pkg = None
        rc_cfg = {"enabled": False}
        rc_info = {"status": "disabled" if not args.use_rendercopy else "skipped_clock_exhausted"}

        if go:
            clock.start()
            if meta_pending:
                _poll_and_apply_meta_hotswap(wait_s=0.05, restart_loader=False, t_log_s=t_train_done)
            row_nu_final = opt.sync_fp32_to_model()
            if args.mem_probe:
                mp_last = _eval_mem_probe("last", sync_weights=False)
                if mp_last:
                    mp_last["step"] = int(step)
                    mp_last["total_tokens"] = int(total_tokens)
                    mem_probe_log["last"] = mp_last
            swa_eval_texts = oos_fit_texts if len(oos_fit_texts) > 0 else val_holdout_texts
            if args.use_swa:
                row_nu_final, swa_info = select_swa_or_last(
                    model, opt, ctok, swa_eval_texts,
                    seq_len=T_final, dyn_chunk=args.dyn_chunk,
                    device=device, rank=rank, world=world, use_ddp=use_ddp,
                    smoke_mode=smoke_post,
                )
            if getattr(model, "surface_rows", None) is not None:
                model.fold_surface_rows()
            if (
                bool(args.cal_head_temp)
                and not (args.use_pointer or args.use_rendercopy or args.dyn_eval)
                and len(oos_fit_texts) > 0
                and len(val_holdout_texts) > 0
            ):
                head_temp_info = calibrate_static_head_temp(
                    model, ctok, oos_fit_texts, val_holdout_texts,
                    seq_len=T_final, dyn_chunk=int(args.dyn_chunk),
                    min_gain=float(args.head_temp_min_gain),
                    device=device, rank=rank, world=world, use_ddp=use_ddp,
                    smoke_mode=smoke_post,
                )
            elif bool(args.cal_head_temp):
                head_temp_info = {"status": "skipped_non_static_or_empty_holdout"}
            if args.mem_probe:
                swa_sel = swa_info.get("selected")
                ht_acc = bool(head_temp_info.get("applied", False))
                if swa_sel not in (None, "last") or ht_acc:
                    mp_final = _eval_mem_probe("final", sync_weights=False)
                    if mp_final:
                        mp_final["step"] = int(step)
                        mp_final["total_tokens"] = int(total_tokens)
                        mp_final["selected"] = str(swa_sel or "last")
                        mp_final["head_tau"] = float(head_temp_info.get("tau", 1.0)) if ht_acc else 1.0
                        mem_probe_log["final"] = mp_final
                elif "last" in mem_probe_log:
                    mem_probe_log["final"] = dict(mem_probe_log["last"], selected="last", head_tau=1.0)
            head_fisher = build_head_fisher_precond(
                row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
            )
            if args.dyn_eval:
                dyn_cfg, dyn_info = calibrate_dynamic_eval(
                    model, ctok, head_fisher, val_holdout_texts,
                    seq_len=T_final, dyn_chunk=args.dyn_chunk,
                    device=device, rank=rank, world=world, use_ddp=use_ddp,
                    smoke_mode=smoke_post,
                )
                if rank == 0:
                    print(f"[dyn holdout] {dyn_info}", flush=True)
            ptr_head = None
            if args.use_pointer:
                ptr_head, ptr_info = fit_pointer.fit_session_pointer(
                    model=model,
                    ctok=ctok,
                    vocab_bytes=ctok.pb,
                    dyn_cfg=dyn_cfg,
                    head_fisher=head_fisher,
                    fit_texts=oos_fit_texts,
                    val_texts=val_holdout_texts,
                    seq_len=T_final,
                    device=device,
                    rank=rank,
                    world=world,
                    use_ddp=use_ddp,
                    n_steps=int(args.pointer_iters),
                    d_head=int(args.pointer_d_qk),
                    seed=int(args.seed),
                    smoke_mode=smoke_post,
                )
                if ptr_head is not None and rank == 0:
                    ptr_save_pkg = {
                        "config": ptr_head.get_config(),
                        "state_dict": {k: v.detach().cpu() for k, v in ptr_head.state_dict().items()},
                    }
            if args.use_rendercopy and len(oos_fit_texts) > 0 and len(val_holdout_texts) > 0:
                rc_cfg, rc_info = calibrate_rendercopy(
                    model, ctok, dyn_cfg, head_fisher, ptr_head,
                    fit_texts=oos_fit_texts, val_texts=val_holdout_texts,
                    seq_len=T_final, seed=args.seed, min_gain=float(args.rendercopy_min_gain),
                    device=device, rank=rank, world=world, use_ddp=use_ddp,
                    smoke_mode=smoke_post,
                )
            del ptr_head
            clock.stop()
            if device.type == "cuda":
                torch.cuda.synchronize()
            if rank == 0:
                t_train_done = float(clock.total())
        else:
            row_nu_final = opt.sync_fp32_to_model()
            if getattr(model, "surface_rows", None) is not None:
                model.fold_surface_rows()
            head_fisher = build_head_fisher_precond(
                row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
            )
            if args.use_pointer:
                ptr_info = {"status": "skipped_clock_exhausted"}

        # KNOWN_FAILURES #2 & #5: synchronize + barrier + destroy NCCL process group BEFORE rank-0 checkpoint disk I/O
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        _cleanup_retok_dir(retok_tmp_dir, rank)
        retok_tmp_dir = None

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            torch.save(head_fisher.cpu(), os.path.join(args.out, "head_fisher.pt"))
            ptr_path = os.path.join(args.out, "pointer.pt")
            if ptr_save_pkg is not None:
                torch.save(ptr_save_pkg, ptr_path)
            elif os.path.exists(ptr_path):
                try:
                    os.unlink(ptr_path)
                except OSError:
                    pass
            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            pointer_d_in = 2 * int(args.hidden) if bool(args.use_fbt) else int(args.hidden)
            cfg_out = {
                "model": mcfg,
                "tokenizer_path": tok_src_path,
                "dyn_eval": dyn_cfg,
                "pointer_d_in": pointer_d_in,
                "pointer_d_qk": int(args.pointer_d_qk),
                "rendercopy": rc_cfg,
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
                    "surface_emb": bool(args.use_surface_emb),
                    "freq_wd": freq_wd_stats,
                    "conj_stats": conj_stats,
                    "selection": sel_stats,
                    "memorization_probe": mem_probe_log,
                    "swa_holdout": swa_info,
                    "head_temp_calibration": head_temp_info,
                    "dyn_calibration": dyn_info,
                    "pointer_holdout": ptr_info,
                    "rendercopy_calibration": rc_info,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                f"stages={stage_log} mem_probe={mem_probe_log} swa={swa_info} htemp={head_temp_info} dyn_cal={dyn_info} ptr={ptr_info} rc={rc_info}",
                flush=True,
            )
        _run_ok = True
    finally:
        if meta_scanner is not None:
            try:
                meta_scanner.close()
            except Exception:
                pass
        if loader is not None:
            loader.stop()
        if device.type == "cuda":
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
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
