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
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
import fit_pointer as FP
import model as M
import optim_zero1 as OZ
import pointer as PT
import rendercopy as R
import suffix_prior as SP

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


GROUPB_8ARM_SPECS = [
    {"name": "arm0_control",       "it_ant": 0, "it_alpha": 0.00, "sw_tau": 0.00, "lex_beta": 0.00, "swa_start": 0.90},
    {"name": "arm1_B1a_it_ant",    "it_ant": 1, "it_alpha": 0.00, "sw_tau": 0.00, "lex_beta": 0.00, "swa_start": 0.90},
    {"name": "arm2_B1_ant_damp75", "it_ant": 1, "it_alpha": 0.75, "sw_tau": 0.00, "lex_beta": 0.00, "swa_start": 0.90},
    {"name": "arm3_B2_switchout4", "it_ant": 0, "it_alpha": 0.00, "sw_tau": 0.04, "lex_beta": 0.00, "swa_start": 0.90},
    {"name": "arm4_B3_lexpeer4",   "it_ant": 0, "it_alpha": 0.00, "sw_tau": 0.00, "lex_beta": 0.04, "swa_start": 0.90},
    {"name": "arm5_B1_B2_combo",   "it_ant": 1, "it_alpha": 0.75, "sw_tau": 0.04, "lex_beta": 0.00, "swa_start": 0.90},
    {"name": "arm6_B1_B2_B3_std",  "it_ant": 1, "it_alpha": 0.75, "sw_tau": 0.04, "lex_beta": 0.04, "swa_start": 0.90},
    {"name": "arm7_B1_B2_B3_hi",   "it_ant": 1, "it_alpha": 1.00, "sw_tau": 0.07, "lex_beta": 0.06, "swa_start": 0.82},
]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=0.92)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument(
        "--window_schedule",
        type=str,
        default="1024,2048,8192,-1,1024,2048,8192,-1,1024,2048,8192,-1,1024,2048,8192,-1",
    )
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=2560)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--max_micro_toks", type=int, default=32768)
    ap.add_argument("--surf_emb", type=int, default=1)
    ap.add_argument("--wd_emb", type=float, default=0.03)
    ap.add_argument("--drop_p", type=float, default=0.03)
    ap.add_argument("--drop_start", type=float, default=0.36)
    ap.add_argument("--drop_anneal_start", type=float, default=0.70)
    ap.add_argument("--drop_anneal_end", type=float, default=0.78)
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
    ap.add_argument("--stage3_double_batch", type=int, default=0)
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
    ap.add_argument("--tier_a_frac", type=float, default=0.80)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.25)
    ap.add_argument("--dup_rel", type=float, default=0.28)
    ap.add_argument("--meta_timeout_s", type=float, default=270.0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=150.0)
    # 18-Category Transducer-Canonicalized Copy/Hindsight Weights + HomoConj-CE + Sync-Free TF-MTP-{2,3}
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
    ap.add_argument("--synth_prior", type=int, default=0)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Group B Anti-Memorization Axes (B1: IT-AntecedentDamp, B2: SwitchOut-Ctx, B3: LexPeer-CE) + [B][15m-sub10] / [B][60m]
    ap.add_argument("--groupb_screen_8arm", type=int, default=0)
    ap.add_argument("--sub10_only", type=int, default=0)
    ap.add_argument("--sub10_proxy", type=int, default=1)
    ap.add_argument("--screen_train_toks", type=int, default=38000000)
    ap.add_argument("--screen_val_docs", type=int, default=160)
    ap.add_argument("--screen_seen_docs", type=int, default=160)
    ap.add_argument("--curve_tok_step", type=int, default=150000000)
    ap.add_argument("--it_antecedent", type=int, default=1)
    ap.add_argument("--it_damp_alpha", type=float, default=0.65)
    ap.add_argument("--switchout_tau", type=float, default=0.035)
    ap.add_argument("--switchout_anneal_start", type=float, default=0.70)
    ap.add_argument("--switchout_anneal_end", type=float, default=0.85)
    ap.add_argument("--lexpeer_beta", type=float, default=0.035)
    ap.add_argument("--lexpeer_anneal_start", type=float, default=0.85)
    ap.add_argument("--lexpeer_anneal_end", type=float, default=0.95)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Pure-Static Speedrun Defaults (ASSIGNMENTS.md Rule 1)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--dyn_eval", type=int, default=0)
    ap.add_argument("--dyn_holdout_docs", type=int, default=32)
    ap.add_argument("--dyn_chunk", type=int, default=256)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--ema_enable", type=int, default=1)
    ap.add_argument("--ema_start", type=float, default=0.78)
    ap.add_argument("--ema_decay", type=float, default=0.988)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.80)
    ap.add_argument("--swa_tight_start", type=float, default=0.90)
    ap.add_argument("--swa_every", type=int, default=5)
    ap.add_argument("--ptr_enable", type=int, default=0)
    ap.add_argument("--ptr_fit_docs", type=int, default=96)
    ap.add_argument("--ptr_val_docs", type=int, default=64)
    ap.add_argument("--ptr_steps", type=int, default=320)
    ap.add_argument("--ptr_force_save", type=int, default=0)
    ap.add_argument("--rc_enable", type=int, default=0)
    ap.add_argument("--rc_steps", type=int, default=384)
    ap.add_argument("--target_train_wall", type=float, default=785.0)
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
    gz_bin = shutil.which("pigz")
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

stream_it = iter_chunks(path)
first_chunks = []
first_line = bytearray()
for u in stream_it:
    first_chunks.append(u)
    nl = u.find(b"\n")
    if nl >= 0:
        first_line.extend(u[:nl])
        break
    first_line.extend(u)
    if len(first_line) > 262144:
        break

def all_chunks():
    for c0 in first_chunks:
        yield c0
    for c1 in stream_it:
        yield c1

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
    for chunk in all_chunks():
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
    for chunk in all_chunks():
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
        pb_arr = np.empty(len(pb), dtype=object)
        pb_arr[:] = pb
        self.pb_arr = pb_arr
        self.bos_id = spec_s.get("<|begin_of_text|>", M.BOS_ID)
        self.eos_id = spec_s.get("<|end_of_text|>", M.EOS_ID)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]
        self.ws_tok_ids = tuple(sorted({i for i, b in enumerate(pb) if b in (b"/workspace", b"workspace")}))
        # Group D (sr-54/decoder-corpus): exact PyArrow PackedBytes gather for full-session decode_body
        self._packed_table = None
        try:
            import itertools
            import pyarrow as pa
            import pyarrow.compute as pc

            offs_b = np.fromiter(itertools.accumulate(map(len, pb), initial=0), dtype=np.int64)
            self._packed_pa = pa
            self._packed_pc = pc
            self._packed_table = pa.Array.from_buffers(
                pa.large_binary(), len(pb), [None, pa.py_buffer(offs_b), pa.py_buffer(b"".join(pb))]
            )
        except Exception:
            self._packed_table = None

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        if self._packed_table is not None and (hi - lo) >= 64:
            idx = np.ascontiguousarray(toks[lo:hi], dtype=np.uint32)
            pa = self._packed_pa
            keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
            values = self._packed_pc.take(self._packed_table, keys, boundscheck=True)
            _, offsets, data = values.buffers()
            end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
            return str(memoryview(data)[:end], "utf-8", "replace"), has_bos, has_eos
        raw_b = b"".join(self.pb_arr[toks[lo:hi]].tolist())
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


_RE_WS_LOC = re.compile(
    r"(?:located at `/workspace/|\[Current working directory: /workspace/|<uploaded_files>\s*/workspace/)([A-Za-z0-9._-]+)"
)
_RE_WS_ANY = re.compile(r"/workspace/([A-Za-z0-9._-]+)")
_RE_VER_SUFFIX = re.compile(r"^(.+)__[0-9][A-Za-z0-9._-]*$")
_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _dir_to_repo_key(name: str) -> str:
    if not name:
        return ""
    m_v = _RE_VER_SUFFIX.match(name)
    if m_v and "__" in m_v.group(1):
        base = m_v.group(1)
    elif name.count("__") >= 2:
        parts = name.split("__")
        base = f"{parts[0]}__{'__'.join(parts[1:-1])}"
    else:
        base = name
    return base.replace("__", "_", 1).lower()


def is_sub10_repo_key(rk: str) -> bool:
    """Canonical Group B `[B][15m-sub10]` predicate (`ASSIGNMENTS.md:28-30`): `sha1(repo_key)` hex digest ends in `'0'`."""
    return bool(rk) and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")


def _canon_repo_dir(name: str) -> str:
    parts = name.split("__")
    if len(parts) >= 3 and parts[0] and parts[1]:
        return f"{parts[0]}__{parts[1]}"
    return name


def _extract_repo_name_str(s: str) -> str:
    """Zero-gzip exact `repo_key` extractor on decoded session text."""
    if not s:
        return ""
    head = s[:32768]
    m = _RE_WS_LOC.search(head)
    if m:
        return _dir_to_repo_key(m.group(1))
    m2 = _RE_WS_ANY.search(head)
    if m2 and "__" in m2.group(1):
        return _dir_to_repo_key(m2.group(1))
    eot_pos = s.find("<|eot_id|>")
    u0 = (eot_pos + 10) if (0 <= eot_pos < 16384) else 0
    scan = s[u0:u0 + 32768]
    c = collections.Counter()
    for m_p in _RE_REPO_PATH_STR.finditer(scan):
        name = _canon_repo_dir(m_p.group(1).lower())
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return ""
    return _dir_to_repo_key(c.most_common(1)[0][0])


def _match_ws_tokens(arr, ws_ids: tuple) -> np.ndarray:
    if len(ws_ids) == 2:
        return np.nonzero((arr == ws_ids[0]) | (arr == ws_ids[1]))[0]
    if len(ws_ids) == 1:
        return np.nonzero(arr == ws_ids[0])[0]
    return np.nonzero(np.isin(arr, ws_ids))[0]


def extract_exact_repo_key(src_toks, slo: int, shi: int, src_dec: SourceDecoder) -> str:
    """Zero-gzip 100.000% bit-exact `repo_key` extractor directly from `tokens.bin` (`~0.85s` across 48,035 docs)."""
    if shi <= slo:
        return ""
    ws_ids = src_dec.ws_tok_ids
    if not ws_ids:
        snip, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 4096))
        return _extract_repo_name_str(snip)
    mid = min(shi, slo + 8192)
    arr = src_toks[slo:mid]
    best_ws = ""
    for h in _match_ws_tokens(arr, ws_ids):
        snip, _, _ = src_dec.decode_body(src_toks, slo + max(0, int(h) - 8), min(shi, slo + int(h) + 16))
        m = _RE_WS_LOC.search(snip)
        if m:
            return _dir_to_repo_key(m.group(1))
        if not best_ws:
            m2 = _RE_WS_ANY.search(snip)
            if m2 and "__" in m2.group(1):
                best_ws = m2.group(1)
    if shi > mid:
        arr2 = src_toks[mid:shi]
        for h in _match_ws_tokens(arr2, ws_ids):
            snip, _, _ = src_dec.decode_body(src_toks, mid + max(0, int(h) - 8), min(shi, mid + int(h) + 16))
            m = _RE_WS_LOC.search(snip)
            if m:
                return _dir_to_repo_key(m.group(1))
            if not best_ws:
                m2 = _RE_WS_ANY.search(snip)
                if m2 and "__" in m2.group(1):
                    best_ws = m2.group(1)
    if best_ws:
        return _dir_to_repo_key(best_ws)
    snip0, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 3072))
    return _extract_repo_name_str(snip0)


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    """Zero-gzip repository fingerprint strictly after the shared system header."""
    if user_start <= 0:
        eot_pos = s.find("<|eot_id|>")
        if 0 <= eot_pos < 16384:
            user_start = eot_pos + 10
    scan = s[user_start:user_start + 32768] if user_start > 0 else s[:32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = _canon_repo_dir(m.group(1).lower())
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
    use_native_np = getattr(ctok._enc, "encode_to_numpy", None) is not None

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
                if use_native_np:
                    with ThreadPoolExecutor(max_workers=threads_per_rank) as cal_pool:
                        list(cal_pool.map(ctok.encode_np, cal_texts))
                else:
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
        except Exception as exc:
            traceback.print_exc()
            meta = ["__ERR__", repr(exc), 0.0]
    else:
        meta = [None, 0, 0.0]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[0] == "__ERR__":
        raise RuntimeError(f"Rank-0 retokenize setup failed: {meta[1]}")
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

    enc_pool = ThreadPoolExecutor(max_workers=threads_per_rank) if use_native_np else None
    try:
        with open(shard_path, "wb") as f_sh:
            for i0 in range(0, len(my_docs), bs_enc):
                batch_idx = my_docs[i0:i0 + bs_enc]
                texts = []
                flags = []
                for idx in batch_idx:
                    s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                    texts.append(s)
                    flags.append((hb, he))
                if enc_pool is not None:
                    enc_list = list(enc_pool.map(ctok.encode_np, texts))
                else:
                    enc_list = ctok.encode_batch(texts, num_threads=threads_per_rank)
                parts = []
                for ids, (hb, he) in zip(enc_list, flags):
                    n_ids = len(ids)
                    n_i = n_ids + int(hb) + int(he)
                    arr = np.empty(n_i, dtype=np.uint16)
                    pos = 0
                    if hb:
                        arr[0] = bos_id
                        pos = 1
                    if n_ids > 0:
                        arr[pos:pos + n_ids] = ids
                        pos += n_ids
                    if he:
                        arr[pos] = eos_id
                    parts.append(arr)
                    my_lens.append(n_i)
                if parts:
                    f_sh.write(np.concatenate(parts).tobytes())
    finally:
        if enc_pool is not None:
            enc_pool.shutdown(wait=True)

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

        # Collision-free transducer-canonicalized prequential split (6 vs 7)
        # + 18-category (`0..17`) Axis B1 encoding:
        #   - `8, 12, 13`: causal First + Nearest antecedent `copy_src` (`k_intra == 1, 2, >=3`)
        #   - `10, 11`: uncopied `tool_dead` (`cat=0`) at `k_intra == 2, >=3`
        #   - `14, 15, 16`: spurious hindsight `copy_src` from `tool_dead` (`k_intra == 1, 2, >=3`)
        #   - `17`: spurious hindsight `copy_src` from `think_dead` (`cat=3`)
        ids64 = np.asarray(ids_no_eos, dtype=np.int64) if n_ids >= 2 else None
        canon_ids = self.canon_lut[ids64] if ids64 is not None else None

        # Vectorized intra-session canonical 8-gram occurrence rank `k_bin in {0, 1, 2}` (`k = 1, 2, >=3`)
        k_bin = np.zeros(n_ids, dtype=np.uint8)
        if n_ids >= 8 and canon_ids is not None:
            cu64 = canon_ids.astype(np.uint64)
            h8 = (
                cu64[:-7] * np.uint64(0x9E3779B97F4A7C15)
                ^ cu64[1:-6] * np.uint64(0xBF58476D1CE4E5B9)
                ^ cu64[2:-5] * np.uint64(0x94D049BB133111EB)
                ^ cu64[3:-4] * np.uint64(0xD6E8FEB86659FD93)
                ^ cu64[4:-3] * np.uint64(0xA5A3564E27F8865B)
                ^ cu64[5:-2] * np.uint64(0x880355F21E6D1965)
                ^ cu64[6:-1] * np.uint64(0xC2B2AE3D27D4EB4F)
                ^ cu64[7:] * np.uint64(0x27D4EB2F165667C5)
            )
            m8 = len(h8)
            order8 = np.argsort(h8, kind="mergesort")
            hs8 = h8[order8]
            ne8 = np.empty(m8, dtype=bool)
            ne8[0] = True
            if m8 > 1:
                ne8[1:] = hs8[1:] != hs8[:-1]
            idx8 = np.arange(m8, dtype=np.int64)
            grp8 = np.maximum.accumulate(np.where(ne8, idx8, 0))
            occ0 = idx8 - grp8
            k_bin[order8 + 7] = np.minimum(occ0, 2).astype(np.uint8)

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        old_src_mask = np.zeros(n_ids, dtype=bool)
        it_src_mask = np.zeros(n_ids, dtype=bool)
        if len(arg_pos) > 0 and n_ids >= 2 and canon_ids is not None:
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
            if len(q_c) > 0:
                valid_old = (q_c < last_i_arg[u_c]) & rare_u[u_c]
                vq_old = q_c[valid_old]
                old_src_mask[vq_old] = True
                old_src_mask[vq_old + 1] = True

                # Axis B1a: Strictly causal First + Nearest antecedent in `<tool_response>`/`<think>` (`base in {0, 3}`)
                cat_pre = full_cat[:n_ids]
                in_src_role = ((cat_pre[q_c] == 0) | (cat_pre[q_c] == 3)) | (
                    (cat_pre[q_c + 1] == 0) | (cat_pre[q_c + 1] == 3)
                )
                cand_m = valid_old & in_src_role
                if np.any(cand_m):
                    qc_cand = q_c[cand_m]
                    uc_cand = u_c[cand_m]
                    first_src_q = np.full(U, n_ids + 1, dtype=np.int64)
                    np.minimum.at(first_src_q, uc_cand, qc_cand)
                    copy_rare_m = is_copy & rare_u[inv_arg]
                    if np.any(copy_rare_m):
                        u_qr = inv_arg[copy_rare_m]
                        i_qr = i_arg[copy_rare_m]
                        f_picks = first_src_q[u_qr]
                        f_ok = f_picks < i_qr
                        if np.any(f_ok):
                            qf = f_picks[f_ok]
                            it_src_mask[qf] = True
                            it_src_mask[qf + 1] = True

                        cand_packed = np.sort((uc_cand.astype(np.int64) << 32) | qc_cand.astype(np.int64))
                        qry_packed = (u_qr.astype(np.int64) << 32) | i_qr.astype(np.int64)
                        near_idx = np.searchsorted(cand_packed, qry_packed, side="left") - 1
                        near_ok = near_idx >= 0
                        if np.any(near_ok):
                            matched = cand_packed[np.maximum(near_idx, 0)]
                            same_u = near_ok & ((matched >> 32) == u_qr)
                            if np.any(same_u):
                                qn = matched[same_u] & 0xFFFFFFFF
                                it_src_mask[qn] = True
                                it_src_mask[qn + 1] = True

        cat_slice = full_cat[:n_ids]
        is_td = cat_slice == 0
        is_th = cat_slice == 3
        # Uncopied tool_dead (`0, 10, 11`)
        td_plain = is_td & (~old_src_mask)
        cat_slice[td_plain & (k_bin == 1)] = 10
        cat_slice[td_plain & (k_bin == 2)] = 11
        # Causal First+Nearest copy_src (`8, 12, 13`)
        it_td = is_td & it_src_mask
        cat_slice[it_td & (k_bin == 0)] = 8
        cat_slice[it_td & (k_bin == 1)] = 12
        cat_slice[it_td & (k_bin == 2)] = 13
        cat_slice[is_th & it_src_mask] = 8
        # Spurious hindsight copy_src (`14, 15, 16` from tool_dead; `17` from think_dead)
        spur_td = is_td & old_src_mask & (~it_src_mask)
        cat_slice[spur_td & (k_bin == 0)] = 14
        cat_slice[spur_td & (k_bin == 1)] = 15
        cat_slice[spur_td & (k_bin == 2)] = 16
        cat_slice[is_th & old_src_mask & (~it_src_mask)] = 17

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
    collapse9 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 7, 0, 0, 8, 8, 8, 8, 8, 8], dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            raw_c = np.minimum(cats_mmap[slo:shi], 17)
            counts += np.bincount(collapse9[raw_c], minlength=9)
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
        res_m, repos, _ = meta
        rc = collections.Counter(r for r in repos if r)
        has_r = bool(np.any(res_m >= 0)) and (0.05 < float(np.mean(res_m[res_m >= 0] == 1)) < 0.95)
        if has_r:
            rng_r = np.random.default_rng((seed, 271829))
            s_r1 = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l and int(res_m[i]) == 1]
            s_r0 = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l and int(res_m[i]) != 1]
            rng_r.shuffle(s_r1)
            rng_r.shuffle(s_r0)
            singletons = (s_r1 + s_r0)[:k_holdout] if len(s_r1) >= k_holdout else (s_r1 + s_r0)
        else:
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

    res_factor = np.ones(N, dtype=np.float64)
    if use_res:
        res_factor[res_arr == 0] = float(res0_rel)
    dup_factor = np.ones(N, dtype=np.float64)
    if use_inst:
        dup_factor[~is_prim] = float(dup_rel)
    res_factor[is_hold] = 0.0
    dup_factor[is_hold] = 0.0

    repo_dup_num = np.bincount(repo_ids, weights=eff_L_train * dup_factor, minlength=n_repos)
    mean_dup = repo_dup_num / np.maximum(repo_toks, 1.0)
    score = repo_w[repo_ids] * res_factor * (dup_factor / np.maximum(mean_dup[repo_ids], 1e-6))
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
    visit_counts: np.ndarray = None,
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
            v_cnt = int(visit_counts[s_idx]) if visit_counts is not None else int(epoch)
            if visit_counts is not None:
                visit_counts[s_idx] = v_cnt + 1
            if n_win <= 2:
                w = (hv + v_cnt) % n_win
            elif n_win == 3:
                w = (0, 2, 1)[(hv + v_cnt) % 3]
            else:
                k_ep = v_cnt % n_win
                n_even = (n_win + 1) // 2
                d_ep = (2 * k_ep) if (k_ep < n_even) else (2 * (k_ep - n_even) + 1)
                w = (hv + d_ep) % n_win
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
    visit_counts: np.ndarray = None,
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
                visit_counts=visit_counts,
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
                        visit_counts=visit_counts,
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
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` across full segments (`cat_in` + `cat=9` orphan damp)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if s_idx >= 0:
            cats[pos:pos + L] = cats_mmap[a_lo:a_hi]
            if sf < L:
                elig_tgt[pos + sf:pos + L] = True
                if orphan_damp and sf > 0 and orphan_prefix > sf:
                    damp_end = min(L - sf, orphan_prefix - sf)
                    if damp_end > 0:
                        pre = cats[pos + sf:pos + sf + damp_end]
                        pre[pre == 7] = 9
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
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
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
                "val": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "cat_in": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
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
            self._thr.join(timeout=5.0)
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
                sl["cat_in"].numpy()[:] = cats_2d.reshape(-1)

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
                sl["cat_in"].to(device, non_blocking=True),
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
            sl["cat_in"].clone(),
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


def verify_dyn_causality(
    model, ctok: M.CopyTikTok, device: torch.device, seq_len: int, dyn_cfg: dict, head_fisher, pointer=None
) -> float:
    """Runs exact prefix-perturbation causality check (`nanotb.bpb.causal_check` logic, including `<eos>` multi-doc boundary,
    `<tool_response>`/`<tool_call>` spans for `MultiScaleSessionPointer` + `RenderCopyV2`, and non-chunk-aligned `cut`).
    """
    c_sz = max(64, int(dyn_cfg.get("chunk", 128)))
    T_chk = min(int(seq_len), max(c_sz * 4 + 73, 640))
    if T_chk < 32:
        return 0.0
    w_wrap = M._M(model, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=head_fisher)
    w_wrap.pointer = pointer
    g = torch.Generator().manual_seed(4242)
    V = int(model.c["vocab"])
    x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    st = getattr(ctok, "special_tokens", {})
    tr_s = st.get("<tool_response>", -1)
    tr_e = st.get("</tool_response>", -1)
    tc_s = st.get("<tool_call>", -1)
    tc_e = st.get("</tool_call>", -1)
    cut = T_chk // 2 + 17
    if T_chk >= 96 and tr_s >= 0 and tr_e >= 0 and tc_s >= 0 and tc_e >= 0:
        x[0, 6] = tr_s
        x[0, max(12, T_chk // 6)] = tr_e
        x[0, T_chk // 3] = int(model.c["eos_id"])
        p_tr2 = T_chk // 3 + 4
        p_te2 = min(cut - 8, T_chk // 3 + 14)
        if p_te2 > p_tr2 + 2:
            x[0, p_tr2] = tr_s
            x[0, p_te2] = tr_e
            x[0, p_te2 + 2] = tc_s
    elif T_chk > 96:
        x[0, T_chk // 3] = int(model.c["eos_id"])
    y = x.clone()
    y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)
    if tc_e >= 0 and cut + 4 < T_chk:
        y[0, cut + 2] = tc_e
    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    diff = float((lx - ly).abs().max().item())
    return diff


def _decode_docs_from_toks(ctok: M.CopyTikTok, toks: np.ndarray, offs: np.ndarray, doc_ids) -> list:
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    out = []
    for d_i in doc_ids:
        slo, shi = int(offs[int(d_i), 0]), int(offs[int(d_i), 1])
        if shi > slo and int(toks[slo]) == bos_id:
            slo += 1
        if shi > slo and int(toks[shi - 1]) == eos_id:
            shi -= 1
        out.append(ctok.decode(toks[slo:shi].tolist()) if shi > slo else "")
    return out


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
    """Strictly IN-CLOCK 8-GPU parallel calibration of Fused Triton 2TS Spherical Head + Zero-Stale-KV
    `Last-SwiGLU (W_down)` dynamic evaluation on unseen `--data/train` singleton repos.
    Caches `(x_mid, act_mlp, h_static)` once per window -> 0 trunk recompute, 0 autograd, ~2.0s wall across 8xH100.
    """
    t0 = time.perf_counter()
    eff_chunk = min(int(dyn_chunk), max(64, int(seq_len) // 3)) if smoke_mode else max(64, int(dyn_chunk))
    static_cfg = {
        "name": "static",
        "enabled": False,
        "head_mode": "sph_multits",
        "chunk": eff_chunk,
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "eta_mlp": 0.0,
        "gamma_conj": 0.0,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
        "lr_head": 0.0,
    }
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return static_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    mlp_chunk = eff_chunk if smoke_mode else max(eff_chunk, 512)
    candidates = [
        static_cfg,
        {"name": "mlp_256_low", "enabled": True, "head_mode": "sph_multits", "chunk": eff_chunk, "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0, "eta_mlp": 0.08, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.24, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "mlp_256_mid", "enabled": True, "head_mode": "sph_multits", "chunk": eff_chunk, "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0, "eta_mlp": 0.14, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.26, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_256_low", "enabled": True, "head_mode": "sph_multits", "chunk": eff_chunk, "eta_ultra": 0.0, "eta_fast": 0.24, "eta_slow": 0.09, "eta_mlp": 0.0, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.25, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_xxlow", "enabled": True, "head_mode": "sph_multits", "chunk": mlp_chunk, "eta_ultra": 0.0, "eta_fast": 0.14, "eta_slow": 0.06, "eta_mlp": 0.035, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.20, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": mlp_chunk, "eta_ultra": 0.0, "eta_fast": 0.20, "eta_slow": 0.08, "eta_mlp": 0.0, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.23, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_low", "enabled": True, "head_mode": "sph_multits", "chunk": mlp_chunk, "eta_ultra": 0.0, "eta_fast": 0.30, "eta_slow": 0.12, "eta_mlp": 0.0, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.26, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_mid", "enabled": True, "head_mode": "sph_multits", "chunk": mlp_chunk, "eta_ultra": 0.0, "eta_fast": 0.38, "eta_slow": 0.15, "eta_mlp": 0.0, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_mlp_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": mlp_chunk, "eta_ultra": 0.0, "eta_fast": 0.20, "eta_slow": 0.08, "eta_mlp": 0.05, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.24, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_mlp_low", "enabled": True, "head_mode": "sph_multits", "chunk": mlp_chunk, "eta_ultra": 0.0, "eta_fast": 0.28, "eta_slow": 0.11, "eta_mlp": 0.09, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.27, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_mlp_mid", "enabled": True, "head_mode": "sph_multits", "chunk": mlp_chunk, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.14, "eta_mlp": 0.14, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.29, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
    ]
    if smoke_mode:
        candidates = [candidates[0], candidates[1], candidates[6], candidates[9]]

    n_cand = len(candidates)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    Wh0 = model.lm_head.weight.detach().float()
    has_last_mlp = len(model.layers) > 0 and model.layers[-1].mlp_dim > 0
    if has_last_mlp:
        blk_last = model.layers[-1]
        W_down0 = blk_last.w_down.weight.detach().float()
        post_mlp_ln = blk_last.post_mlp_layernorm.detach().float()
        final_ln = model.norm.detach().float()
        mlp_eps = float(blk_last.eps)
    else:
        W_down0 = post_mlp_ln = final_ln = None
        mlp_eps = 1e-6
    min_doc_toks = max(64, eff_chunk)

    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)

    doc_order = sorted(range(n_docs), key=lambda i: -len(holdout_texts[i] or ""))
    my_docs = doc_order[rank::world]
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
            if not offs_list:
                continue
            if len(ids_list) > seq_len * 3:
                ids_list = ids_list[:seq_len * 3]
                offs_list = offs_list[:seq_len * 3]
                text = text[:offs_list[-1][1]]
            asst_sp = assistant_spans(text)
            tc_sp = tool_call_spans(text, asst_sp)
            a_spans = tool_args_spans(text, tc_sp)
            a_bytes = span_bytes(text, a_spans)
            if a_bytes <= 0:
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
                    if has_last_mlp:
                        xm_w, act_w, _ = model.hidden_pre_last_mlp(
                            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                            log_pos=log_pos_r, sink_local=sink_r,
                        )
                        dt_w = xm_w.dtype
                        o_f = M._mm_ieee_f32(act_w, W_down0.t())
                        rstd_o = torch.rsqrt(o_f.square().mean(dim=-1, keepdim=True) + mlp_eps)
                        x_f = xm_w.float() + o_f * rstd_o * post_mlp_ln.view(1, -1)
                        rstd_f = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + mlp_eps)
                        h_static = (x_f * rstd_f * final_ln.view(1, -1)).to(dt_w)
                    else:
                        xm_w = act_w = None
                        h_static = model.hidden(
                            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                            log_pos=log_pos_r, sink_local=sink_r,
                        )
                    w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
                    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                    sel_mask = torch.from_numpy(win_mask_np[sf:len(win_ids_list)]).to(device=device, dtype=torch.bool)
                    cached_windows.append((d_idx, sf, ids_1d, sel_mask, h_static, xm_w, act_w, w_tgt, w_np, reset_np))
                if hi == n_tok:
                    break
                prev = hi
                lo += S

        for c_idx, c_cfg in enumerate(candidates):
            use_c_mlp = has_last_mlp and float(c_cfg.get("eta_mlp", 0.0)) > 0.0
            for (d_idx, sf, ids_1d, sel_mask, h_static, xm_w, act_w, w_tgt, w_np, reset_np) in cached_windows:
                logits = M.dyn_logits_from_h_static(
                    Wh0, None if use_c_mlp else h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, c_cfg,
                    bij_lut=w_helper._bij_lut,
                    x_mid=xm_w if use_c_mlp else None,
                    act_mlp=act_w if use_c_mlp else None,
                    W_down0=W_down0 if use_c_mlp else None,
                    post_mlp_ln=post_mlp_ln if use_c_mlp else None,
                    final_ln=final_ln if use_c_mlp else None,
                    eps=mlp_eps,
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

    eligible = []
    for c_idx in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_idx]
        wins = float(np.mean(per_doc_bpb[c_idx] < per_doc_bpb[0] - 1e-6))
        if gain >= 0.00014 and wins >= 0.56:
            eligible.append((gain, wins, c_idx))
    eligible.sort(reverse=True)

    if smoke_mode:
        cau_smoke = max(
            verify_dyn_causality(model, ctok, device, seq_len, cand_s, head_fisher)
            for cand_s in candidates[1:]
        )
    else:
        cau_smoke = 0.0

    best_idx = 0
    best_gain = 0.0
    best_win_rate = 0.0
    chosen = static_cfg
    cau_diff = cau_smoke
    status = "kept_static"
    for gain, wins, c_idx in eligible:
        cand_try = dict(candidates[c_idx])
        shrink = 0.94
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "eta_mlp", "lr_head"):
            if k_lr in cand_try and float(cand_try[k_lr]) > 0.0:
                cand_try[k_lr] = round(float(cand_try[k_lr]) * shrink, 6)
        c_loc = verify_dyn_causality(model, ctok, device, seq_len, cand_try, head_fisher)
        if use_ddp:
            ct_m = torch.tensor([c_loc], dtype=torch.float64, device=device)
            dist.all_reduce(ct_m, op=dist.ReduceOp.MAX)
            c_try = float(ct_m.item())
        else:
            c_try = float(c_loc)
        cau_diff = max(cau_smoke, c_try)
        if math.isfinite(cau_diff) and cau_diff <= 1e-4:
            best_idx = c_idx
            best_gain = gain
            best_win_rate = wins
            chosen = cand_try
            status = f"enabled:{chosen.get('name', best_idx)}"
            break
        status = f"rejected_causality:{cau_diff:.3e}"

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


def _rc_delta_nll(net: R.Bonus, f_en: torch.Tensor, lp_c: torch.Tensor, hit_k: torch.Tensor) -> torch.Tensor:
    """Exact `nll_after - nll_before` across full `V`-vocab when `R.apply_bonus` updates distinct `c[q, good]` logits."""
    b = net(f_en)
    b_z = b.masked_fill(f_en[:, :, 0] == 0, -float("inf"))
    z0 = torch.zeros((b.shape[0], 1), dtype=b.dtype, device=b.device)
    new_logz = torch.logsumexp(torch.cat([z0, b_z], dim=1), dim=1)
    hk_safe = hit_k.clamp(min=0)[:, None]
    b_hit = b.gather(1, hk_safe).squeeze(1)
    lp_hit = lp_c.gather(1, hk_safe).squeeze(1)
    gain_hit = torch.where(hit_k >= 0, torch.logaddexp(lp_hit, b_hit) - lp_hit, torch.zeros_like(new_logz))
    return new_logz - gain_hit


def calibrate_rendercopy(
    model,
    ctok: M.CopyTikTok,
    head_fisher: torch.Tensor,
    dyn_cfg: dict,
    ptr_mod,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    n_steps: int = 384,
    seed: int = 0,
    smoke_mode: bool = False,
):
    """Strictly IN-CLOCK 8-GPU calibration of `<eos>`-isolated `RenderCopyV2` (`R.Bonus`, 577 params)
    directly on top of out-of-sample `(dyn_cfg + ptr_mod)` logits, gated on disjoint unseen-repo `rc_val` trajectories
    and full-stack causality (`verify_dyn_causality(..., pointer=ptr_mod)`).
    """
    t0 = time.perf_counter()
    base_cfg = {k: v for k, v in (dyn_cfg or {}).items() if k != "bonus"}
    n_docs = len(holdout_texts)
    if n_docs < 2:
        return base_cfg, {"status": "too_few_docs", "cal_s": 0.0}

    w_eval = M._M(model, ctok, device, seq_len, dyn_cfg=base_cfg, head_fisher=head_fisher)
    w_eval.pointer = ptr_mod
    w_eval.bonus = None

    doc_order = sorted(range(n_docs), key=lambda i: -len(holdout_texts[i] or ""))
    my_docs = doc_order[rank::world]

    fit_f, fit_lp, fit_h, fit_arg = [], [], [], []
    val_f, val_lp, val_h, val_arg = [], [], [], []
    fit_arg_bytes = 0.0
    val_arg_bytes = 0.0

    with torch.no_grad():
        for d_idx in my_docs:
            text = holdout_texts[d_idx]
            if not text:
                continue
            if smoke_mode and len(text) > seq_len * 24:
                text = text[:seq_len * 24]
            ids_list = w_eval.tokenize(text)
            if len(ids_list) < 16:
                continue
            offs_list = w_eval.token_offsets(text)
            if not offs_list:
                continue
            if len(ids_list) > seq_len * 3:
                ids_list = ids_list[:seq_len * 3]
                offs_list = offs_list[:seq_len * 3]
                text = text[:offs_list[-1][1]]
            asst_sp = assistant_spans(text)
            tc_sp = tool_call_spans(text, asst_sp)
            a_spans = tool_args_spans(text, tc_sp)
            a_bytes = span_bytes(text, a_spans)
            if a_bytes <= 0:
                continue
            offs_np = np.asarray(offs_list, dtype=np.int64)
            a_mask = model_output_mask(text, offs_np, a_spans)

            is_val = ((d_idx % 4) == (n_docs - 1) % 4) if n_docs >= 4 else (d_idx == n_docs - 1)
            if is_val:
                val_arg_bytes += float(a_bytes)
            else:
                fit_arg_bytes += float(a_bytes)

            S = max(1, seq_len // 2)
            lo, prev = 0, 0
            n_tok = len(ids_list)
            while lo < n_tok:
                hi = min(lo + seq_len, n_tok)
                sf = max(1, prev - lo)
                win_ids = ids_list[lo:hi]
                win_mask = a_mask[lo:hi]
                T_w = len(win_ids)
                if T_w > sf and bool(win_mask[sf:].any()):
                    pos, cc, ff = R.candidates(win_ids, ctok)
                    if len(pos) > 0:
                        keep_q = (pos >= (sf - 1)) & (pos < (T_w - 1))
                        if np.any(keep_q):
                            ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
                            logits_w = w_eval.logits(ids_2d)[0]
                            pos_q = pos[keep_q]
                            cc_q = cc[keep_q]
                            ff_q = ff[keep_q]
                            tgt_q = np.asarray(win_ids, dtype=np.int64)[pos_q + 1]
                            is_arg_q = np.asarray(win_mask[pos_q + 1], dtype=np.bool_)

                            z_t = torch.as_tensor(pos_q, dtype=torch.long, device=device)
                            c_t = torch.as_tensor(cc_q, dtype=torch.long, device=device)
                            f_t = torch.as_tensor(ff_q, dtype=torch.float32, device=device)
                            tgt_t = torch.as_tensor(tgt_q, dtype=torch.long, device=device)
                            rows = logits_w.index_select(0, z_t)
                            f_en, _, lp_c = R.enrich(rows, c_t, f_t)
                            good_t = f_t[:, :, 0] != 0
                            match_t = (c_t == tgt_t[:, None]) & good_t
                            has_hit = match_t.any(dim=1)
                            hit_t = torch.where(has_hit, match_t.int().argmax(dim=1), torch.full_like(tgt_t, -1))

                            f_np = f_en.cpu().numpy()
                            lp_np = lp_c.cpu().numpy()
                            h_np = hit_t.cpu().numpy()
                            if is_val:
                                val_f.append(f_np)
                                val_lp.append(lp_np)
                                val_h.append(h_np)
                                val_arg.append(is_arg_q)
                            else:
                                fit_f.append(f_np)
                                fit_lp.append(lp_np)
                                fit_h.append(h_np)
                                fit_arg.append(is_arg_q)
                if hi == n_tok:
                    break
                prev = hi
                lo += S

    loc_pkg = (
        np.concatenate(fit_f, axis=0) if fit_f else np.zeros((0, R.K, R.NF + 2), np.float32),
        np.concatenate(fit_lp, axis=0) if fit_lp else np.zeros((0, R.K), np.float32),
        np.concatenate(fit_h, axis=0) if fit_h else np.zeros((0,), np.int64),
        np.concatenate(fit_arg, axis=0) if fit_arg else np.zeros((0,), np.bool_),
        np.concatenate(val_f, axis=0) if val_f else np.zeros((0, R.K, R.NF + 2), np.float32),
        np.concatenate(val_lp, axis=0) if val_lp else np.zeros((0, R.K), np.float32),
        np.concatenate(val_h, axis=0) if val_h else np.zeros((0,), np.int64),
        np.concatenate(val_arg, axis=0) if val_arg else np.zeros((0,), np.bool_),
        float(fit_arg_bytes),
        float(val_arg_bytes),
    )
    if use_ddp:
        gathered = [None] * world
        dist.all_gather_object(gathered, loc_pkg)
    else:
        gathered = [loc_pkg]

    if rank == 0:
        F_fit_np = np.concatenate([g[0] for g in gathered], axis=0)
        LP_fit_np = np.concatenate([g[1] for g in gathered], axis=0)
        H_fit_np = np.concatenate([g[2] for g in gathered], axis=0)
        A_fit_np = np.concatenate([g[3] for g in gathered], axis=0)
        F_val_np = np.concatenate([g[4] for g in gathered], axis=0)
        LP_val_np = np.concatenate([g[5] for g in gathered], axis=0)
        H_val_np = np.concatenate([g[6] for g in gathered], axis=0)
        A_val_np = np.concatenate([g[7] for g in gathered], axis=0)
        tot_fit_b = sum(g[8] for g in gathered)
        tot_val_b = sum(g[9] for g in gathered)

        n_fit_q = int(len(H_fit_np))
        n_val_arg_q = int(np.sum(A_val_np))
        if n_fit_q >= 32 and n_val_arg_q >= 8 and tot_val_b > 0:
            torch.manual_seed(int(seed) + 6060)
            net = R.Bonus().to(device)
            init_sd_rc = {k: v.detach().clone() for k, v in net.state_dict().items()}

            F_val_t = torch.from_numpy(F_val_np[A_val_np]).to(device=device, dtype=torch.float32)
            LP_val_t = torch.from_numpy(LP_val_np[A_val_np]).to(device=device, dtype=torch.float32)
            H_val_t = torch.from_numpy(H_val_np[A_val_np]).to(device=device, dtype=torch.long)
            ln2 = math.log(2.0)

            with torch.no_grad():
                net.eval()
                init_dnll = _rc_delta_nll(net, F_val_t, LP_val_t, H_val_t)
                init_gain_bpb = -float(init_dnll.double().sum().item() / ln2) / tot_val_b

            F_fit_t = torch.from_numpy(F_fit_np).to(device=device, dtype=torch.float32)
            LP_fit_t = torch.from_numpy(LP_fit_np).to(device=device, dtype=torch.float32)
            H_fit_t = torch.from_numpy(H_fit_np).to(device=device, dtype=torch.long)
            W_fit_t = torch.where(
                torch.from_numpy(A_fit_np).to(device=device, dtype=torch.bool),
                torch.ones(n_fit_q, dtype=torch.float32, device=device),
                torch.full((n_fit_q,), 0.20, dtype=torch.float32, device=device),
            )

            eff_steps = min(int(n_steps), 48) if smoke_mode else int(n_steps)
            eval_every = max(12, eff_steps // 6)
            lr_hi, lr_lo = 4.5e-3, 4.0e-4
            opt_rc = torch.optim.AdamW(net.parameters(), lr=lr_hi, weight_decay=8.0e-3)
            rng_rc = np.random.default_rng((int(seed), 6061))
            bsz = min(4096, n_fit_q)
            best_rc_gain = float(init_gain_bpb)
            best_sd_rc = {k: v.detach().clone() for k, v in init_sd_rc.items()}
            rc_mode = "init"
            fit_gain_bpb = float(init_gain_bpb)
            net.train()
            for it in range(eff_steps):
                prog = float(it) / float(max(1, eff_steps - 1))
                opt_rc.param_groups[0]["lr"] = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * prog))
                if bsz < n_fit_q:
                    sel = torch.from_numpy(rng_rc.choice(n_fit_q, size=bsz, replace=False)).to(device=device, dtype=torch.long)
                    dnll = _rc_delta_nll(net, F_fit_t.index_select(0, sel), LP_fit_t.index_select(0, sel), H_fit_t.index_select(0, sel))
                    loss_rc = (dnll * W_fit_t.index_select(0, sel)).mean()
                else:
                    dnll = _rc_delta_nll(net, F_fit_t, LP_fit_t, H_fit_t)
                    loss_rc = (dnll * W_fit_t).mean()
                opt_rc.zero_grad(set_to_none=True)
                loss_rc.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt_rc.step()
                if ((it + 1) % eval_every == 0) or (it + 1 == eff_steps):
                    with torch.no_grad():
                        net.eval()
                        cur_dnll = _rc_delta_nll(net, F_val_t, LP_val_t, H_val_t)
                        cur_gain = -float(cur_dnll.double().sum().item() / ln2) / tot_val_b
                        fit_gain_bpb = cur_gain
                        if cur_gain > best_rc_gain:
                            best_rc_gain = cur_gain
                            best_sd_rc = {k: v.detach().clone() for k, v in net.state_dict().items()}
                            rc_mode = f"trained@{it + 1}"
                        net.train()

            net.load_state_dict(best_sd_rc)
            net.eval()

            accepted = bool(best_rc_gain >= 0.00005)
            bonus_json = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()} if (accepted or smoke_mode) else None
            rc_dec = (
                accepted, bonus_json, rc_mode,
                round(best_rc_gain, 6), round(init_gain_bpb, 6), round(fit_gain_bpb, 6),
                n_fit_q, n_val_arg_q, int(round(tot_fit_b)), int(round(tot_val_b)),
            )
        else:
            rc_dec = (False, None, "insufficient_queries", 0.0, 0.0, 0.0, n_fit_q, n_val_arg_q, int(round(tot_fit_b)), int(round(tot_val_b)))
    else:
        rc_dec = None

    if use_ddp:
        b_list = [rc_dec]
        dist.broadcast_object_list(b_list, src=0)
        rc_dec = b_list[0]

    accepted, bonus_json, rc_mode, best_rc_gain, init_g, fit_g, n_fit_q, n_val_q, fit_b, val_b = rc_dec
    cau_diff = 0.0
    if bonus_json is not None:
        cand_cfg = dict(base_cfg)
        cand_cfg["bonus"] = bonus_json
        cau_loc = verify_dyn_causality(model, ctok, device, seq_len, cand_cfg, head_fisher, pointer=ptr_mod)
        if use_ddp:
            c_t = torch.tensor([cau_loc], dtype=torch.float64, device=device)
            dist.all_reduce(c_t, op=dist.ReduceOp.MAX)
            cau_diff = float(c_t.item())
        else:
            cau_diff = float(cau_loc)
        if accepted and math.isfinite(cau_diff) and cau_diff <= 1e-4:
            out_cfg = cand_cfg
            status = f"enabled:{rc_mode}"
        elif accepted:
            out_cfg = base_cfg
            status = f"rejected_causality:{cau_diff:.3e}"
        else:
            out_cfg = base_cfg
            status = "kept_without_rc"
    else:
        out_cfg = base_cfg
        status = "kept_without_rc" if rc_mode != "insufficient_queries" else "insufficient_queries"

    rc_info = {
        "status": status,
        "val_gain_bpb": best_rc_gain,
        "init_gain_bpb": init_g,
        "trained_gain_bpb": fit_g,
        "fit_queries": n_fit_q,
        "val_arg_queries": n_val_q,
        "fit_arg_bytes": fit_b,
        "val_arg_bytes": val_b,
        "causal_max_diff": cau_diff,
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[rendercopy] {rc_info}", flush=True)
    return out_cfg, rc_info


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
            ids_body = ctok.encode_np(s) if s else None
            n_b = int(len(ids_body)) if ids_body is not None else 0
            n_i = n_b + int(hb) + int(he)
            arr = np.empty(n_i, dtype=np.uint16)
            p_w = 0
            if hb:
                arr[0] = bos_id
                p_w = 1
            if n_b > 0:
                arr[p_w:p_w + n_b] = ids_body
                p_w += n_b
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
    res_arr = meta[0] if meta is not None else np.full(n, -1, dtype=np.int8)
    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)
    has_res = bool(np.any(res_arr >= 0)) and (0.05 < float(np.mean(res_arr[res_arr >= 0] == 1)) < 0.95)

    if prev_fit is None and prev_val is None:
        # Reserve ~3.0x singleton-repo pool when `resolved` is still pending so `meta_hotswap` can filter to `resolved==1`!
        k_val_reserve = int(round(k_val * 3.0)) if (not has_res and int(k_val) > 16 and n >= 4096) else int(k_val)
        k_tot = max(0, int(k_ptr_fit) + k_val_reserve)
        raw_hold = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_tot, seed, seq_len)
        rng_sp = np.random.default_rng((int(seed), 88881))
        shuf = list(raw_hold)
        rng_sp.shuffle(shuf)
        if has_res:
            r1_shuf = [int(x) for x in shuf if int(res_arr[int(x)]) == 1]
            val_src = r1_shuf if len(r1_shuf) >= max(4, int(k_val) // 2) else [int(x) for x in shuf if int(res_arr[int(x)]) != 0]
            val_docs = sorted(val_src[:int(k_val)])
        else:
            val_docs = sorted(int(x) for x in shuf[:k_val_reserve])
        val_repos = {repos[d] for d in val_docs if repos[d]}
        val_phs = {int(prompt_hashes[d]) for d in val_docs}
        fit_cands = [
            int(x) for x in shuf[k_val_reserve:]
            if (not repos[int(x)] or repos[int(x)] not in val_repos)
            and (int(prompt_hashes[int(x)]) not in val_phs)
        ]
        fit_docs = sorted(fit_cands[:int(k_ptr_fit)])
    else:
        # Preserve Stage-1 unseen guarantee: NEVER add docs Stage 1 could have trained on; refine `prev_val` to `resolved==1`!
        cand_val = [int(d) for d in prev_val if not repos[int(d)] or rc[repos[int(d)]] <= 6]
        if has_res:
            r1_val = [d for d in cand_val if int(res_arr[d]) == 1]
            if len(r1_val) >= max(4, int(k_val) // 2):
                cand_val = r1_val
        if len(cand_val) > int(k_val) and int(k_val) > 0:
            lens_cv = offs[:, 1] - offs[:, 0]
            cand_sorted = sorted(cand_val, key=lambda d: (int(lens_cv[d]), d))
            q_cv = np.linspace(0, len(cand_sorted) - 1, int(k_val), dtype=np.int64)
            val_docs = sorted(cand_sorted[int(p)] for p in q_cv)
        else:
            val_docs = cand_val if len(cand_val) >= max(4, (min(len(prev_val), int(k_val)) * 3) // 4) else list(prev_val[:max(1, int(k_val))])
        val_repos = {repos[d] for d in prev_val if repos[d]}
        val_phs = {int(prompt_hashes[d]) for d in prev_val}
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

    core_hold = set(val_docs) | set(fit_docs) | (set(int(d) for d in prev_val) if prev_val is not None else set())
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


_INTRINSIC_REPO_CTX = {}


def _intrinsic_repo_worker(rng_pair):
    lo_d, hi_d = rng_pair
    src_toks = _INTRINSIC_REPO_CTX["src_toks"]
    src_offs = _INTRINSIC_REPO_CTX["src_offs"]
    src_dec = _INTRINSIC_REPO_CTX["src_dec"]
    out = [""] * (hi_d - lo_d)
    for k, idx in enumerate(range(lo_d, hi_d)):
        slo = int(src_offs[idx, 0])
        shi = int(src_offs[idx, 1])
        out[k] = extract_exact_repo_key(src_toks, slo, shi, src_dec)
    return lo_d, out


def fast_scan_intrinsic_repos(src_toks, src_offs: np.ndarray, src_dec: SourceDecoder):
    """Zero-gzip 64-worker `tokens.bin` exact `repo_key` scan across all 48,035 sessions in ~0.85s."""
    global _INTRINSIC_REPO_CTX
    n_docs = len(src_offs)
    n_workers = min(64, max(1, (os.cpu_count() or 8)), max(1, n_docs // 32))
    if n_workers <= 1 or n_docs < 256:
        repos = [
            extract_exact_repo_key(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]), src_dec)
            for idx in range(n_docs)
        ]
    else:
        _INTRINSIC_REPO_CTX = {"src_toks": src_toks, "src_offs": src_offs, "src_dec": src_dec}
        bounds = np.linspace(0, n_docs, n_workers + 1, dtype=np.int64)
        tasks = [(int(bounds[w]), int(bounds[w + 1])) for w in range(n_workers) if bounds[w] < bounds[w + 1]]
        mp_ctx = multiprocessing.get_context("fork")
        repos = [""] * n_docs
        try:
            with mp_ctx.Pool(processes=len(tasks)) as pool:
                for lo_d, chunk_r in pool.imap_unordered(_intrinsic_repo_worker, tasks, chunksize=1):
                    repos[lo_d:lo_d + len(chunk_r)] = chunk_r
        finally:
            _INTRINSIC_REPO_CTX = {}
    return (np.full(n_docs, -1, dtype=np.int8), repos, [""] * n_docs)


def select_sub10_full_subset(src_offs: np.ndarray, raw_meta, args):
    """Canonical `[B][15m-sub10]` subset (`ASSIGNMENTS.md:28-30`): all `sha1(repo_key)` ending in `'0'` (`3,709` docs, `215` repos)
    with `<= 32` unseen `<=2`-doc `sub10` holdout repos (`< 1.3%` of `sub10` tokens) and zero `non-sub10` BPE leakage."""
    n_total = len(src_offs)
    if (0 < args.max_steps <= 16 and args.seq_len < 8192) or n_total < 256:
        n_use = min(n_total, max(24, int(args.max_steps or 4) * 16))
        doc_indices = np.linspace(0, n_total - 1, n_use, dtype=np.int64)
        k_val = min(6, max(2, n_use // 8))
        val_local = list(range(max(0, n_use - k_val), n_use))
        excl_src_bpe = {int(doc_indices[i]) for i in val_local}
        return doc_indices, val_local, excl_src_bpe

    src_lens = (src_offs[:, 1] - src_offs[:, 0]).astype(np.int64)
    if raw_meta is not None:
        res_arr, repos_full, insts_full = raw_meta
    else:
        res_arr = np.full(n_total, -1, dtype=np.int8)
        repos_full = [""] * n_total
        insts_full = [""] * n_total

    u_idxs = [i for i in range(n_total) if is_sub10_repo_key(repos_full[i])]
    if len(u_idxs) < 64:
        u_idxs = list(range(n_total))
    u_set = set(u_idxs)
    rc = collections.Counter(repos_full[i] for i in u_idxs if repos_full[i])
    ic = collections.Counter(insts_full[i] for i in u_idxs if insts_full[i])
    rng = np.random.default_rng((int(args.seed), 20261201))

    k_val = min(32, max(8, len(rc) // 6))
    val_pool = []
    for i in u_idxs:
        L_i = int(src_lens[i])
        if L_i < 2048 or L_i > 42000 or int(res_arr[i]) == 0:
            continue
        rp = repos_full[i]
        ins = insts_full[i]
        if rp and rc[rp] > 2:
            continue
        if ins and ic[ins] > 1:
            continue
        val_pool.append(i)
    rng.shuffle(val_pool)
    seen_v_repos = set()
    uniq_val_pool = []
    for i in val_pool:
        rp = repos_full[i]
        if rp:
            if rp in seen_v_repos:
                continue
            seen_v_repos.add(rp)
        uniq_val_pool.append(i)
    uniq_val_pool.sort(key=lambda idx: (int(src_lens[idx]), idx))
    if len(uniq_val_pool) > k_val:
        pick_pos = np.linspace(0, len(uniq_val_pool) - 1, k_val, dtype=np.int64)
        val_src_list = [uniq_val_pool[int(p)] for p in pick_pos]
    else:
        val_src_list = list(uniq_val_pool)
    val_src_set = set(val_src_list)
    val_repos = {repos_full[i] for i in val_src_list if repos_full[i]}

    excl_src_bpe = set(range(n_total)) - u_set
    excl_src_bpe.update(val_src_set)
    for i in u_idxs:
        if repos_full[i] and repos_full[i] in val_repos:
            excl_src_bpe.add(i)

    doc_indices = np.array(sorted(u_idxs), dtype=np.int64)
    val_local = [loc_i for loc_i, g_i in enumerate(doc_indices) if int(g_i) in val_src_set]
    return doc_indices, val_local, excl_src_bpe


def select_groupb_screen_subset(src_offs: np.ndarray, raw_meta, args):
    """Selects repo-disjoint `val_src` + repo-stratified `train_src` (`~45M` active tokens) on `/data/train`."""
    n_total = len(src_offs)
    if (0 < args.max_steps <= 16 and args.seq_len < 8192) or n_total < 256:
        n_use = min(n_total, max(24, int(args.max_steps or 4) * 16))
        doc_indices = np.linspace(0, n_total - 1, n_use, dtype=np.int64)
        k_val = min(6, max(2, n_use // 8))
        val_local = list(range(max(0, n_use - k_val), n_use))
        excl_src_bpe = {int(doc_indices[i]) for i in val_local}
        return doc_indices, val_local, excl_src_bpe

    src_lens = (src_offs[:, 1] - src_offs[:, 0]).astype(np.int64)
    if raw_meta is not None:
        res_arr, repos_full, insts_full = raw_meta
    else:
        res_arr = np.full(n_total, -1, dtype=np.int8)
        repos_full = [""] * n_total
        insts_full = [""] * n_total

    has_gt_resolved = bool(np.any(res_arr >= 0))
    rc = collections.Counter(r for r in repos_full if r)
    ic = collections.Counter(ins for ins in insts_full if ins)
    rng = np.random.default_rng((int(args.seed), 20261201))

    # 1. Select unseen-repo validation candidates (over-provisioned 2.5x if `resolved` arrives via async hot-swap!)
    k_val_base = min(int(args.screen_val_docs), max(8, n_total // 16))
    k_val = k_val_base if has_gt_resolved else min(max(k_val_base, int(round(k_val_base * 2.5))), max(16, n_total // 10))
    val_pool = []
    for i in range(n_total):
        L_i = int(src_lens[i])
        if L_i < 2048 or L_i > 42000:
            continue
        if int(res_arr[i]) == 0:
            continue
        rp = repos_full[i]
        ins = insts_full[i]
        if rp and rc[rp] > 4:
            continue
        if ins and ic[ins] > 1:
            continue
        val_pool.append(i)
    rng.shuffle(val_pool)
    seen_v_repos = set()
    uniq_val_pool = []
    for i in val_pool:
        rp = repos_full[i]
        if rp:
            if rp in seen_v_repos:
                continue
            seen_v_repos.add(rp)
        uniq_val_pool.append(i)
    uniq_val_pool.sort(key=lambda idx: (int(src_lens[idx]), idx))
    if len(uniq_val_pool) > k_val:
        pick_pos = np.linspace(0, len(uniq_val_pool) - 1, k_val, dtype=np.int64)
        val_src_list = [uniq_val_pool[int(p)] for p in pick_pos]
    else:
        val_src_list = list(uniq_val_pool)
    val_src_set = set(val_src_list)
    val_repos = {repos_full[i] for i in val_src_list if repos_full[i]}
    val_insts = {insts_full[i] for i in val_src_list if insts_full[i]}

    excl_src_bpe = set(val_src_set)
    for i in range(n_total):
        if (repos_full[i] and repos_full[i] in val_repos) or (insts_full[i] and insts_full[i] in val_insts):
            excl_src_bpe.add(i)

    # 2. Select repo-stratified training subset (`1` session per unique repo first) up to `screen_train_toks` active tokens
    cands = [i for i in range(n_total) if (i not in excl_src_bpe) and int(src_lens[i]) >= 512]
    rng.shuffle(cands)
    tier1_res1_uniq = []
    tier2_other_uniq = []
    tier3_res1_rest = []
    tier4_other_rest = []
    seen_tr_repos = set()
    for i in cands:
        rp = repos_full[i]
        is_r1 = (int(res_arr[i]) == 1) or (int(res_arr[i]) < 0)
        if rp and rp not in seen_tr_repos:
            seen_tr_repos.add(rp)
            if is_r1:
                tier1_res1_uniq.append(i)
            else:
                tier2_other_uniq.append(i)
        else:
            if is_r1:
                tier3_res1_rest.append(i)
            else:
                tier4_other_rest.append(i)

    target_act_toks = max(262144, int(args.screen_train_toks))
    T_cap = int(args.seq_len)
    train_src_list = []
    act_sum = 0
    for tier in (tier1_res1_uniq, tier2_other_uniq, tier3_res1_rest, tier4_other_rest):
        for i in tier:
            est_act = min(max(256, int(round(0.88 * float(src_lens[i])))), T_cap)
            train_src_list.append(i)
            act_sum += est_act
            if act_sum >= target_act_toks and len(train_src_list) >= 64:
                break
        if act_sum >= target_act_toks and len(train_src_list) >= 64:
            break

    doc_indices = np.array(sorted(set(train_src_list) | val_src_set), dtype=np.int64)
    val_local = [loc_i for loc_i, g_i in enumerate(doc_indices) if int(g_i) in val_src_set]
    return doc_indices, val_local, excl_src_bpe


def pick_seen_train_eval_docs(
    offs: np.ndarray,
    active_meta,
    p_inc: np.ndarray,
    train_excl_set: set,
    val_eval_docs: list,
    k_seen: int,
    seed: int,
    seq_len: int,
):
    """Picks `k_seen` in-training (`p_inc >= 0.80`, `resolved=1`) docs length-matched to `val_eval_docs` for exact `mem_gap`."""
    n = len(offs)
    if n == 0 or k_seen <= 0:
        return []
    res_arr = active_meta[0] if active_meta is not None else np.full(n, -1, dtype=np.int8)
    repos = active_meta[1] if active_meta is not None else ([""] * n)
    lens = np.minimum((offs[:, 1] - offs[:, 0]).astype(np.int64), int(seq_len))

    cands = [
        i for i in range(n)
        if (i not in train_excl_set)
        and (offs[i, 1] - offs[i, 0]) >= 512
        and float(p_inc[i]) >= 0.80
        and int(res_arr[i]) != 0
    ]
    if len(cands) < min(k_seen, 8):
        cands = [i for i in range(n) if (i not in train_excl_set) and (offs[i, 1] - offs[i, 0]) >= 256]
    if not cands:
        return []

    rng = np.random.default_rng((int(seed), 51515))
    rng.shuffle(cands)
    seen_rp = set()
    uniq_cands = []
    overflow_cands = []
    for i in cands:
        rp = repos[i]
        if rp and rp not in seen_rp:
            seen_rp.add(rp)
            uniq_cands.append(i)
        elif not rp:
            uniq_cands.append(i)
        else:
            overflow_cands.append(i)
    pool = uniq_cands + overflow_cands if len(uniq_cands) < k_seen else uniq_cands
    pool.sort(key=lambda idx: (int(lens[idx]), idx))
    k_eff = min(int(k_seen), len(pool))
    if val_eval_docs and len(pool) > k_eff:
        val_lens = np.sort(np.array([int(lens[d]) for d in val_eval_docs], dtype=np.int64))
        q_pos = np.linspace(0, len(val_lens) - 1, k_eff, dtype=np.int64)
        target_lens = val_lens[q_pos]
        pool_lens = np.array([int(lens[d]) for d in pool], dtype=np.int64)
        used = np.zeros(len(pool), dtype=bool)
        chosen = []
        for tl in target_lens:
            pos0 = int(np.searchsorted(pool_lens, tl, side="left"))
            best_j = -1
            best_dist = 1 << 60
            for delta in range(len(pool)):
                for cand_j in (pos0 + delta, pos0 - 1 - delta):
                    if 0 <= cand_j < len(pool) and not used[cand_j]:
                        d_abs = abs(int(pool_lens[cand_j]) - int(tl))
                        if d_abs < best_dist:
                            best_dist = d_abs
                            best_j = cand_j
                if best_j >= 0 and delta > 4:
                    break
            if best_j >= 0:
                used[best_j] = True
                chosen.append(pool[best_j])
        return sorted(chosen)
    pick_pos = np.linspace(0, len(pool) - 1, k_eff, dtype=np.int64)
    return sorted(pool[int(p)] for p in pick_pos)


def run_pre_cuda_fused_setup(args, rank: int, world: int, t_start_epoch: float):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU."""
    global _FUSED_SETUP_CTX
    train_dir = os.path.join(args.data, "train")
    tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
    src_toks, src_offs = load_source_tokens(train_dir)
    src_dec = SourceDecoder(tok_src_path)
    ready_flag = os.path.join(args.out, "_setup_ready.json")
    screen_mode = bool(args.groupb_screen_8arm)

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        if os.path.exists(ready_flag):
            try:
                os.unlink(ready_flag)
            except OSError:
                pass

        # 1. Launch `/usr/bin/gzip -dc` streaming metadata scanner IMMEDIATELY in background
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)

        screen_val_local = None
        pre_raw_meta = None
        pre_meta_s = 0.0
        pre_meta_err = "pending"
        if screen_mode or bool(getattr(args, "sub10_proxy", 0)):
            # Zero-wait ~0.85s 64-worker `tokens.bin` exact `repo_key` scan (while `AsyncMetadataScanner` streams `resolved` in bg!)
            is_tiny_smoke = (0 < args.max_steps <= 16 and args.seq_len < 8192) or (len(src_offs) < 256)
            if not is_tiny_smoke:
                t_isc = time.perf_counter()
                intrinsic_meta = fast_scan_intrinsic_repos(src_toks, src_offs, src_dec)
                pre_meta_s = time.perf_counter() - t_isc
                pre_meta_err = "exact_tokens_bin"
            else:
                intrinsic_meta = None
            if bool(getattr(args, "sub10_proxy", 0)) and not screen_mode:
                doc_indices_screen, screen_val_local, pre_hold_src = select_sub10_full_subset(src_offs, intrinsic_meta, args)
            else:
                doc_indices_screen, screen_val_local, pre_hold_src = select_groupb_screen_subset(src_offs, intrinsic_meta, args)
        else:
            doc_indices_screen = None
            pre_hold_src = set()
            if (args.dyn_eval or args.ptr_enable or args.ema_enable or args.swa_enable or args.rc_enable) and len(src_offs) >= 128:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(len(src_offs), size=min(128, len(src_offs) // 8), replace=False)
                pre_hold_src = set(int(x) for x in cand_pool)

        # 2. Fit IsoHomoCopyTikTok BPE across all 96 CPU cores (excluding all holdout repos!)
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
        )
        ctok.save(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode_np + 18-cat pretag + hashes`
        t_retok0 = time.perf_counter()
        tagger = ToolArgsTokenTagger(ctok)
        n_total = len(src_offs)
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers = min(64, max(1, n_cpu - 2))

        if doc_indices_screen is not None:
            doc_indices = doc_indices_screen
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
        sel_src_toks = int(np.sum(src_offs[doc_indices, 1] - src_offs[doc_indices, 0])) if len(doc_indices) > 0 else 0
        est_u16_bytes = max(1 << 20, int(sel_src_toks * 2.3))
        tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)

        # Source-token-balanced worker shard partitioning (`0` straggler tail across heterogeneous trajectory lengths!)
        if eff_workers > 1 and len(doc_indices) > eff_workers:
            doc_src_lens = np.maximum(1, (src_offs[doc_indices, 1] - src_offs[doc_indices, 0]).astype(np.int64))
            cum_src = np.cumsum(doc_src_lens)
            targets = np.linspace(0, int(cum_src[-1]), eff_workers + 1)[1:-1]
            mids = np.searchsorted(cum_src, targets, side="left")
            bounds = np.empty(eff_workers + 1, dtype=np.int64)
            bounds[0] = 0
            bounds[-1] = len(doc_indices)
            for w_i in range(1, eff_workers):
                lo_b = int(bounds[w_i - 1]) + 1
                hi_b = len(doc_indices) - (eff_workers - w_i)
                bounds[w_i] = min(max(int(mids[w_i - 1]), lo_b), max(lo_b, hi_b))
        else:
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
            "screen_val_local": screen_val_local,
            "pre_meta_s": round(pre_meta_s, 2),
            "pre_meta_err": pre_meta_err,
        }
        tmp_flag = ready_flag + f".tmp.{os.getpid()}"
        with open(tmp_flag, "w", encoding="utf-8") as f_rf:
            json.dump(ready_info, f_rf)
        os.replace(tmp_flag, ready_flag)
    else:
        meta_scanner = None
        repo_fb_list = None
        pre_raw_meta = None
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

    toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(total_toks,))
    cats_mmap = np.memmap(os.path.join(tmp_dir, "merged_cats.u8"), dtype=np.uint8, mode="r", shape=(total_toks,))
    return (
        tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
        toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
        repo_fb_list, pre_raw_meta, meta_scanner, tmp_dir, ready_info,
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
    loader = None
    _run_ok = False
    try:
        # 1-3. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL!
        try:
            (
                tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
                toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
                repo_fb_list, pre_raw_meta, meta_scanner, retok_tmp_dir, retok_stats,
            ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        except Exception as exc:
            if rank == 0:
                traceback.print_exc()
                try:
                    os.makedirs(args.out, exist_ok=True)
                    err_flag = os.path.join(args.out, "_setup_ready.json")
                    with open(err_flag + f".err.{os.getpid()}", "w", encoding="utf-8") as f_ef:
                        json.dump({"ts": time.time(), "error": repr(exc)}, f_ef)
                    os.replace(err_flag + f".err.{os.getpid()}", err_flag)
                except Exception:
                    pass
            raise
        t_tok_fit = float(retok_stats["tok_fit_s"])
        pretag_s = 0.0

        # Initialize CUDA + NCCL AFTER forked CPU workers have cleanly exited
        if use_ddp:
            _pg_timeout = datetime.timedelta(seconds=180)
            if torch.cuda.is_available():
                local_rank = int(os.environ["LOCAL_RANK"])
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                dist.init_process_group("nccl", device_id=device, timeout=_pg_timeout)
            else:
                dist.init_process_group("gloo", timeout=_pg_timeout)
                device = torch.device("cpu")
            rank, world = dist.get_rank(), dist.get_world_size()
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        screen_mode = bool(args.groupb_screen_8arm)
        arm_spec = GROUPB_8ARM_SPECS[rank % len(GROUPB_8ARM_SPECS)] if screen_mode else None
        if arm_spec is not None:
            args.it_antecedent = int(arm_spec["it_ant"])
            args.it_damp_alpha = float(arm_spec["it_alpha"])
            args.switchout_tau = float(arm_spec["sw_tau"])
            args.lexpeer_beta = float(arm_spec["lex_beta"])
            args.swa_start = float(arm_spec["swa_start"])
        opt_rank = 0 if screen_mode else rank
        opt_world = 1 if screen_mode else world
        use_grad_ddp = use_ddp and (not screen_mode) and (opt_world > 1)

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

        # 4. Zero-wait metadata poll + Unseen-Repo Holdout Split (`ptr_fit_docs`, `val_eval_docs`, `seen_train_docs`) + Plan
        smoke_small = (0 < args.max_steps <= 16) or (len(offs) < 256)
        if smoke_small:
            k_ptr_fit = min(8, max(2, len(offs) // 16)) if args.ptr_enable else 0
            k_val_eval = min(6, max(2, len(offs) // 12)) if (screen_mode or args.ptr_enable or args.ema_enable or args.swa_enable or args.dyn_eval or args.rc_enable) else 0
            k_seen_eval = min(6, max(2, len(offs) // 12))
        else:
            k_ptr_fit = int(args.ptr_fit_docs) if args.ptr_enable else 0
            k_val_eval = max(
                int(args.screen_val_docs),
                int(args.ptr_val_docs) if (args.ptr_enable or args.ema_enable or args.swa_enable or args.rc_enable) else 0,
                int(args.dyn_holdout_docs) if (args.dyn_eval or args.rc_enable) else 0,
            )
            k_seen_eval = int(args.screen_seen_docs)
            if bool(getattr(args, "sub10_proxy", 0)) or bool(getattr(args, "sub10_only", 0)):
                k_val_eval = min(k_val_eval, 32)
                k_seen_eval = min(k_seen_eval, 32)

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            res_full, repos_full, insts_full = raw_m
            idx_np = np.asarray(doc_indices, dtype=np.int64)
            if len(idx_np) == len(res_full) and np.array_equal(idx_np, np.arange(len(res_full), dtype=np.int64)):
                return raw_m
            return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])

        if rank == 0:
            try:
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                if pre_raw_meta is not None:
                    raw_meta = pre_raw_meta
                    meta_s = float(retok_stats.get("pre_meta_s", 0.0))
                    meta_err = str(retok_stats.get("pre_meta_err", "ok"))
                    meta_pending = False
                else:
                    raw_meta, meta_s, meta_err = meta_scanner.try_join(max_wait_s=0.05, force_kill=False)
                    meta_pending = (meta_err == "running")
                if raw_meta is not None:
                    active_meta = _slice_raw_meta(raw_meta)
                else:
                    active_meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))

                screen_val_local = retok_stats.get("screen_val_local")
                if screen_val_local:
                    ptr_fit_docs = []
                    cand_v = sorted((int(x) for x in screen_val_local), key=lambda d: (int(offs[d, 1] - offs[d, 0]), d))
                    r1_v = [d for d in cand_v if int(active_meta[0][d]) == 1]
                    src_v = r1_v if len(r1_v) >= max(4, k_val_eval // 2) else [d for d in cand_v if int(active_meta[0][d]) != 0]
                    if len(src_v) > k_val_eval and k_val_eval > 0:
                        q_v = np.linspace(0, len(src_v) - 1, k_val_eval, dtype=np.int64)
                        val_eval_docs = sorted(src_v[int(p)] for p in q_v)
                    else:
                        val_eval_docs = sorted(src_v)
                    val_phs = {int(prompt_hashes[d]) for d in cand_v}
                    val_rps = {active_meta[1][d] for d in cand_v if active_meta[1][d]}
                    train_excl_set = set(cand_v)
                    for d_i in range(len(offs)):
                        if d_i in train_excl_set:
                            continue
                        if (active_meta[1][d_i] and active_meta[1][d_i] in val_rps) or (int(prompt_hashes[d_i]) in val_phs):
                            train_excl_set.add(d_i)
                else:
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
                )
                seen_train_docs = pick_seen_train_eval_docs(
                    offs, active_meta, p_inc, train_excl_set, val_eval_docs, k_seen_eval, args.seed, args.seq_len
                )
                doc_act_lens = np.minimum((offs[:, 1] - offs[:, 0]).astype(np.float64), float(args.seq_len))
                active_train_tokens = max(int(args.seq_len), int(round(float(np.sum(doc_act_lens * p_inc)))))
                sel_stats["sub10_proxy"] = bool(getattr(args, "sub10_proxy", 0))
                sel_stats["meta_pending_s1"] = bool(meta_pending)
                sel_stats["n_ptr_fit"] = len(ptr_fit_docs)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                sel_stats["n_seen_eval"] = len(seen_train_docs)
                sel_stats["active_train_tokens"] = int(active_train_tokens)
                plan_pkg = (
                    shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, seen_train_docs,
                    sorted(train_excl_set), int(active_train_tokens),
                    p_inc, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending),
                )
            except Exception as exc:
                traceback.print_exc()
                plan_pkg = ("__ERR__", repr(exc))
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if isinstance(plan_pkg, tuple) and len(plan_pkg) == 2 and plan_pkg[0] == "__ERR__":
            raise RuntimeError(f"Rank-0 selection plan failed: {plan_pkg[1]}")
        (
            shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, seen_train_docs,
            train_excl_list, active_train_tokens,
            p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)
        src_toks = src_offs = src_dec = pre_raw_meta = None

        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)]

        holdout_texts = _decode_docs_from_toks(ctok, toks, offs, val_eval_docs) if (args.dyn_eval or args.rc_enable) else []

        # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule
        T_final = int(args.seq_len)
        if screen_mode:
            B_final = 1 if (T_final < 8192 and 0 < args.max_steps <= 16) else 2
        else:
            B_final = max(opt_world, (int(args.batch) // opt_world) * opt_world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            if T_final <= 32768:
                # Native 32K speedrun stages: 16K x 16 -> 32K x 8 -> 32K x {8 or 16} (or 16Kx4 -> 32Kx2 -> 32Kx4 per arm)
                T1 = max(128, T_final // 2)
                B1 = B_final * 2
                T2 = T_final
                B2 = B_final
                T3 = T_final
                if int(args.stage3_double_batch) > 0:
                    B3 = B_final * 2
                elif int(args.stage3_double_batch) == 0:
                    B3 = B_final
                else:
                    B3 = (B_final * 2) if (int(args.layers) <= 12 and int(args.hidden) <= 1024 and int(args.mlp_dim) <= 2048) else B_final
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

        def _stage_micro(T_s: int, B_s: int):
            bl_tot = max(1, B_s // opt_world)
            mm_toks = int(args.max_micro_toks)
            if mm_toks > 0 and bl_tot * T_s > mm_toks and bl_tot >= 2:
                bl_m = max(1, mm_toks // max(1, T_s))
                while bl_tot % bl_m != 0 and bl_m > 1:
                    bl_m -= 1
                ga = max(1, bl_tot // bl_m)
                return bl_m * opt_world, ga
            return B_s, 1

        max_local_toks = max((_stage_micro(T_s, B_s)[0] // opt_world) * T_s for (T_s, B_s, _) in stages)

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

        doc_visits_by_T = {}

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            v_arr = doc_visits_by_T.get(int(T_stage))
            if v_arr is None:
                v_arr = np.zeros(len(offs), dtype=np.int32)
                doc_visits_by_T[int(T_stage)] = v_arr
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=layer_windows,
                visit_counts=v_arr,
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
        )
        model = M.MHGAU(mcfg).to(device)
        model.reset_parameters(args.seed)
        surf_stats = {"enabled": False}
        if args.surf_emb:
            c_map, p_map, s_map, n_canon_surf = M.build_surface_vocab_maps(ctok, ctok.vocab_size)
            model.init_surface_embeddings(c_map, p_map, s_map, n_canon_surf, seed=args.seed + 2027)
            surf_stats = {"enabled": True, "n_canon": int(n_canon_surf)}
        _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if args.smem_ce else False

        if args.compile and device.type == "cuda":
            try:
                torch._dynamo.config.recompile_limit = max(64, int(torch._dynamo.config.recompile_limit))
            except Exception:
                pass
            OZ.compile_optim_helpers()

        opt = OZ.ShardedSplitMuonH(
            model, rank=opt_rank, world=opt_world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            wd_emb=float(args.wd_emb),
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

        # 18-Category LUTs (`0..17`: exact lossless baseline at `it_ant=0, alpha=0` + Axis B1 `IT-AntecedentDamp`)
        #   0:td_k1, 1:sys, 2:usr, 3:think, 4:reply, 5:tc_shell, 6:args_synth, 7:args_copy, 8:it_src_k1, 9:args_orphan
        #   10:td_k2, 11:td_k3+, 12:it_src_k2, 13:it_src_k3+, 14:spur_td_k1, 15:spur_td_k2, 16:spur_td_k3+, 17:spur_think
        orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
        alpha_it = max(0.0, float(args.it_damp_alpha))
        d2_td = 2.0 ** (-alpha_it) if alpha_it > 0.0 else 1.0
        d3_td = 3.5 ** (-alpha_it) if alpha_it > 0.0 else 1.0
        d2_src = (d2_td ** 0.5) if alpha_it > 0.0 else 1.0
        d3_src = (d3_td ** 0.5) if alpha_it > 0.0 else 1.0
        use_it_ant = bool(args.it_antecedent)

        sp_dead_14 = (args.w_tool * 1.0) if use_it_ant else 0.0
        sp_dead_15 = (args.w_tool * d2_td) if use_it_ant else 0.0
        sp_dead_16 = (args.w_tool * d3_td) if use_it_ant else 0.0
        sp_dead_17 = args.w_think if use_it_ant else 0.0
        sp_src_w = 0.0 if use_it_ant else args.w_copy_src

        w_dead_lut = torch.tensor(
            [
                args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                args.w_tool * d2_td, args.w_tool * d3_td, 0.0, 0.0,
                sp_dead_14, sp_dead_15, sp_dead_16, sp_dead_17,
            ],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [
                0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0,
                0.0, 0.0, args.w_copy_src * d2_src, args.w_copy_src * d3_src,
                sp_src_w, sp_src_w, sp_src_w, sp_src_w,
            ],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        # Restrict `phi_arr` (`"\\n" <-> "\n"`) to context categories only (`6,7,9` `<tool_args>` kept RFC-8259 exact!)
        conj_cat_lut = torch.tensor(
            [
                True, False, True, True, False, False, False, False, True, False,
                True, True, True, True, True, True, True, True,
            ],
            dtype=torch.bool, device=device,
        )
        # Axis B2 (`SwitchOut-Ctx`): corrupt dead/context scaffolds only; preserve sys(1), tool_call(5,6,7,9) & causal copy_src(8,12,13)!
        switchout_cat_lut = torch.tensor(
            [
                True, False, True, True, True, False, False, False, False, False,
                True, True, False, False, True, True, True, True,
            ],
            dtype=torch.bool, device=device,
        )
        # Axis B3 (`LexPeer-CE`): smooth multi-char identifier targets on non-copy roles (`args_synth=6` + dead/context), keeping `args_copy=7` sharp!
        lexpeer_cat_lut = torch.tensor(
            [
                True, False, True, True, True, False, True, False, False, False,
                True, True, False, False, True, True, True, True,
            ],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)

        if float(args.switchout_tau) > 0.0:
            peer_np, switchout_stats = M.build_syntax_peer_table_np(ctok, ctok.vocab_size, k_peers=16)
            peer_tbl_gpu = torch.from_numpy(peer_np).to(device=device, dtype=torch.long)
            del peer_np
        else:
            peer_tbl_gpu = None
            switchout_stats = {"enabled": False}

        if float(args.lexpeer_beta) > 0.0:
            lex_np, lexpeer_stats = M.build_lex_peer_table_np(ctok, ctok.vocab_size, phi_train=tagger.phi_arr, k_peers=8)
            lex_tbl_gpu = torch.from_numpy(lex_np).to(device=device, dtype=torch.long)
            del lex_np
        else:
            lex_tbl_gpu = None
            lexpeer_stats = {"enabled": False}

        reg_gen = torch.Generator(device=device)
        reg_gen.manual_seed(int(args.seed) + 424242)

        if bool(args.synth_prior):
            _can_cpu, _em_cpu = PT.tables(ctok, tagger.canon_lut)
            can_gpu = _can_cpu.to(device=device, dtype=torch.long)
            em_gpu = _em_cpu.to(device=device, dtype=torch.long)
            del _can_cpu, _em_cpu
        else:
            can_gpu = em_gpu = None

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=opt_world
        )
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]

        lr_arm_scale = (
            (float(B_final) / 8.0) ** float(args.crit_batch_exp)
            if (screen_mode and T_final >= 8192)
            else 1.0
        )
        base_scale = ((512.0 / args.hidden) ** 0.5) * float(args.lr_mult) * lr_arm_scale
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

            tau_sw0 = float(args.switchout_tau)
            if tau_sw0 <= 0.0 or t_frac >= float(args.switchout_anneal_end):
                tau_sw_cur = 0.0
            elif t_frac <= float(args.switchout_anneal_start):
                tau_sw_cur = tau_sw0
            else:
                sw_p = (t_frac - float(args.switchout_anneal_start)) / max(
                    1e-6, float(args.switchout_anneal_end) - float(args.switchout_anneal_start)
                )
                tau_sw_cur = tau_sw0 * max(0.0, 1.0 - sw_p)

            lex_b0 = float(args.lexpeer_beta)
            if lex_b0 <= 0.0 or t_frac >= float(args.lexpeer_anneal_end):
                lex_beta_cur = 0.0
            elif t_frac <= float(args.lexpeer_anneal_start):
                lex_beta_cur = lex_b0
            else:
                lx_p = (t_frac - float(args.lexpeer_anneal_start)) / max(
                    1e-6, float(args.lexpeer_anneal_end) - float(args.lexpeer_anneal_start)
                )
                lex_beta_cur = lex_b0 * max(0.0, 1.0 - lx_p)

            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, tau_sw_cur, lex_beta_cur

        def run_step(
            micro_batches, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None,
        ):
            if not isinstance(micro_batches, list):
                micro_batches = [micro_batches]
            ga = max(1, len(micro_batches))
            ga_scale = 1.0 / float(ga)

            do_prof = (prof_tag is not None) and (rank == 0) and (device.type == "cuda")
            if do_prof:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev2 = torch.cuda.Event(enable_timing=True)
                ev3 = torch.cuda.Event(enable_timing=True)
                ev4 = torch.cuda.Event(enable_timing=True)
                ev0.record()

            if (
                args.drop_p > 0.0
                and t_frac_cur >= float(args.drop_start)
                and t_frac_cur < float(args.drop_anneal_end)
            ):
                if t_frac_cur <= float(args.drop_anneal_start):
                    cur_drop = float(args.drop_p)
                else:
                    dp_prog = (t_frac_cur - float(args.drop_anneal_start)) / max(
                        1e-6, float(args.drop_anneal_end) - float(args.drop_anneal_start)
                    )
                    cur_drop = float(args.drop_p) * max(0.0, 1.0 - dp_prog)
            else:
                cur_drop = 0.0
            model.set_dropout(cur_drop)

            (
                af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, tau_sw_cur, lex_beta_cur
            ) = compute_aux_schedules(t_frac_cur, af_cur)
            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )
            mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)

            opt.zero_grads()
            if mtp_flat_buf is not None:
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv
            head_works.clear()

            loss_accum = None
            tot_anll = torch.zeros((), dtype=torch.float32, device=device)
            tot_acnt = torch.zeros((), dtype=torch.float32, device=device)

            for mb_i, batch_tuple in enumerate(micro_batches):
                is_first_mb = (mb_i == 0)
                is_last_mb = (mb_i == ga - 1)
                ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid, cat_in = batch_tuple
                vf = valid.to(torch.float32)
                cat_idx = cat_tgt.long()
                w_tot = w_lut_cur.index_select(0, cat_idx) * vf
                a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf

                odds = None
                if bool(args.synth_prior) and can_gpu is not None and t_frac_cur > float(args.stage1_end):
                    odds = SP.target_odds(ids, tgt, pos_ids, can_gpu, em_gpu)
                    a_mask = a_mask * (1.0 + odds)

                # Axis B2 (`SwitchOut-Ctx`): input-side syntax-preserving peer corruption on non-copy context tokens
                if tau_sw_cur > 0.0 and peer_tbl_gpu is not None and lr_cur > 0.0:
                    u_sw = torch.rand(ids.shape, dtype=torch.float32, device=device, generator=reg_gen)
                    sw_mask = (u_sw < tau_sw_cur) & switchout_cat_lut.index_select(0, cat_in.long()) & doc_keep
                    slot_sw = (u_sw * (16.0 / max(1e-6, tau_sw_cur))).to(torch.long).clamp_(0, 15)
                    ids_fwd = torch.where(sw_mask, peer_tbl_gpu[ids, slot_sw], ids)
                else:
                    ids_fwd = ids

                # Unbiased joint `HomoConj-CE` + Axis B3 (`LexPeer-CE`) via single SMEM `conj_tgt` slot (`0` extra SMEM!)
                use_lex_now = (lex_beta_cur > 0.0) and (lex_tbl_gpu is not None) and (lr_cur > 0.0)
                beta_eff = max(beta_conj_cur, lex_beta_cur if use_lex_now else 0.0)
                if beta_eff > 0.0:
                    conj_tgt = torch.full_like(tgt, -1)
                    if use_lex_now:
                        slot_lx = (pos_ids + (step * 5 + mb_i * 3)) & 7
                        raw_lex = lex_tbl_gpu[tgt, slot_lx]
                        use_lx = (raw_lex >= 0) & lexpeer_cat_lut.index_select(0, cat_idx) & valid
                        if lex_beta_cur < beta_eff - 1e-7:
                            p_lx = lex_beta_cur / beta_eff
                            u_lx = torch.rand(tgt.shape, dtype=torch.float32, device=device, generator=reg_gen)
                            use_lx = use_lx & (u_lx < p_lx)
                        conj_tgt = torch.where(use_lx, raw_lex, conj_tgt)
                    if beta_conj_cur > 0.0:
                        raw_phi = phi_lut_gpu.index_select(0, tgt)
                        use_conj = (raw_phi >= 0) & conj_cat_lut.index_select(0, cat_idx) & valid
                        if odds is not None:
                            use_conj = use_conj & (a_mask <= 1.0)
                        if beta_conj_cur < beta_eff - 1e-7:
                            p_cj = beta_conj_cur / beta_eff
                            u_cj = torch.rand(tgt.shape, dtype=torch.float32, device=device, generator=reg_gen)
                            use_conj = use_conj & (u_cj < p_cj)
                        conj_tgt = torch.where(use_conj, raw_phi, conj_tgt)
                else:
                    conj_tgt = None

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
                    if use_grad_ddp
                    else None
                )

                cos = rope_cos.index_select(0, pos_ids)
                sin = rope_sin.index_select(0, pos_ids)
                log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)

                if use_direct_leaf:
                    h = model.hidden(
                        ids_fwd, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local,
                        bf16_layer_views=opt.bf16_layer_views,
                        w_ve_all_leaf=opt.w_ve_all_leaf,
                    )
                else:
                    h = model.hidden(ids_fwd, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)
                if do_prof and is_last_mb:
                    ev1.record()

                loss_main = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_eff, True,
                    ga_scale, (not is_first_mb), is_last_mb,
                )
                loss_accum = loss_main.detach() if loss_accum is None else (loss_accum + loss_main.detach())
                tot_anll = tot_anll + args_stats_out[0]
                tot_acnt = tot_acnt + args_stats_out[1]

                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
                    emb_det = model._effective_embed_weight().detach()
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
                        total_loss = total_loss + (ga_scale * lam2_cur) * loss2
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
                        total_loss = total_loss + (ga_scale * lam3_cur) * loss3
                if do_prof and is_last_mb:
                    ev2.record()

                total_loss.backward()
                if do_prof and is_last_mb:
                    ev3.record()

            args_stats_out[0] = tot_anll
            args_stats_out[1] = tot_acnt

            # Overlap zero-copy `mtp_flat_buf` async `all_reduce` under `opt.step()`!
            mtp_work = None
            if mtp_active and use_grad_ddp:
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
            )
            if args.ema_enable and lr_cur > 0.0 and t_frac_cur >= float(args.ema_start):
                opt.update_ema(float(args.ema_decay))
            if args.swa_enable and lr_cur > 0.0 and (step % max(1, int(args.swa_every))) == 0:
                if t_frac_cur >= float(args.swa_start):
                    opt.update_swa()
                if float(args.swa_tight_start) >= 0.0 and t_frac_cur >= float(args.swa_tight_start):
                    opt.update_swa_tight()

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
                    f"[prof_cuda_events {prof_tag}] ga={ga} fwd_last={ev0.elapsed_time(ev1):.2f}ms "
                    f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd_last={ev2.elapsed_time(ev3):.2f}ms "
                    f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                    flush=True,
                )
            if not use_direct_leaf:
                opt.sync_fp32_to_model()
            return loss_accum, st

        # 7. Fast unclocked kernel/allocator warmup (largest `T_s` FIRST so peak HBM is reserved cleanly!)
        step = 0
        init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        seen_warm_shapes = set()
        warm_order = sorted(range(len(stages)), key=lambda idx: (-stages[idx][0], idx))
        for w_rank, s_i in enumerate(warm_order):
            if device.type != "cuda" and w_rank > 0:
                break
            T_s, B_s, _ = stages[s_i]
            B_w_micro, ga_w = _stage_micro(T_s, B_s)
            w_key = (T_s, B_w_micro, ga_w, s_i >= 2)
            if w_key in seen_warm_shapes:
                continue
            seen_warm_shapes.add(w_key)
            n_warm = 2 if (w_rank == 0 and args.compile and device.type == "cuda") else 1
            warm_tf = 0.05 if s_i < 2 else 0.80
            warm_loader = StageLoader(
                toks, cats_mmap, T_s, B_w_micro, opt_rank, opt_world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            )
            for _ in range(n_warm):
                mbs_warm = [warm_loader.next(device) for _ in range(ga_w)]
                run_step(mbs_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
            warm_loader.stop()
        model.set_dropout(0.0)
        reg_gen.manual_seed(int(args.seed) + 424242)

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
        cur_B_micro, cur_grad_accum = _stage_micro(cur_T, cur_B)
        base_bt = float(max(1, cur_T * cur_B))
        cur_batch_mult = 1.0
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B_micro, opt_rank, opt_world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
        )
        first_batch = [loader.next(device) for _ in range(cur_grad_accum)]

        if rank == 0:
            n_params = sum(p.numel() for p in model.parameters())
            n_mtp_p = sum(p.numel() for p in mtp_params)
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={conj_stats} surf={surf_stats} "
                f"sw={switchout_stats} lex={lexpeer_stats} screen8={screen_mode} "
                f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                f"FA3=(glob={fa3_glob},win={fa3_win}) triton_trunk={M.TK._HAS_TRITON} "
                f"smem_ce={smem_ok}(chunk={ce_chunk_eff},fp32_mm={ce_ws.use_mm_fp32_out},addmm={ce_ws.use_addmm_fp32_out}) "
                f"probe9={[int(x) for x in probe_counts.tolist()]} "
                f"stages={[(t, b, _stage_micro(t, b), e) for (t, b, e) in stages]} sel={sel_stats}",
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
            budget_s = min(raw_budget_s, max(30.0, float(args.target_train_wall) - wall_so_far - 13.5))
        else:
            budget_s = raw_budget_s
        if screen_mode:
            post_cal_reserve_s = 4.0 if smoke_small else 22.0
        else:
            post_cal_reserve_s = (
                (14.5 if (args.ptr_enable or args.ema_enable or args.swa_enable) else 0.0)
                + (15.5 if args.dyn_eval else 0.0)
                + (7.5 if args.rc_enable else 0.0)
            )
        step_budget_s = max(10.0, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"train_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s",
                flush=True,
            )

        # 8. Clocked Speedrun Training Loop + Strictly In-Clock Cooldown EMA/SWA/Blend, Surface Fold, 2TS+MLP DynEval, Pointer & RenderCopyV2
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
        finalized_in_clock = False
        dyn_cfg = {"enabled": False, "lr_head": 0.0}
        dyn_info = {"status": "disabled" if not args.dyn_eval else "pending"}
        ema_info = {"enabled": bool(args.ema_enable or args.swa_enable), "mode": "raw"}
        screen_val_cand_r0 = sorted(int(x) for x in (retok_stats.get("screen_val_local") or [])) if rank == 0 else []

        def _try_meta_hotswap(wait_s: float = 0.20, update_loader_plan: bool = True):
            nonlocal meta_pending, ptr_fit_docs, val_eval_docs, seen_train_docs, train_excl_set
            nonlocal active_train_tokens, p_inc, repo_ids, sel_stats, meta_s, meta_err
            nonlocal val_curve_docs, seen_curve_docs, holdout_texts
            if not meta_pending:
                return False
            if rank == 0:
                try:
                    if os.environ.get("_NANOTB_FORCE_HOTSWAP_EXC") == "1":
                        raise RuntimeError("injected_hotswap_exception_test")
                    raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=wait_s, force_kill=False)
                    still_running = (meta_err2 == "running")
                    if raw_m2 is not None:
                        act_m2 = _slice_raw_meta(raw_m2)
                        if screen_val_cand_r0:
                            fit2 = []
                            cand_v2 = sorted(screen_val_cand_r0, key=lambda d: (int(offs[d, 1] - offs[d, 0]), d))
                            r1_v2 = [d for d in cand_v2 if int(act_m2[0][d]) == 1]
                            src_v2 = r1_v2 if len(r1_v2) >= max(4, k_val_eval // 2) else [d for d in cand_v2 if int(act_m2[0][d]) != 0]
                            if len(src_v2) > k_val_eval and k_val_eval > 0:
                                q_v2 = np.linspace(0, len(src_v2) - 1, k_val_eval, dtype=np.int64)
                                val2 = sorted(src_v2[int(p)] for p in q_v2)
                            else:
                                val2 = sorted(src_v2)
                            val_phs2 = {int(prompt_hashes[d]) for d in cand_v2}
                            val_rps2 = {act_m2[1][d] for d in cand_v2 if act_m2[1][d]}
                            excl2 = set(cand_v2)
                            for d_i in range(len(offs)):
                                if d_i in excl2:
                                    continue
                                if (act_m2[1][d_i] and act_m2[1][d_i] in val_rps2) or (int(prompt_hashes[d_i]) in val_phs2):
                                    excl2.add(d_i)
                        else:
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
                        )
                        seen2 = pick_seen_train_eval_docs(
                            offs, act_m2, p_inc2, excl2, val2, k_seen_eval, args.seed, args.seq_len
                        )
                        doc_act2 = np.minimum((offs[:, 1] - offs[:, 0]).astype(np.float64), float(args.seq_len))
                        act_toks2 = max(int(args.seq_len), int(round(float(np.sum(doc_act2 * p_inc2)))))
                        sel_stats2["sub10_proxy"] = bool(getattr(args, "sub10_proxy", 0))
                        sel_stats2["meta_hotswapped"] = True
                        sel_stats2["n_ptr_fit"] = len(fit2)
                        sel_stats2["n_val_eval"] = len(val2)
                        sel_stats2["n_seen_eval"] = len(seen2)
                        sel_stats2["active_train_tokens"] = int(act_toks2)
                        hs_pkg = (
                            "swapped", fit2, val2, seen2, sorted(excl2), int(act_toks2),
                            p_inc2, repo_ids2, sel_stats2, round(meta_s2, 2), meta_err2,
                        )
                    elif still_running:
                        hs_pkg = ("running", None, None, None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                    else:
                        hs_pkg = ("failed", None, None, None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                except Exception as exc:
                    traceback.print_exc()
                    hs_pkg = ("failed", None, None, None, None, None, None, None, None, 0.0, f"exc:{exc!r}")
            else:
                hs_pkg = None
            if use_ddp:
                hs_list = [hs_pkg]
                dist.broadcast_object_list(hs_list, src=0)
                hs_pkg = hs_list[0]
            if hs_pkg[0] == "swapped":
                meta_pending = False
                (
                    _, ptr_fit_docs, val_eval_docs, seen_train_docs, excl2_l, act_toks2_new,
                    p_inc2_new, repo_ids2_new, sel_stats, meta_s, meta_err,
                ) = hs_pkg
                val_curve_docs = val_eval_docs[::max(1, len(val_eval_docs) // 64)][:64] if val_eval_docs else []
                seen_curve_docs = seen_train_docs[::max(1, len(seen_train_docs) // 64)][:64] if seen_train_docs else []
                if update_loader_plan:
                    active_train_tokens = act_toks2_new
                    p_inc = p_inc2_new
                    repo_ids = repo_ids2_new
                    train_excl_set = set(excl2_l)
                    resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                    epoch_cache.clear()
                if args.dyn_eval or args.rc_enable:
                    holdout_texts = _decode_docs_from_toks(ctok, toks, offs, val_eval_docs)
                if rank == 0:
                    print(f"[meta_hotswap] meta_s={meta_s:.1f}s err={meta_err} upd_loader={update_loader_plan} sel={sel_stats}", flush=True)
                return True
            if hs_pkg[0] == "failed":
                meta_pending = False
                meta_s, meta_err = hs_pkg[9], hs_pkg[10]
                if rank == 0:
                    print(f"[meta_hotswap] kept_intrinsic meta_s={meta_s:.1f}s err={meta_err}", flush=True)
            return False

        ptr_info = {"enabled": bool(args.ptr_enable), "saved": False}
        rc_info = {"status": "disabled" if not args.rc_enable else "pending"}
        screen_summary = None
        screen_curves = []
        next_pass_milestone = 1
        val_curve_docs = val_eval_docs[::max(1, len(val_eval_docs) // 64)][:64] if val_eval_docs else []
        seen_curve_docs = seen_train_docs[::max(1, len(seen_train_docs) // 64)][:64] if seen_train_docs else []
        head_fisher = None

        while True:
            step += 1
            stage_steps += 1
            total_tokens += cur_B * cur_T
            if step == 1:
                batch_cur = first_batch
                first_batch = None
            else:
                batch_cur = [loader.next(device) for _ in range(cur_grad_accum)]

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

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}(bm={cur_B_micro}x{cur_grad_accum})" if stage_steps == 25 else None
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
            )

            should_finalize_now = (not finalized_in_clock) and (
                (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )

            # Equal-steps / equal-tokens multi-epoch memorization curve (`500M`-tok steps in 60m; `1x..5x` in 8-arm screen)!
            did_curve_eval = False
            curve_unit_toks = (
                int(active_train_tokens)
                if screen_mode
                else max(1, int(args.curve_tok_step) if int(args.curve_tok_step) > 0 else int(active_train_tokens))
            )
            hit_tok_milestone = (curve_unit_toks > 0 and total_tokens >= next_pass_milestone * curve_unit_toks)
            hit_ref_step = (not screen_mode and bool(getattr(args, "sub10_proxy", 0)) and step in (2880, 3820))
            if (
                not should_finalize_now
                and not smoke_small
                and (hit_tok_milestone or hit_ref_step)
                and len(val_curve_docs) > 0
            ):
                did_curve_eval = True
                if hit_tok_milestone:
                    m_pass = int(total_tokens // curve_unit_toks)
                    next_pass_milestone = m_pass + 1
                else:
                    m_pass = f"step{step}"
                pass_equiv = round(float(total_tokens) / float(max(1, active_train_tokens)), 3)
                t_cv0 = time.perf_counter()
                model.set_dropout(0.0)
                model.eval()
                opt.sync_fp32_to_model(avg_mode="raw")
                ev_r = 0 if screen_mode else rank
                ev_w = 1 if screen_mode else world
                v_dc = FP.eval_trunk_bpb_decomp(model, ctok, toks, cats_mmap, offs, val_curve_docs, ev_r, ev_w)
                s_dc = FP.eval_trunk_bpb_decomp(model, ctok, toks, cats_mmap, offs, seen_curve_docs, ev_r, ev_w) if seen_curve_docs else v_dc
                model.train()
                loc_pt = {
                    "milestone": m_pass,
                    "pass": pass_equiv if not screen_mode else m_pass,
                    "step": step,
                    "tokens_M": round(total_tokens / 1e6, 2),
                    "arm": arm_spec["name"] if arm_spec is not None else "8gpu_full",
                    "seen_bpb": round(float(s_dc["total_bpb"]), 5),
                    "unseen_bpb": round(float(v_dc["total_bpb"]), 5),
                    "synth_bpb": round(float(v_dc["synth_bpb"]), 5),
                    "copy_bpb": round(float(v_dc["copy_bpb"]), 5),
                    "mem_gap": round(float(v_dc["total_bpb"]) - float(s_dc["total_bpb"]), 5),
                    "eval_s": round(time.perf_counter() - t_cv0, 2),
                }
                if screen_mode and use_ddp and world > 1:
                    gathered_pts = [None] * world
                    dist.all_gather_object(gathered_pts, loc_pt)
                    if rank == 0:
                        screen_curves.append({"pass": m_pass, "step": step, "arms": gathered_pts})
                        compact = [
                            (p["arm"], p["seen_bpb"], p["unseen_bpb"], p["mem_gap"], p["synth_bpb"], p["copy_bpb"])
                            for p in gathered_pts
                        ]
                        print(f"[screen_curve pass={m_pass}x step={step}] {compact}", flush=True)
                else:
                    if rank == 0:
                        screen_curves.append(loc_pt)
                        print(f"[mem_curve m={m_pass} pass={pass_equiv}x] {loc_pt}", flush=True)

            if should_finalize_now:
                if meta_pending:
                    _try_meta_hotswap(wait_s=0.05, update_loader_plan=False)
                model.set_dropout(0.0)
                model.eval()
                row_nu_raw = opt.sync_fp32_to_model(avg_mode="raw")
                has_ema_acc = bool(args.ema_enable and getattr(opt, "_ema_steps", 0) > 0)
                has_swa_acc = bool(args.swa_enable and getattr(opt, "_swa_steps", 0) > 0)
                has_swa_tight_acc = bool(args.swa_enable and getattr(opt, "_swa_tight_steps", 0) > 0)
                ev_r = 0 if screen_mode else rank
                ev_w = 1 if screen_mode else world

                t_ema0 = time.perf_counter()
                cand_modes = ["raw"]
                if has_ema_acc:
                    cand_modes.append("ema")
                if has_swa_acc:
                    cand_modes.append("swa")
                if has_swa_tight_acc:
                    cand_modes.append("swa_tight")
                if has_swa_acc:
                    cand_modes.append("swa_07")
                    cand_modes.append("swa_half")
                if has_ema_acc and has_swa_acc:
                    cand_modes.append("blend")

                mode_scores = {}
                mode_decomps = {}
                val_b = 0
                if len(val_eval_docs) > 0:
                    for m_name in cand_modes:
                        if m_name != "raw":
                            opt.sync_fp32_to_model(avg_mode=m_name)
                        dc_m = FP.eval_trunk_bpb_decomp(model, ctok, toks, cats_mmap, offs, val_eval_docs, ev_r, ev_w)
                        mode_decomps[m_name] = dc_m
                        mode_scores[m_name] = float(dc_m["total_bpb"])
                        if m_name == "raw":
                            val_b = int(dc_m["total_bytes"])
                else:
                    mode_scores["raw"] = 0.0
                    mode_decomps["raw"] = {"total_bpb": 0.0, "synth_bpb": 0.0, "copy_bpb": 0.0, "total_bytes": 0}

                seen_raw_dc = (
                    FP.eval_trunk_bpb_decomp(model, ctok, toks, cats_mmap, offs, seen_train_docs, ev_r, ev_w)
                    if (len(seen_train_docs) > 0 and len(cand_modes) == 1)
                    else None
                )
                if len(seen_train_docs) > 0 and seen_raw_dc is None:
                    opt.sync_fp32_to_model(avg_mode="raw")
                    seen_raw_dc = FP.eval_trunk_bpb_decomp(model, ctok, toks, cats_mmap, offs, seen_train_docs, ev_r, ev_w)

                best_mode = "raw"
                best_bpb = mode_scores["raw"]
                if val_b > 0:
                    for m_name in cand_modes[1:]:
                        if mode_scores[m_name] < best_bpb - 1e-5:
                            best_bpb = mode_scores[m_name]
                            best_mode = m_name
                row_nu_final = opt.sync_fp32_to_model(avg_mode=best_mode)
                if len(seen_train_docs) > 0:
                    seen_best_dc = (
                        seen_raw_dc
                        if best_mode == "raw"
                        else FP.eval_trunk_bpb_decomp(model, ctok, toks, cats_mmap, offs, seen_train_docs, ev_r, ev_w)
                    )
                else:
                    seen_best_dc = {"total_bpb": 0.0, "synth_bpb": 0.0, "copy_bpb": 0.0, "total_bytes": 0}
                    if seen_raw_dc is None:
                        seen_raw_dc = seen_best_dc

                best_dc = mode_decomps[best_mode]
                raw_dc = mode_decomps["raw"]
                ema_info = {
                    "enabled": bool(has_ema_acc or has_swa_acc or has_swa_tight_acc),
                    "mode": best_mode,
                    "used_ema": (best_mode != "raw"),
                    "scores": {k: round(v, 6) for k, v in mode_scores.items()},
                    "delta_bpb": round(best_bpb - mode_scores["raw"], 6),
                    "unseen_raw_bpb": round(float(raw_dc["total_bpb"]), 6),
                    "unseen_best_bpb": round(float(best_dc["total_bpb"]), 6),
                    "unseen_synth_bpb": round(float(best_dc["synth_bpb"]), 6),
                    "unseen_copy_bpb": round(float(best_dc["copy_bpb"]), 6),
                    "seen_raw_bpb": round(float(seen_raw_dc["total_bpb"]), 6),
                    "seen_best_bpb": round(float(seen_best_dc["total_bpb"]), 6),
                    "mem_gap_raw": round(float(raw_dc["total_bpb"]) - float(seen_raw_dc["total_bpb"]), 6),
                    "mem_gap_best": round(float(best_dc["total_bpb"]) - float(seen_best_dc["total_bpb"]), 6),
                    "ema_steps": int(getattr(opt, "_ema_steps", 0)),
                    "swa_steps": int(getattr(opt, "_swa_steps", 0)),
                    "swa_tight_steps": int(getattr(opt, "_swa_tight_steps", 0)),
                    "val_bytes": int(val_b),
                    "eval_s": round(time.perf_counter() - t_ema0, 2),
                }
                if rank == 0 and not screen_mode:
                    print(f"[avg_select] {ema_info}", flush=True)

                # Permanently fold factorized surface embeddings into `embed.weight` inside the clock (`0.0s` scoring overhead)
                model.fold_surface_embeddings()
                model.mark_weights_dirty()

                head_fisher = build_head_fisher_precond(
                    row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
                )

                # In 8-arm screen mode, gather all 8 arms' results & broadcast winning arm's folded weights to rank 0 IN CLOCK!
                if screen_mode:
                    loc_arm_summary = {
                        "rank": int(rank),
                        "arm": arm_spec["name"] if arm_spec is not None else f"rank{rank}",
                        "spec": arm_spec,
                        "steps": int(step),
                        "arm_tokens": int(total_tokens),
                        "passes": round(float(total_tokens) / max(1.0, float(active_train_tokens)), 3),
                        "best_mode": best_mode,
                        "best_val_bpb": round(float(best_bpb), 6),
                        "raw_val_bpb": round(float(mode_scores["raw"]), 6),
                        "synth_bpb": round(float(best_dc["synth_bpb"]), 6),
                        "copy_bpb": round(float(best_dc["copy_bpb"]), 6),
                        "raw_synth_bpb": round(float(raw_dc["synth_bpb"]), 6),
                        "raw_copy_bpb": round(float(raw_dc["copy_bpb"]), 6),
                        "seen_raw_bpb": round(float(seen_raw_dc["total_bpb"]), 6),
                        "seen_best_bpb": round(float(seen_best_dc["total_bpb"]), 6),
                        "mem_gap_raw": round(float(raw_dc["total_bpb"]) - float(seen_raw_dc["total_bpb"]), 6),
                        "mem_gap_best": round(float(best_dc["total_bpb"]) - float(seen_best_dc["total_bpb"]), 6),
                        "scores": {k: round(v, 6) for k, v in mode_scores.items()},
                    }
                    if use_ddp and world > 1:
                        all_arms = [None] * world
                        dist.all_gather_object(all_arms, loc_arm_summary)
                        best_arm_rank = min(
                            range(world),
                            key=lambda r_i: (
                                float(all_arms[r_i]["best_val_bpb"]) if val_b > 0 else 0.0,
                                r_i,
                            ),
                        )
                        if best_arm_rank != 0:
                            sd_cur = model.state_dict()
                            for k_sd in sorted(sd_cur.keys()):
                                t_sd = sd_cur[k_sd]
                                if t_sd.is_contiguous():
                                    dist.broadcast(t_sd, src=best_arm_rank)
                                else:
                                    buf_sd = t_sd.contiguous()
                                    dist.broadcast(buf_sd, src=best_arm_rank)
                                    t_sd.copy_(buf_sd)
                            head_fisher = head_fisher.contiguous()
                            dist.broadcast(head_fisher, src=best_arm_rank)
                            model.mark_weights_dirty()
                        ema_info = dict(ema_info)
                        ema_info["winning_arm_rank"] = int(best_arm_rank)
                        ema_info["winning_arm"] = all_arms[best_arm_rank]["arm"]
                        ema_info["winning_val_bpb"] = all_arms[best_arm_rank]["best_val_bpb"]
                        screen_summary = {
                            "winning_rank": int(best_arm_rank),
                            "winning_arm": all_arms[best_arm_rank]["arm"],
                            "active_train_tokens": int(active_train_tokens),
                            "arms": all_arms,
                            "curves": screen_curves,
                        }
                        if rank == 0:
                            for ar in all_arms:
                                print(f"[groupb_arm] {ar}", flush=True)
                            print(
                                f"[groupb_winner] rank={best_arm_rank} arm={all_arms[best_arm_rank]['arm']} "
                                f"val_bpb={all_arms[best_arm_rank]['best_val_bpb']:.6f} "
                                f"(delta_vs_ctrl={all_arms[best_arm_rank]['best_val_bpb'] - all_arms[0]['best_val_bpb']:+.6f})",
                                flush=True,
                            )
                    else:
                        screen_summary = {
                            "winning_rank": 0,
                            "winning_arm": loc_arm_summary["arm"],
                            "active_train_tokens": int(active_train_tokens),
                            "arms": [loc_arm_summary],
                            "curves": screen_curves,
                        }
                        if rank == 0:
                            print(f"[groupb_arm] {loc_arm_summary}", flush=True)

                smoke_mode = 0 < args.max_steps <= 16
                if args.dyn_eval and not screen_mode:
                    dyn_cfg, dyn_info = calibrate_dynamic_eval(
                        model, ctok, head_fisher, holdout_texts,
                        seq_len=T_final, dyn_chunk=args.dyn_chunk,
                        device=device, rank=rank, world=world, use_ddp=use_ddp,
                        smoke_mode=smoke_mode,
                    )
                ptr_mod_saved = None
                if args.ptr_enable and not screen_mode:
                    eff_ptr_steps = min(int(args.ptr_steps), 20) if (smoke_mode and device.type != "cuda") else int(args.ptr_steps)
                    ptr_raw, ptr_info = FP.fit(
                        model, ctok, toks, cats_mmap, offs, tagger,
                        rank, world, args.seed, ptr_fit_docs, val_eval_docs,
                        args.out, n_steps=eff_ptr_steps, force_save=bool(args.ptr_force_save),
                        dyn_cfg=dyn_cfg, head_fisher=head_fisher,
                    )
                    if ptr_info.get("saved", False):
                        ptr_mod_saved = ptr_raw.eval()
                if args.rc_enable and not screen_mode:
                    dyn_cfg, rc_info = calibrate_rendercopy(
                        model, ctok, head_fisher, dyn_cfg, ptr_mod_saved, holdout_texts,
                        seq_len=T_final, device=device, rank=rank, world=world, use_ddp=use_ddp,
                        n_steps=int(args.rc_steps), seed=args.seed, smoke_mode=smoke_mode,
                    )
                finalized_in_clock = True

            go = clock.stop()

            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (not go)
                or should_finalize_now
                or did_curve_eval
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (args.max_steps == 0 and est_tot >= max(0.0, step_budget_s - 25.0))
            )
            if near_boundary:
                if rank == 0:
                    ctrl_t[0] = float(clock.total())
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t.item())
                if step > last_sync_step and (not should_finalize_now) and (not did_curve_eval):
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
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}/ga{cur_grad_accum}) "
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
                    "B_micro": cur_B_micro,
                    "grad_accum": cur_grad_accum,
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
                    ep_next, frac_next = loader.cursor_state(stage_steps * cur_grad_accum)
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1,
                        "T": cur_T,
                        "B": cur_B,
                        "B_micro": cur_B_micro,
                        "grad_accum": cur_grad_accum,
                        "steps": stage_steps,
                        "end_s": round(elapsed_s, 2),
                        "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                        "handoff": (int(ep_next), round(float(frac_next), 4)),
                    })
                    loader.stop()

                    # Hot-swap completed background `AsyncMetadataScanner` plan at stage boundary (`~2ms`)!
                    if meta_pending:
                        _try_meta_hotswap(wait_s=0.25)

                    cur_stage_idx += 1
                    cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                    cur_B_micro, cur_grad_accum = _stage_micro(cur_T, cur_B)
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B_micro, opt_rank, opt_world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                    )
                    if rank == 0:
                        print(
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B}(bm={cur_B_micro}x{cur_grad_accum}) "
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
            model.set_dropout(0.0)
            model.eval()
            row_nu_final = opt.sync_fp32_to_model(avg_mode="raw")
            model.fold_surface_embeddings()
            model.mark_weights_dirty()
            head_fisher = build_head_fisher_precond(
                row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
            )

        # Release `/dev/shm` memmaps across all ranks and tear down NCCL BEFORE rank-0 checkpoint disk I/O!
        toks = cats_mmap = None
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
            _cleanup_retok_dir(retok_tmp_dir, rank)
            retok_tmp_dir = None
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        else:
            _cleanup_retok_dir(retok_tmp_dir, rank)
            retok_tmp_dir = None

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
                    "surface_emb": surf_stats,
                    "selection": sel_stats,
                    "ema": ema_info,
                    "groupb_screen": screen_summary,
                    "mem_curves": screen_curves if not screen_mode else None,
                    "switchout": switchout_stats,
                    "lexpeer": lexpeer_stats,
                    "pointer": ptr_info,
                    "rendercopy": rc_info,
                    "dyn_calibration": dyn_info,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                f"stages={stage_log} avg={ema_info} dyn={dyn_info.get('status')} ptr={ptr_info} rc={rc_info}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if meta_scanner is not None:
            meta_scanner.close()
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        _cleanup_retok_dir(retok_tmp_dir, rank)
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()
