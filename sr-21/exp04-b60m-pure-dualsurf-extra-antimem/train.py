"""Gen-10 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Inter-Layer Fused IsoCTW U-GAU
+ `IsoHomoCopyTikTok` + Compile-Away `DualSurface` + 396-CTA Branchless BF16 SMEM `HomoConj-CE` + Sync-Free `TF-MTP-{2,3}`
+ Zero-Padding 2-Bucket ZeRO-1 `ShardedSplitMuonH` + Horizon-b2 SDE Critical-Batch
+ Runtime Schema-Isomorphic Curated `/data/train/extra` Anti-Memorization Curriculum + Trajectory SWA (`sr-21/exp04`).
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
import codecs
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
import zlib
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
    ap.add_argument("--use_attn_sink", type=int, default=0)
    ap.add_argument("--use_recency", type=int, default=1)
    ap.add_argument("--use_lexsym_init", type=int, default=1)
    ap.add_argument("--s_iso_init", type=float, default=0.25)
    ap.add_argument("--ctw0_diag_init", type=float, default=0.5)
    ap.add_argument("--ctw0_bias_init", type=float, default=-2.0)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)
    # Compile-Away DualSurface (`sr-51/surface-embedding@67f5c8c` + `nanotb/213`) + Anti-Memorization Regularizers
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--wd_emb", type=float, default=0.0)
    ap.add_argument("--emb_dropout", type=float, default=0.0)
    ap.add_argument("--head_dropout", type=float, default=0.0)
    # Selective-Compute DT-SqrtMoE (`--moe_n_experts 0` = pure dense SwiGLU per `DEAD_ENDS.md` 1.10 & `exp03`)
    ap.add_argument("--moe_n_experts", type=int, default=0)
    ap.add_argument("--moe_mlp_dim", type=int, default=1024)
    ap.add_argument("--moe_start_layer", type=int, default=-1)
    ap.add_argument("--moe_target_load", type=float, default=0.25)
    ap.add_argument("--moe_drop", type=float, default=0.08)
    ap.add_argument("--moe_gate_delta", type=float, default=0.10)
    ap.add_argument("--moe_beta_init", type=float, default=0.5835)
    ap.add_argument("--moe_eta_beta", type=float, default=0.01)
    ap.add_argument("--router_wd", type=float, default=0.01)
    # Progressive Native-32K Schedule (`stage3_double=0`: `16Kx16 -> 32Kx8`) + Linear WSD (`0.78`) + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.12)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=35)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--cooldown_shape", type=str, default="linear")
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--b2_cooldown", type=float, default=0.988)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--fball_final_scale", type=float, default=1.0)
    ap.add_argument("--emb_fball_scale", type=float, default=1.0)
    # Two-Stage Zero-Stall Runtime Schema-Isomorphic `/data/train/extra/*` Curriculum -> 100% `/data/train` Cooldown
    ap.add_argument("--extra_a_enable", type=int, default=1)
    ap.add_argument("--extra_rel_weight", type=float, default=0.55)
    ap.add_argument("--extra_cooldown_start", type=float, default=0.78)
    ap.add_argument("--extra_max_docs", type=int, default=42000)
    ap.add_argument("--extra_timeout_s", type=float, default=350.0)
    # TM-SARS + Disjoint GoldenPartTile Multi-Window FFD (`ctx_warmup=8192`) + Rotated-Prefix Orphan Copy Damping
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=0)
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.82)
    ap.add_argument("--repo_alpha", type=float, default=0.45)
    ap.add_argument("--res0_rel", type=float, default=0.25)
    ap.add_argument("--dup_rel", type=float, default=0.25)
    ap.add_argument("--meta_timeout_s", type=float, default=600.0)
    ap.add_argument("--sub10_proxy", type=int, default=0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`) + Runtime SystemBodyMacro
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--use_system_macros", type=int, default=1)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=150.0)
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
    ap.add_argument("--anneal_start", type=float, default=0.65)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--conf_beta_max", type=float, default=0.0)
    ap.add_argument("--conf_copy_safe", type=int, default=1)
    ap.add_argument("--z_loss_c", type=float, default=0.0)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Trajectory-Wide Euclidean/Spherical/LAWA SWA + Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--ema_enable", type=int, default=0)
    ap.add_argument("--ema_start", type=float, default=0.80)
    ap.add_argument("--ema_decay", type=float, default=0.985)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.80)
    ap.add_argument("--swa_snaps", type=int, default=24)
    ap.add_argument("--bema_enable", type=int, default=0)
    ap.add_argument("--mem_eval_enable", type=int, default=1)
    ap.add_argument("--mem_milestones_m", type=str, default="260,520,780,1500,2500")
    ap.add_argument("--static_temp_cal", type=int, default=1)
    ap.add_argument("--val_eval_docs", type=int, default=48)
    ap.add_argument("--target_train_wall", type=float, default=3455.0)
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
max_lines = int(sys.argv[4]) if len(sys.argv) > 4 else 0
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')
re_lang = re.compile(rb'"language"\s*:\s*"([^"]*)"')
re_src = re.compile(rb'"task_source"\s*:\s*"([^"]*)"')

def iter_chunks(file_path):
    pigz_bin = shutil.which("pigz") or shutil.which("igzip")
    if pigz_bin:
        p = subprocess.Popen([pigz_bin, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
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
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip", buffer_size=16777216) as s:
            while True:
                buf = s.read(4194304)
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
def _clean(m):
    return m.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if m else ""

def emit_hdr(hdr):
    idx = hdr.find(b'"text":')
    if idx > 0:
        hdr = hdr[:idx]
    mr = re_res.search(hdr)
    mk = re_repo.search(hdr) or re_repo2.search(hdr)
    mi = re_inst.search(hdr)
    ml = re_lang.search(hdr)
    ms = re_src.search(hdr)
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rows.append(f"{rv}\t{_clean(mk)}\t{_clean(mi)}\t{_clean(ml).lower()}\t{_clean(ms).lower()}\n")

if fast_ok:
    need_hdr = True
    hdr_buf = bytearray()
    for chunk in iter_chunks(path):
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        if max_lines > 0 and len(rows) >= max_lines:
            hdr_buf.clear()
            break
        pos = 0
        clen = len(chunk)
        while pos < clen:
            if max_lines > 0 and len(rows) >= max_lines:
                hdr_buf.clear()
                break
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
        if max_lines > 0 and len(rows) >= max_lines:
            line_buf.clear()
            break
        pos = 0
        while True:
            if max_lines > 0 and len(rows) >= max_lines:
                line_buf.clear()
                break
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
                lk = str(d.get("language") or "").replace("\t", " ").replace("\n", " ").lower()
                sk = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ").lower()
                rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\t{sk}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        lk = str(d.get("language") or "").replace("\t", " ").replace("\n", " ").lower()
        sk = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ").lower()
        rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\t{sk}\n")

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""

class AsyncMetadataScanner:
    """Rank-0 child-process streaming metadata scanner overlapped with BPE fit & parallel retokenization."""

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 110.0, max_lines: int = 0):
        self.split_dir = split_dir
        self.expected_n = int(expected_n)
        self.max_lines = int(max_lines)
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
                [sys.executable, "-I", "-c", _META_WORKER_CODE, path, self._tmp_path, str(self.timeout_s), str(self.max_lines)],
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
            langs = [""] * self.expected_n
            srcs = [""] * self.expected_n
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
                        if len(parts) >= 5:
                            langs[n_read] = parts[3]
                            srcs[n_read] = parts[4]
                    n_read += 1
            req_n = min(self.expected_n, self.max_lines) if self.max_lines > 0 else self.expected_n
            if n_read != req_n:
                self.error = f"count_mismatch:{n_read}!={req_n}"
                self.cleanup_tmp()
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts, langs, srcs)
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


class _ConcatMemmap:
    """Zero-copy virtual 1D concatenation of base `/data/train` and `/data/train/extra/a` memmaps."""

    def __init__(self, a: np.ndarray, b: np.ndarray):
        self.a = a
        self.b = b
        self.na = int(len(a))
        self.nb = int(len(b))
        self.n = self.na + self.nb
        self.dtype = a.dtype
        self.shape = (self.n,)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.n)
            if step != 1:
                raise ValueError("_ConcatMemmap only supports step=1 slices")
            if stop <= start:
                return self.a[0:0]
            if stop <= self.na:
                return self.a[start:stop]
            if start >= self.na:
                return self.b[start - self.na : stop - self.na]
            return np.concatenate((self.a[start : self.na], self.b[0 : stop - self.na]))
        i = int(idx)
        if i < 0:
            i += self.n
        if i < self.na:
            return self.a[i]
        return self.b[i - self.na]


_EXTRA_A_WORKER_CTX = None
_RE_EMPTY_FINISH_STR = re.compile(r'"name":\s*"finish",\s*"arguments":\s*\{\s*\}')
_RE_TC_BLOCK_B = re.compile(rb"<tool_call>\s*\{(.*?)\}\s*</tool_call>", re.DOTALL)
_RE_TC_NAME_B = re.compile(rb'"name"\s*:\s*"([^"]+)"')


def _canon_repo_keys(rk: str) -> set[str]:
    """Canonicalizes `org/repo`, `org__repo__ver`, `org_repo`, and `path:repo` for leak-free cross-corpus matching."""
    s = str(rk or "").strip().lower()
    if not s:
        return set()
    if s.startswith("path:"):
        tail = s[5:].strip("/ ")
        return {f"path:{tail}"} if tail else set()
    if "__" in s:
        parts = [p for p in s.split("__") if p]
        if len(parts) >= 2:
            full = f"{parts[0]}_{parts[1]}"
            out = {full}
            if len(parts[1]) >= 3:
                out.add(f"path:{parts[1]}")
            return out
    if "/" in s:
        parts = [p for p in s.split("/") if p]
        if len(parts) >= 2:
            full = f"{parts[-2]}_{parts[-1]}"
            out = {full}
            if len(parts[-1]) >= 3:
                out.add(f"path:{parts[-1]}")
            return out
        s = parts[0] if parts else ""
    if not s:
        return set()
    out = {s}
    if "_" in s:
        tail = s.split("_", 1)[1]
        if len(tail) >= 3:
            out.add(f"path:{tail}")
    elif len(s) >= 3:
        out.add(f"path:{s}")
    return out


def _extra_a_encode_batch(lines_batch):
    ctok, tagger = _EXTRA_A_WORKER_CTX
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    bos_str = "<|begin_of_text|>"
    eos_str = "<|end_of_text|>"
    tok_parts = []
    cat_parts = []
    lens = []
    phs = []
    shs = []
    res_list = []
    meta_rows = []
    for item in lines_batch:
        if isinstance(item, tuple):
            sub_tag, raw_line = item
        else:
            sub_tag, raw_line = "extra", item
        if not raw_line:
            continue
        try:
            d = json.loads(raw_line)
        except Exception:
            continue
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        if rvi != 1:
            continue
        txt = d.get("text")
        if not txt or "<think>" not in txt:
            continue
        if txt.startswith(bos_str):
            txt = txt[len(bos_str):]
        if txt.endswith(eos_str):
            txt = txt[:-len(eos_str)]
        if not txt:
            continue
        rk = str(d.get("repo_key") or d.get("repo") or "").strip().lower()
        if not rk:
            rk = _extract_repo_name_str(txt)
        # Align `/workspace/<short_repo>` -> `/workspace/<org>__<short_repo>__1.0` when repo_key is `<org>_<short_repo>`
        if rk and "_" in rk and "__" not in rk and "/" not in rk and not rk.startswith("path:"):
            org_p, repo_p = rk.split("_", 1)
            if org_p and repo_p and f"/workspace/{repo_p}" in txt and f"/workspace/{org_p}__{repo_p}" not in txt:
                txt = re.sub(
                    rf"/workspace/{re.escape(repo_p)}(?![A-Za-z0-9_.\-])",
                    f"/workspace/{org_p}__{repo_p}__1.0",
                    txt,
                )
        has_empty_finish = ("\"finish\"" in txt) and (_RE_EMPTY_FINISH_STR.search(txt) is not None)
        ids_u16 = ctok.encode_u16(txt)
        nb = int(len(ids_u16))
        n_i = nb + 2
        arr = np.empty(n_i, dtype=np.uint16)
        arr[0] = bos_id
        if nb:
            arr[1 : 1 + nb] = ids_u16
        arr[n_i - 1] = eos_id
        ids_no_eos = np.asarray(arr[: n_i - 1], dtype=np.int64)
        c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
        if has_empty_finish and n_i > 4:
            # Mask trailing empty `finish` `"arguments": {}` (`cat=6/7` -> `cat=1`) so we never train `p("}" | "arguments: {") -> 1`
            tail_lo = max(0, n_i - 96)
            j_hi = -1
            for k_idx in range(n_i - 1, tail_lo - 1, -1):
                cv = int(c_arr[k_idx])
                if cv == 6 or cv == 7:
                    j_hi = k_idx
                    break
            if j_hi >= 0:
                j_lo = j_hi
                while j_lo > tail_lo and int(c_arr[j_lo - 1]) in (6, 7):
                    j_lo -= 1
                if (j_hi - j_lo + 1) <= 6:
                    c_arr[j_lo : j_hi + 1] = 1
        ph, sh = _compute_doc_hashes_arr(arr, tagger)

        ik = str(d.get("instance_id") or "").strip()
        lk = str(d.get("language") or "").strip().lower()
        sk = str(d.get("task_source") or f"extra_{sub_tag}").strip().lower()

        tok_parts.append(arr)
        cat_parts.append(c_arr)
        lens.append(n_i)
        phs.append(int(ph))
        shs.append(int(sh))
        res_list.append(rvi)
        meta_rows.append((rk, ik, lk, sk, sub_tag))
    if not lens:
        return b"", b"", [], [], [], [], []
    return (
        np.concatenate(tok_parts).tobytes(),
        np.concatenate(cat_parts).tobytes(),
        lens,
        phs,
        shs,
        res_list,
        meta_rows,
    )


def _iter_gz_lines(gz_path: str):
    decomp = shutil.which("pigz") or shutil.which("igzip") or shutil.which("gzip")
    if decomp:
        p = subprocess.Popen([decomp, "-dc", gz_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            assert p.stdout is not None
            for raw in p.stdout:
                yield raw
            if p.wait() == 0:
                return
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if p.stdout is not None:
                p.stdout.close()
    import gzip
    with gzip.open(gz_path, "rb") as f_gz:
        for raw in f_gz:
            yield raw


def _probe_gz_schema_signature(gz_path: str, probe_n: int = 16):
    n_lines = 0
    n_res1 = 0
    n_think = 0
    n_non_py = 0
    tot_bytes = 0
    tool_counts = collections.Counter()
    for raw in _iter_gz_lines(gz_path):
        if not raw:
            continue
        try:
            d = json.loads(raw)
        except Exception:
            continue
        n_lines += 1
        rv = d.get("resolved")
        if rv is True or rv == 1:
            n_res1 += 1
        lang = str(d.get("language") or "").strip().lower()
        if lang and lang not in ("python", "py"):
            n_non_py += 1
        txt_b = str(d.get("text") or "").encode("utf-8", errors="ignore")
        tot_bytes += len(txt_b)
        if b"<think>" in txt_b:
            n_think += 1
        for m_tc in _RE_TC_BLOCK_B.finditer(txt_b):
            m_nm = _RE_TC_NAME_B.search(m_tc.group(1)[:160])
            if m_nm:
                tool_counts[m_nm.group(1).decode("utf-8", errors="ignore")] += 1
        if n_lines >= probe_n:
            break
    return {
        "n_lines": n_lines,
        "n_res1": n_res1,
        "think_rate": (n_think / float(max(1, n_lines))),
        "non_py_rate": (n_non_py / float(max(1, n_lines))),
        "avg_bytes": (tot_bytes / float(max(1, n_lines))),
        "tool_counts": tool_counts,
    }


def _discover_extra_subsets_runtime(train_dir: str, probe_n: int = 16):
    """Zero-hardcode runtime schema-isomorphism discovery across `<train_dir>/extra/*/sessions.jsonl.gz`."""
    real_train = os.path.realpath(train_dir)
    extra_root = os.path.join(train_dir, "extra")
    if not os.path.isdir(extra_root):
        return [], {}
    real_extra = os.path.realpath(extra_root)
    if not real_extra.startswith(real_train + os.sep):
        return [], {}

    train_gz = os.path.join(train_dir, "sessions.jsonl.gz")
    ref_tools = set()
    req_think = True
    if os.path.isfile(train_gz) and os.path.realpath(train_gz).startswith(real_train + os.sep):
        ref_sig = _probe_gz_schema_signature(train_gz, probe_n=probe_n)
        if ref_sig["n_lines"] > 0:
            req_think = ref_sig["think_rate"] >= 0.50
            ref_tools = set(ref_sig["tool_counts"].keys())

    kept = []
    probe_report = {}
    for sub_name in sorted(os.listdir(extra_root)):
        cand = os.path.join(extra_root, sub_name, "sessions.jsonl.gz")
        if not os.path.isfile(cand):
            continue
        real_cand = os.path.realpath(cand)
        if not real_cand.startswith(real_train + os.sep):
            continue
        sig = _probe_gz_schema_signature(cand, probe_n=probe_n)
        tot_tc = sum(sig["tool_counts"].values())
        in_ref_tc = sum(v for k, v in sig["tool_counts"].items() if k in ref_tools) if ref_tools else tot_tc
        tool_match = (in_ref_tc / float(max(1, tot_tc))) if tot_tc > 0 else 0.0
        ok = (
            sig["n_lines"] > 0
            and sig["n_res1"] >= 1
            and (not req_think or sig["think_rate"] >= 0.75)
            and (not ref_tools or (tot_tc > 0 and tool_match >= 0.85))
        )
        probe_report[sub_name] = {
            "kept": bool(ok),
            "res1": f"{sig['n_res1']}/{sig['n_lines']}",
            "think": round(sig["think_rate"], 2),
            "tool_match": round(tool_match, 3),
            "non_py": round(sig["non_py_rate"], 2),
        }
        if ok:
            est_res1 = 0
            st_path = os.path.join(extra_root, sub_name, "stats.json")
            if os.path.isfile(st_path) and os.path.realpath(st_path).startswith(real_train + os.sep):
                try:
                    with open(st_path, "r", encoding="utf-8") as sf:
                        st_obj = json.load(sf)
                    est_res1 = int(st_obj.get("resolved") or 0)
                except Exception:
                    est_res1 = 0
            if est_res1 <= 0:
                gz_bytes = max(1, os.path.getsize(cand))
                res_rate = sig["n_res1"] / float(max(1, sig["n_lines"]))
                est_docs = gz_bytes / max(1024.0, sig["avg_bytes"] * 0.22)
                est_res1 = max(100, int(round(est_docs * res_rate)))
            probe_report[sub_name]["est_res1"] = int(est_res1)
            kept.append((-sig["non_py_rate"], -sig["avg_bytes"], sub_name, cand, int(est_res1)))
    kept.sort()
    return [(sub_name, cand, est_res1) for _, _, sub_name, cand, est_res1 in kept], probe_report


def _compute_waterfill_u32_thresholds(spec_items, max_docs: int) -> dict:
    """Water-filling uniform CRC32 keep thresholds so every subset scans byte-0..EOF (zero tail-language truncation)."""
    if max_docs <= 0 or not spec_items:
        return {it[0]: 0xFFFFFFFF for it in spec_items}
    tot_est = sum(max(1, int(it[2])) for it in spec_items)
    if tot_est <= max_docs:
        return {it[0]: 0xFFFFFFFF for it in spec_items}
    order = sorted(spec_items, key=lambda it: int(it[2]))
    rem_budget = float(max_docs)
    rem_k = len(order)
    thresh = {}
    for sub_name, _, est_r1 in order:
        est_f = float(max(1, int(est_r1)))
        fair = rem_budget / float(max(1, rem_k))
        if est_f <= fair:
            thresh[sub_name] = 0xFFFFFFFF
            rem_budget = max(0.0, rem_budget - est_f)
        else:
            p = min(1.0, max(1e-5, (fair * 1.02) / est_f))
            thresh[sub_name] = int(min(0xFFFFFFFF, round(p * 4294967295.0)))
            rem_budget = max(0.0, rem_budget - fair)
        rem_k -= 1
    return thresh


def _run_extra_a_worker(argv):
    global _EXTRA_A_WORKER_CTX
    train_dir = argv[0]
    tok_json_path = argv[1]
    out_dir = argv[2]
    max_docs = int(argv[3])
    timeout_s = float(argv[4])
    t0 = time.perf_counter()
    soft_budget_s = max(2.0, timeout_s - 25.0) if timeout_s > 35.0 else max(1.0, timeout_s * 0.85)
    ready_path = os.path.join(out_dir, "extra_ready.json")
    try:
        spec_items, probe_report = _discover_extra_subsets_runtime(train_dir, probe_n=16)
        t_probe_s = round(time.perf_counter() - t0, 2)
        if not spec_items:
            raise RuntimeError("no schema-isomorphic extra subsets discovered")
        u32_keep_map = _compute_waterfill_u32_thresholds(spec_items, max_docs)
        ctok = M.CopyTikTok.load(tok_json_path)
        tagger = ToolArgsTokenTagger(ctok)
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        eff_w = 1 if (0 < max_docs <= 160) else min(12, max(2, n_cpu // 8))

        tok_path = os.path.join(out_dir, "extra_toks.u16")
        cat_path = os.path.join(out_dir, "extra_cats.u8")
        all_lens = []
        all_phs = []
        all_shs = []
        all_res = []
        repos, insts, langs, srcs = [], [], [], []
        sub_counts = {}

        def _batch_gen():
            ring = [
                [sub_tag, _iter_gz_lines(gz_path), int(u32_keep_map.get(sub_tag, 0xFFFFFFFF))]
                for sub_tag, gz_path, _ in spec_items
            ]
            buf = []
            seen = 0
            line_burst = 512
            try:
                while ring:
                    if time.perf_counter() - t0 > soft_budget_s or (0 < max_docs <= seen):
                        break
                    nxt_ring = []
                    for sub_tag, it, u32_thr in ring:
                        if time.perf_counter() - t0 > soft_budget_s or (0 < max_docs <= seen):
                            nxt_ring.append([sub_tag, it, u32_thr])
                            continue
                        raw_scanned = 0
                        exhausted = False
                        while raw_scanned < line_burst:
                            try:
                                raw_l = next(it)
                            except StopIteration:
                                exhausted = True
                                break
                            raw_scanned += 1
                            hd = raw_l[:260]
                            if (
                                (b'"resolved": 1' not in hd)
                                and (b'"resolved":1' not in hd)
                                and (b'"resolved": true' not in hd)
                                and (b'"resolved":true' not in hd)
                            ):
                                continue
                            if u32_thr < 0xFFFFFFFF and (zlib.crc32(raw_l[:320]) & 0xFFFFFFFF) > u32_thr:
                                continue
                            buf.append((sub_tag, raw_l))
                            seen += 1
                            if len(buf) >= 64:
                                yield buf
                                buf = []
                            if 0 < max_docs <= seen or (time.perf_counter() - t0 > soft_budget_s):
                                break
                        if not exhausted:
                            nxt_ring.append([sub_tag, it, u32_thr])
                    ring = nxt_ring
                if buf:
                    yield buf
            finally:
                for _, it, _ in ring:
                    try:
                        it.close()
                    except Exception:
                        pass

        _EXTRA_A_WORKER_CTX = (ctok, tagger)
        try:
            with open(tok_path, "wb") as f_t, open(cat_path, "wb") as f_c:
                if eff_w > 1:
                    mp_ctx = multiprocessing.get_context("fork")
                    pool = mp_ctx.Pool(processes=eff_w)
                    try:
                        for tb, cb, ls, ps, ss, rs, mrs in pool.imap(_extra_a_encode_batch, _batch_gen(), chunksize=1):
                            if ls:
                                f_t.write(tb)
                                f_c.write(cb)
                                all_lens.extend(ls)
                                all_phs.extend(ps)
                                all_shs.extend(ss)
                                all_res.extend(rs)
                                for rk, ik, lk, sk, stg in mrs:
                                    repos.append(rk)
                                    insts.append(ik)
                                    langs.append(lk)
                                    srcs.append(sk)
                                    sub_counts[stg] = sub_counts.get(stg, 0) + 1
                            if time.perf_counter() - t0 > timeout_s:
                                break
                    finally:
                        pool.terminate()
                        pool.join()
                else:
                    for batch_l in _batch_gen():
                        tb, cb, ls, ps, ss, rs, mrs = _extra_a_encode_batch(batch_l)
                        if ls:
                            f_t.write(tb)
                            f_c.write(cb)
                            all_lens.extend(ls)
                            all_phs.extend(ps)
                            all_shs.extend(ss)
                            all_res.extend(rs)
                            for rk, ik, lk, sk, stg in mrs:
                                repos.append(rk)
                                insts.append(ik)
                                langs.append(lk)
                                srcs.append(sk)
                                sub_counts[stg] = sub_counts.get(stg, 0) + 1
        finally:
            _EXTRA_A_WORKER_CTX = None

        n_docs = len(all_lens)
        if n_docs == 0:
            raise RuntimeError("extra worker produced 0 documents")
        lens_arr = np.asarray(all_lens, dtype=np.int64)
        ends = np.cumsum(lens_arr)
        starts = np.empty_like(ends)
        starts[0] = 0
        if n_docs > 1:
            starts[1:] = ends[:-1]
        offs_ex = np.stack([starts, ends], axis=1)
        total_toks = int(ends[-1])
        np.save(os.path.join(out_dir, "extra_offs.npy"), offs_ex)
        np.save(os.path.join(out_dir, "extra_ph.npy"), np.asarray(all_phs, dtype=np.uint64))
        np.save(os.path.join(out_dir, "extra_sh.npy"), np.asarray(all_shs, dtype=np.uint64))
        np.save(os.path.join(out_dir, "extra_res.npy"), np.asarray(all_res, dtype=np.int8))
        with open(os.path.join(out_dir, "extra_meta.json"), "w", encoding="utf-8") as fm:
            json.dump({"repos": repos, "insts": insts, "langs": langs, "srcs": srcs}, fm)
        info = {
            "status": "ok",
            "n_docs": int(n_docs),
            "total_toks": int(total_toks),
            "discovered": [it[0] for it in spec_items],
            "probe_s": t_probe_s,
            "subsets": sub_counts,
            "workers": int(eff_w),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    except BaseException as exc:
        info = {
            "status": "error",
            "error": repr(exc),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    tmp_p = ready_path + f".tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as fr:
        json.dump(info, fr)
    os.replace(tmp_p, ready_path)


def _has_extra_candidates(train_dir: str) -> bool:
    """Fast `<1ms` existence & path-confinement check (`realpath` strictly inside `train_dir`, `dev_access == 0`)."""
    real_train = os.path.realpath(train_dir)
    extra_root = os.path.join(train_dir, "extra")
    if not os.path.isdir(extra_root):
        return False
    if not os.path.realpath(extra_root).startswith(real_train + os.sep):
        return False
    for sub in sorted(os.listdir(extra_root)):
        cand = os.path.join(extra_root, sub, "sessions.jsonl.gz")
        if os.path.isfile(cand) and os.path.realpath(cand).startswith(real_train + os.sep):
            return True
    return False


class AsyncExtraAStreamer:
    """Rank-0 isolated subprocess streamer for runtime-discovered `/data/train/extra/*` (`0` CUDA/NCCL fork risk, `0.000s` GPU stall)."""

    def __init__(self, train_dir: str, tok_json_path: str, out_dir: str, max_docs: int = 0, timeout_s: float = 350.0):
        self.out_dir = out_dir
        self.ready_path = os.path.join(out_dir, "extra_ready.json")
        self.enabled = _has_extra_candidates(train_dir)
        self._t0 = time.perf_counter()
        self._proc = None
        self.result = None
        self.elapsed_s = None
        self.error = None
        if self.enabled:
            self._proc = subprocess.Popen(
                [
                    sys.executable, "-u", os.path.abspath(__file__),
                    "--_extra_a_worker", train_dir, tok_json_path, out_dir, str(int(max_docs)), str(float(timeout_s)),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def poll_ready(self, wait_s: float = 0.0):
        if not self.enabled:
            return "disabled", None
        if os.path.isfile(self.ready_path):
            try:
                with open(self.ready_path, "r", encoding="utf-8") as fr:
                    info = json.load(fr)
                if info.get("status") == "ok":
                    return "ok", info
                return "error", info
            except Exception as exc:
                return "error", {"error": repr(exc)}
        if self._proc is not None and wait_s > 0.0 and self._proc.poll() is None:
            try:
                self._proc.wait(timeout=float(wait_s))
            except subprocess.TimeoutExpired:
                return "running", None
            if os.path.isfile(self.ready_path):
                try:
                    with open(self.ready_path, "r", encoding="utf-8") as fr:
                        info = json.load(fr)
                    return ("ok" if info.get("status") == "ok" else "error"), info
                except Exception as exc:
                    return "error", {"error": repr(exc)}
        if self._proc is not None and self._proc.poll() is None:
            return "running", None
        return "error", {"error": "worker_exited_without_ready"}

    def try_join(self, max_wait_s: float = 0.0, force_kill: bool = False):
        if not self.enabled:
            return None, 0.0, "disabled"
        if self.result is not None:
            return self.result, float(self.elapsed_s or 0.0), None
        if self.error is not None:
            return None, time.perf_counter() - self._t0, self.error
        st, info = self.poll_ready(wait_s=max_wait_s)
        if st == "running":
            if force_kill:
                self.close()
                self.error = "timeout"
                return None, time.perf_counter() - self._t0, self.error
            return None, time.perf_counter() - self._t0, "running"
        if st != "ok" or info is None:
            err_s = str((info or {}).get("error", st))
            self.error = err_s
            self.close()
            return None, time.perf_counter() - self._t0, self.error
        try:
            with open(os.path.join(self.out_dir, "extra_meta.json"), "r", encoding="utf-8") as fm:
                meta_d = json.load(fm)
            elapsed = float(info.get("elapsed_s", time.perf_counter() - self._t0))
            ex_raw = {
                "tok_path": os.path.join(self.out_dir, "extra_toks.u16"),
                "cat_path": os.path.join(self.out_dir, "extra_cats.u8"),
                "offs": np.load(os.path.join(self.out_dir, "extra_offs.npy")),
                "ph": np.load(os.path.join(self.out_dir, "extra_ph.npy")),
                "sh": np.load(os.path.join(self.out_dir, "extra_sh.npy")),
                "res": np.load(os.path.join(self.out_dir, "extra_res.npy")),
                "repos": meta_d["repos"],
                "insts": meta_d["insts"],
                "langs": meta_d["langs"],
                "srcs": meta_d.get("srcs", ["extra"] * int(info["n_docs"])),
                "total_toks": int(info["total_toks"]),
                "n_docs": int(info["n_docs"]),
                "subsets": info.get("subsets", {}),
                "elapsed_s": elapsed,
            }
            self.result = ex_raw
            self.elapsed_s = elapsed
            self.close()
            return self.result, elapsed, None
        except BaseException as exc:
            self.error = repr(exc)
            self.close()
            return None, time.perf_counter() - self._t0, self.error

    def close(self):
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None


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
        try:
            import pyarrow as pa
            import pyarrow.compute as pc
            self._pa_array = pa.array
            self._pc_take = pc.take
            self._pa_pieces = pa.array(pb, type=pa.large_binary())
        except Exception:
            self._pa_array = None
            self._pc_take = None
            self._pa_pieces = None

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        if self._pa_pieces is not None:
            packed = self._pc_take(self._pa_pieces, self._pa_array(toks[lo:hi]))
            buf = packed.buffers()[2]
            text = codecs.decode(buf, "utf-8", "replace") if buf is not None else ""
            return text, has_bos, has_eos
        pb = self.pb
        raw_b = b"".join(map(pb.__getitem__, toks[lo:hi].tolist()))
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


_RE_WS_SLUG_STR = re.compile(r"/workspace/([A-Za-z0-9_.\-]+)")
_RE_WS_SLUG_BYTES = re.compile(rb"/workspace/([A-Za-z0-9_.\-]+)")


def _extract_repo_name_str(s: str) -> str:
    """Zero-gzip intrinsic repository key strictly after the system header (`<owner>_<repo>` or `path:<repo>`)."""
    eot_pos = s.find("<|eot_id|>")
    u0 = (eot_pos + 10) if (0 <= eot_pos < 16384) else 0
    scan = s[u0:u0 + 32768]
    for m in _RE_WS_SLUG_STR.finditer(scan):
        slug = m.group(1)
        if "__" in slug:
            parts = slug.split("__")
            if len(parts) >= 2 and parts[0] and parts[1]:
                return f"{parts[0]}_{parts[1]}".lower()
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


def _discover_system_bodies_runtime(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    avail_indices: list,
    seed: int,
    extra_train_dir: str = None,
    max_macros: int = 16,
    min_count: int = 4,
    min_chars: int = 128,
    max_chars: int = 65536,
) -> list[str]:
    """Runtime-only system-prompt macro discovery on `--data/train` (+ runtime-kept `extra/*`), `0` hardcoded text."""
    sys_hdr = M.SYSTEM_HEADER
    eot_tok = M.EOT_TOKEN
    bos_str = "<|begin_of_text|>"
    counts = collections.Counter()
    if avail_indices:
        rng_s = np.random.default_rng(int(seed) + 2026)
        k_sub = min(len(avail_indices), 256)
        sub_ix = (
            [avail_indices[int(j)] for j in rng_s.choice(len(avail_indices), size=k_sub, replace=False)]
            if k_sub < len(avail_indices)
            else list(avail_indices)
        )
        for idx in sub_ix:
            slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            if shi - slo <= 4:
                continue
            head_s, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 8192))
            if head_s.startswith(sys_hdr):
                end = head_s.find(eot_tok, len(sys_hdr))
                if end >= 0:
                    body = head_s[len(sys_hdr):end]
                    if min_chars <= len(body) <= max_chars:
                        counts[body] += 1
    if extra_train_dir:
        try:
            kept_ex, _ = _discover_extra_subsets_runtime(extra_train_dir, probe_n=8)
            for _, gz_p in kept_ex:
                n_seen = 0
                for raw_l in _iter_gz_lines(gz_p):
                    if not raw_l:
                        continue
                    try:
                        d_l = json.loads(raw_l)
                    except Exception:
                        continue
                    txt_l = str(d_l.get("text") or "")
                    if txt_l.startswith(bos_str):
                        txt_l = txt_l[len(bos_str):]
                    if txt_l.startswith(sys_hdr):
                        end = txt_l.find(eot_tok, len(sys_hdr))
                        if end >= 0:
                            body = txt_l[len(sys_hdr):end]
                            if min_chars <= len(body) <= max_chars:
                                counts[body] += 1
                    n_seen += 1
                    if n_seen >= 16:
                        break
        except Exception:
            pass
    eff_min = 2 if len(avail_indices) < 64 else int(min_count)
    ranked = [
        body for body, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
        if cnt >= eff_min
    ]
    return ranked[:max_macros]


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
    allowed_src_indices=None,
    use_system_macros: bool = True,
    extra_train_dir: str = None,
) -> M.CopyTikTok:
    """Fits a lossless IsoHomoCopy-Aligned byte-level BPE tokenizer across full repo breadth on `--data/train` ONLY.

    Pass 1 accepts <=1 slice per unique path-extracted repo hash; rejected duplicates go into `overflow`
    so remaining budget up to `max_mb` fills with zero extra decoding. Samples 95% post-system contiguous
    `slice_toks` slices (5% prefixes) plus up to `tc_frac` raw `<tool_call>` spans.
    """
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    excl = exclude_src_set or set()
    base_pool = [int(x) for x in allowed_src_indices] if allowed_src_indices is not None else list(range(len(src_offs)))
    avail = [i for i in base_pool if i not in excl]
    if not avail:
        avail = list(base_pool) if base_pool else list(range(len(src_offs)))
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

    sys_bodies = (
        _discover_system_bodies_runtime(src_toks, src_offs, src_dec, avail, seed, extra_train_dir=extra_train_dir)
        if use_system_macros
        else []
    )
    sys_body_set = set(sys_bodies)

    chunks = []
    for s in texts:
        sc = s
        if sys_body_set and sc.startswith(M.SYSTEM_HEADER):
            e_pos = sc.find(M.EOT_TOKEN, len(M.SYSTEM_HEADER))
            if e_pos >= 0 and sc[len(M.SYSTEM_HEADER):e_pos] in sys_body_set:
                sc = M.SYSTEM_HEADER + sc[e_pos:]
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(sys_bodies))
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
    for sb in sys_bodies:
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
        system_bodies=sys_body_map,
    )

    check_samples = list(texts[:min(8, len(texts))])
    if avail:
        slo0, shi0 = int(src_offs[avail[0], 0]), int(src_offs[avail[0], 1])
        if shi0 - slo0 > 4:
            s0_pre, _, _ = src_dec.decode_body(src_toks, slo0, min(shi0, slo0 + 8192))
            if s0_pre:
                check_samples.insert(0, s0_pre)
    for s in check_samples:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    headroom = min(4 << 30, max(256 << 20, int(est_bytes)))
    need = int(est_bytes * 2.6) + headroom  # room for merged.u16 + merged_cats.u8 + temporary shards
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
        sel_idx0 = np.linspace(0, n_total - 1, n_use, dtype=np.int64) if n_use < n_total else np.arange(n_total, dtype=np.int64)
        sel_toks0 = int(np.sum(src_offs[sel_idx0, 1] - src_offs[sel_idx0, 0])) if len(sel_idx0) else 0
        est_u16_bytes = max(1 << 20, int(sel_toks0 * 2.3))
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
        self.think_s_id = tok.token_to_id("<think>")
        self.think_e_id = tok.token_to_id("</think>")
        nl_ids = tok.encode("\n")
        self.nl_id = int(nl_ids[0]) if (len(nl_ids) == 1 and tok.pb[int(nl_ids[0])] == b"\n") else None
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
                    nb = len(body_ids)
                    body_cat = loc_cat[:nb]
                    t_skip = 0
                    if self.think_s_id is not None and self.think_e_id is not None and nb > 0:
                        k0 = 1 if (self.nl_id is not None and int(body_ids[0]) == self.nl_id) else 0
                        if k0 < nb and int(body_ids[k0]) == self.think_s_id:
                            te_hits = np.flatnonzero(body_ids[k0 + 1:] == self.think_e_id)
                            t_end = (k0 + 1 + int(te_hits[0]) + 1) if len(te_hits) > 0 else nb
                            t_lens = pb_lens[body_ids[:t_end]]
                            body_cat[:t_end][t_lens > 0] = 3
                            t_skip = t_end

                    if t_skip < nb:
                        rem_ids = body_ids[t_skip:]
                        b_raw = b"".join(map(pb.__getitem__, rem_ids.tolist()))
                        lens = pb_lens[rem_ids]
                        ends = np.cumsum(lens, dtype=np.int64)
                        rem_cat = body_cat[t_skip:]

                        pos = 0
                        if t_skip == 0:
                            if b_raw.startswith(b"\n"):
                                pos = 1
                            if b_raw.startswith(b"<think>", pos):
                                mt = THINK_B.match(b_raw, pos)
                                pos = mt.end() if mt else len(b_raw)
                            if pos > 0:
                                th_hi = int(ends.searchsorted(pos, side="right"))
                                if th_hi > 0:
                                    rem_cat[:th_hi][lens[:th_hi] > 0] = 3

                        for m in TOOL_B.finditer(b_raw, pos):
                            a, b_sp = m.start(), m.end()
                            if a < pos:
                                a = pos
                            if b_sp > a:
                                ti0, ti1 = ends.searchsorted((a, b_sp), side="right")
                                if ti1 > ti0:
                                    rem_cat[ti0:ti1][lens[ti0:ti1] > 0] = 5
                        for m in ARGS_B.finditer(b_raw, pos):
                            a, b_sp = m.start(1), m.end(1)
                            if a < pos:
                                a = pos
                            if b_sp > a:
                                ai0, ai1 = ends.searchsorted((a, b_sp), side="right")
                                if ai1 > ai0:
                                    rem_cat[ai0:ai1][lens[ai0:ai1] > 0] = 6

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
    if k_holdout <= 0 or n < max(96, k_holdout * 4):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))

    if meta is not None:
        res_a, repos = meta[0], meta[1]
        has_res = bool(np.any(res_a == 1))
        rc = collections.Counter(r for r in repos if r)
        singletons = [
            i for i in range(n)
            if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l and (not has_res or int(res_a[i]) == 1)
        ]
        if len(singletons) < k_holdout:
            seen_s = set(singletons)
            rare_rc2 = [
                i for i in range(n)
                if repos[i] and rc[repos[i]] <= 2 and min_l <= lens[i] <= max_l
                and (not has_res or int(res_a[i]) == 1) and i not in seen_s
            ]
            singletons.extend(rare_rc2)
        if len(singletons) < k_holdout and n > 6000 and has_res:
            seen_s = set(singletons)
            rare_res1 = [
                i for i in range(n)
                if repos[i] and rc[repos[i]] <= 3 and min_l <= lens[i] <= max_l and int(res_a[i]) == 1 and i not in seen_s
            ]
            singletons.extend(rare_res1)
    else:
        res_a = None
        has_res = False
        singletons = []

    if len(singletons) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        seen_s = set(singletons)
        extra = [
            i for i in range(n)
            if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l
            and (not has_res or int(res_a[i]) == 1) and i not in seen_s
        ]
        singletons.extend(extra)
    if len(singletons) < k_holdout:
        seen_s = set(singletons)
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in seen_s]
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
    res1_target_mode: bool = False,
):
    """TM-SARS: Quality-Preserving Repo Diversity + Target-Matched `(language, task_source)` `resolved==1` Alignment."""
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = np.minimum(lens, T).astype(np.float64) if one_win_per_sess else lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)
    n_non_hold = max(1, N - int(is_hold.sum()))

    if meta is not None:
        res_arr, repos, insts = meta[0], meta[1], meta[2]
        langs = meta[3] if len(meta) >= 5 else ([""] * N)
        srcs = meta[4] if len(meta) >= 5 else ([""] * N)
        non_empty_r = [r for i, r in enumerate(repos) if r and not is_hold[i]]
        use_repo = (len(non_empty_r) >= int(0.5 * n_non_hold)) and (len(set(non_empty_r)) >= 4)
        valid_r = (res_arr >= 0) & (~is_hold)
        p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
        use_res = (int(valid_r.sum()) >= int(0.5 * n_non_hold)) and (0.05 < p_res1 < 0.95)
        non_empty_i = [x for i, x in enumerate(insts) if x and not is_hold[i]]
        use_inst = (len(non_empty_i) >= int(0.5 * n_non_hold)) and (len(set(non_empty_i)) < len(non_empty_i))
        non_empty_ls = [1 for i in range(N) if (not is_hold[i]) and (langs[i] or srcs[i])]
        use_strat = use_res and (len(non_empty_ls) >= int(0.5 * n_non_hold))
    else:
        res_arr = np.full(N, -1, dtype=np.int8)
        repos = [""] * N
        insts = [""] * N
        langs = [""] * N
        srcs = [""] * N
        use_repo = False
        use_res = False
        use_inst = False
        use_strat = False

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
        use_inst = len(by_inst) < n_non_hold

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

    # Quality-preserving sublinear repo diversity on TRUE non-holdout repo token mass (never boost 100%-failure repos!)
    repo_q_toks = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
    if use_repo:
        pos_rt = repo_q_toks[repo_q_toks > 0]
        med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
        repo_w = np.clip((np.maximum(repo_q_toks, 1.0) / max(1.0, med_rt)) ** (-repo_alpha), 0.12, 3.0)
        unk_rid = repo_map.get("__unknown__")
        if unk_rid is not None:
            repo_w[unk_rid] = 1.0
    else:
        repo_w = np.ones(n_repos, dtype=np.float64)

    score = repo_w[repo_ids] * q_raw
    n_strata = 1
    if use_strat:
        strat_map = {}
        strat_ids = np.empty(N, dtype=np.int32)
        for i in range(N):
            sk = f"{langs[i] or '_'}|{srcs[i] or '_'}"
            sid = strat_map.get(sk)
            if sid is None:
                sid = len(strat_map)
                strat_map[sk] = sid
            strat_ids[i] = sid
        n_strata = len(strat_map)
        if n_strata >= 2:
            res1_mask = (~is_hold) & (res_arr == 1)
            tgt_mass = np.bincount(strat_ids, weights=np.where(res1_mask, eff_L_train, 0.0), minlength=n_strata)
            base_mass = np.bincount(strat_ids, weights=score * eff_L_train, minlength=n_strata)
            if tgt_mass.sum() > 0.0 and base_mass.sum() > 0.0:
                p_tgt = tgt_mass / tgt_mass.sum()
                p_base = base_mass / base_mass.sum()
                strat_mult = np.clip((p_tgt + 1e-4) / (p_base + 1e-4), 0.35, 2.75) ** 0.85
                score = score * strat_mult[strat_ids]
    score[is_hold] = 0.0

    tot_eff = float(eff_L_train.sum())
    res1_eff = float(np.sum(eff_L_train[(~is_hold) & (res_arr == 1)])) if use_res else 0.0
    res0_eff = max(0.0, tot_eff - res1_eff)
    if (not use_repo) and (not use_res) and (not use_inst):
        p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
    else:
        if res1_target_mode and use_res and res1_eff > 0.0:
            target_t = min(0.995 * tot_eff, float(tier_a_frac) * res1_eff + float(res0_rel) * res0_eff)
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

    kept_eff = float(np.sum(p_inc.astype(np.float64) * eff_L_train))
    res1_kept_eff = (
        float(np.sum(p_inc.astype(np.float64) * np.where((~is_hold) & (res_arr == 1), eff_L_train, 0.0)))
        if use_res
        else 0.0
    )
    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(kept_eff / 1e9, 4),
        "res1_share": round(res1_kept_eff / max(1.0, kept_eff), 4) if use_res else -1.0,
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "use_strat": bool(use_strat),
        "n_strata": int(n_strata),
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
            S_tile = max(1, T - warm)
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            jitter = ((int(epoch) * 2654435761 + hv) % max(1, S_tile)) if (int(epoch) > 0 and n > T + warm) else 0
            if jitter >= 1024 and (T - jitter) > warm:
                hi0 = T - jitter
                short_segs.append((-hi0, s_idx, slo, slo + hi0, 0))
                prev = hi0
                lo = prev - warm
            else:
                lo, prev = 0, 0
            while True:
                hi = min(n, lo + T)
                seg_len = hi - lo
                sf = max(0, prev - lo)
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                elif seg_len > sf:
                    short_segs.append((-seg_len, s_idx, slo + lo, slo + hi, sf))
                if hi >= n:
                    break
                prev = hi
                lo = prev - warm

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
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` with rotated-prefix orphan-copy damping (`cat=9`)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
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




# --------------------- Teacher-Forced `<tool_call>` Multi-Token Horizon Adapter (`k=2, 3`)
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


# --------------------- Clock-Fraction WSD + SDE Critical-Batch Scaling + Exact Distributed Unseen-Repo BPB Evaluator
def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.45,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.68,
    anneal_min: float = 0.30,
    mom_cooldown: bool = True,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    crit_batch_exp: float = 0.35,
    sde_ramp_steps: int = 32,
    cooldown_shape: str = "1_sqrt",
):
    """Continuous clock-fraction WSD (`stable_end = 1 - wsd_decay`) with `1 - sqrt` D2Z or linear cooldown
    + smooth SDE critical-batch compensation + target annealing + MomCooldown.
    """
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        if cooldown_shape == "1_sqrt":
            decay_f = 1.0 - math.sqrt(cd_prog)
        elif cooldown_shape == "cosine":
            decay_f = 0.5 * (1.0 + math.cos(math.pi * cd_prog))
        else:
            decay_f = 1.0 - cd_prog
        wsd_f = max(min_lr_frac, min_lr_frac + (1.0 - min_lr_frac) * decay_f)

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


def wsd_lr_integral_frac(
    t_frac: float,
    wsd_decay: float = 0.45,
    min_lr_frac: float = 0.015,
    cooldown_shape: str = "1_sqrt",
) -> float:
    """Exact normalized cumulative WSD LR integral `F(t) in [0, 1]` for LR-integral Frobenius ball contraction."""
    u = min(1.0, max(0.0, float(t_frac)))
    s0 = max(0.0, 1.0 - float(wsd_decay))
    d = max(1e-6, float(wsd_decay))
    m = float(min_lr_frac)

    def _raw_int(x: float) -> float:
        if x <= s0:
            return x
        p = min(1.0, max(0.0, (x - s0) / d))
        if cooldown_shape == "1_sqrt":
            dec_int = p - (2.0 / 3.0) * (p ** 1.5)
        elif cooldown_shape == "cosine":
            dec_int = 0.5 * (p + math.sin(math.pi * p) / math.pi)
        else:
            dec_int = p - 0.5 * p * p
        return s0 + d * (m * p + (1.0 - m) * dec_int)

    tot = max(1e-8, _raw_int(1.0))
    return min(1.0, max(0.0, _raw_int(u) / tot))


@torch.no_grad()
def eval_trunk_bpb(model, ctok, toks, cats, offs, val_docs, rank: int, world: int) -> tuple[float, int]:
    """Exact distributed unseen-repo `tool_args` BPB (`cats in {6, 7}`) in ~0.35s on 8xH100."""
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    W = model.compose_head_weight()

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
            all_wins.append((slo + lo, slo + hi, max(1, prev_hi - lo)))
            if hi >= n:
                break
            prev_hi = hi
            lo += S

    tot_nll = 0.0
    tot_bytes = 0
    W_dt = None
    for a_lo, a_hi, score_from in all_wins[rank::world]:
        ids_np = np.asarray(toks[a_lo:a_hi], dtype=np.int64)
        cats_np = np.asarray(cats[a_lo:a_hi], dtype=np.uint8)
        arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
        if np.any(arg_mask):
            q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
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
            if W_dt is None or W_dt.dtype != h.dtype:
                W_dt = W.to(h.dtype)
            for c0 in range(0, len(q_ix), 512):
                qc = q_ix[c0 : c0 + 512]
                tc = tgt[c0 : c0 + 512]
                logits = (h.index_select(0, qc) @ W_dt.t()).float()
                lse = torch.logsumexp(logits, dim=-1)
                nll = lse - logits.gather(1, tc[:, None])[:, 0]
                tot_nll += float(nll.sum().item())
            tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())

    stats = torch.tensor([tot_nll, float(tot_bytes)], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    all_nll = float(stats[0].item())
    all_bytes = int(round(float(stats[1].item())))
    if all_bytes <= 0:
        return 99.0, 0
    return (all_nll / math.log(2.0)) / float(all_bytes), all_bytes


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
            ids_u16 = ctok.encode_u16(s) if s else np.empty(0, dtype=np.uint16)
            nb_id = int(len(ids_u16))
            n_i = nb_id + int(hb) + int(he)
            arr = np.empty(n_i, dtype=np.uint16)
            p_w = 0
            if hb:
                arr[0] = bos_id
                p_w = 1
            if nb_id:
                arr[p_w:p_w + nb_id] = ids_u16
                p_w += nb_id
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
    k_cal_fit: int,
    k_val: int,
    seed: int,
    seq_len: int,
    prev_fit=None,
    prev_val=None,
):
    """Selects (or refines on metadata hot-swap) strictly repo-disjoint `cal_fit_docs`, `val_eval_docs`, and `train_excl`."""
    n = len(offs)
    res_a = meta[0] if meta is not None else np.full(n, -1, dtype=np.int8)
    repos = meta[1] if meta is not None else ([""] * n)
    has_res = bool(np.any(res_a == 1))
    rc = collections.Counter(r for r in repos if r)

    if prev_fit is None and prev_val is None:
        k_tot = max(0, int(k_cal_fit) + int(k_val))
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
        fit_docs = sorted(fit_cands[:int(k_cal_fit)])
    else:
        # Preserve Stage-1 unseen guarantee: ONLY select from `prev_val` / `prev_fit` (excluded since step 0),
        # preferring `resolved == 1` rare-repo sessions when `meta_hotswap` arrives!
        rc_cap = 2 if n <= 6000 else 6
        cand_val_r1 = [
            int(d) for d in prev_val
            if (not repos[int(d)] or rc[repos[int(d)]] <= rc_cap) and (not has_res or int(res_a[int(d)]) == 1)
        ]
        if len(cand_val_r1) >= max(8, (int(k_val) * 3) // 4):
            val_docs = sorted(cand_val_r1[:int(k_val)])
        else:
            cand_val = [int(d) for d in prev_val if not repos[int(d)] or rc[repos[int(d)]] <= rc_cap]
            base_v = cand_val if len(cand_val) >= max(4, (int(k_val) * 3) // 4) else list(prev_val)
            val_docs = sorted(int(x) for x in base_v[:int(k_val)])
        val_repos = {repos[d] for d in val_docs if repos[d]}
        val_phs = {int(prompt_hashes[d]) for d in val_docs}
        cand_fit_r1 = [
            int(d) for d in prev_fit
            if (not repos[int(d)] or (rc[repos[int(d)]] <= rc_cap and repos[int(d)] not in val_repos))
            and (int(prompt_hashes[int(d)]) not in val_phs)
            and (not has_res or int(res_a[int(d)]) == 1)
        ]
        if len(cand_fit_r1) >= max(16, (int(k_cal_fit) * 2) // 3):
            fit_docs = sorted(cand_fit_r1[:int(k_cal_fit)])
        else:
            cand_fit = [
                int(d) for d in prev_fit
                if (not repos[int(d)] or (rc[repos[int(d)]] <= rc_cap and repos[int(d)] not in val_repos))
                and (int(prompt_hashes[int(d)]) not in val_phs)
            ]
            base_f = cand_fit if len(cand_fit) >= max(8, int(k_cal_fit) // 2) else [
                int(d) for d in prev_fit
                if (not repos[int(d)] or repos[int(d)] not in val_repos)
                and (int(prompt_hashes[int(d)]) not in val_phs)
            ]
            fit_docs = sorted(int(x) for x in base_f[:int(k_cal_fit)])

    core_hold = set(val_docs) | set(fit_docs)
    hold_repos_rare = {repos[d] for d in core_hold if repos[d] and rc[repos[d]] <= 2}
    hold_repos = {repos[d] for d in core_hold if repos[d] and rc[repos[d]] <= 8}
    hold_phs = {int(prompt_hashes[d]) for d in core_hold}
    train_excl = set(core_hold)
    if hold_repos_rare:
        for i in range(n):
            if repos[i] and repos[i] in hold_repos_rare:
                train_excl.add(i)
    if hold_repos or hold_phs:
        max_extra = max(64, n // 40)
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


_SUB10_FAST_CTX = None


def _sub10_fast_scan_worker(bounds):
    """Extracts exact OpenHands `repo_key` (`<owner>_<repo>`) from random-access `tokens.bin` without gzip I/O."""
    lo, hi = bounds
    src_toks, src_offs, pb, eot = _SUB10_FAST_CTX
    cache = {}
    out = []
    for i in range(int(lo), int(hi)):
        slo, shi = int(src_offs[i, 0]), int(src_offs[i, 1])
        if shi <= slo:
            continue
        u_lo = slo
        if eot is not None:
            eots = np.flatnonzero(src_toks[slo:min(shi, slo + 8192)] == eot)
            if len(eots) > 0:
                u_lo = slo + int(eots[0])
        spans = [(u_lo, min(shi, u_lo + 1800))]
        if shi > u_lo + 1800:
            spans.append((u_lo + 1800, min(shi, u_lo + 8192)))
        if u_lo > slo:
            spans.append((slo, u_lo))
        rk = ""
        for a, b in spans:
            if b <= a:
                continue
            raw_b = b"".join(map(pb.__getitem__, src_toks[a:b].tolist()))
            for m in _RE_WS_SLUG_BYTES.finditer(raw_b):
                slug = m.group(1)
                if b"__" in slug:
                    parts = slug.split(b"__")
                    if len(parts) >= 2 and parts[0] and parts[1]:
                        rk = (parts[0] + b"_" + parts[1]).decode("ascii", "ignore").lower()
                        break
            if rk:
                break
        if rk:
            hit = cache.get(rk)
            if hit is None:
                hit = hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
                cache[rk] = hit
            if hit:
                out.append((i, rk))
    return out


def run_pre_cuda_fused_setup(args, rank: int, world: int, t_start_epoch: float):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU."""
    global _FUSED_SETUP_CTX, _SUB10_FAST_CTX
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

        # 1. Launch `/usr/bin/gzip -dc` / `pyarrow` streaming metadata scanner IMMEDIATELY in background
        is_smoke_meta = (0 < args.max_steps <= 16 and args.seq_len < 8192)
        meta_max_l = min(len(src_offs), max(1600, args.max_steps * args.batch * 160)) if is_smoke_meta else 0
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s, max_lines=meta_max_l)
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers = min(64, max(1, n_cpu - 2))

        sub10_indices = None
        sub10_rk_map = None
        if args.sub10_proxy:
            t_s10 = time.perf_counter()
            n_raw_tot = len(src_offs)
            s_workers = min(n_workers, max(1, n_raw_tot // 32))
            s_bounds = np.linspace(0, n_raw_tot, s_workers + 1, dtype=np.int64)
            s_tasks = [(int(s_bounds[k]), int(s_bounds[k + 1])) for k in range(s_workers)]
            _SUB10_FAST_CTX = (src_toks, src_offs, src_dec.pb, src_dec.eot_id)
            try:
                if s_workers > 1:
                    with multiprocessing.get_context("fork").Pool(processes=s_workers) as s_pool:
                        s_parts = s_pool.map(_sub10_fast_scan_worker, s_tasks)
                else:
                    s_parts = [_sub10_fast_scan_worker(s_tasks[0])]
            finally:
                _SUB10_FAST_CTX = None
            s_pairs = [item for part in s_parts for item in part]
            s10_s = time.perf_counter() - t_s10
            if len(s_pairs) >= 16:
                sub10_indices = np.asarray([p[0] for p in s_pairs], dtype=np.int64)
                sub10_rk_map = {int(p[0]): p[1] for p in s_pairs}
                n_s10_repos = len({p[1] for p in s_pairs})
                print(
                    f"[sub10_proxy] fast_tokens_scan matched {len(sub10_indices)}/{n_raw_tot} sessions "
                    f"({n_s10_repos} repos) in {s10_s:.2f}s (0s gzip wait)",
                    flush=True,
                )
            else:
                raw_meta_sub, meta_s_sub, meta_err_sub = meta_scanner.join()
                if raw_meta_sub is None:
                    raise RuntimeError(f"--sub10_proxy=1 requires repo_key metadata scan; failed ({meta_err_sub})")
                repos_all = raw_meta_sub[1]
                sub10_cache = {}
                sub10_list = []
                sub10_rk_map = {}
                for i_doc, rk in enumerate(repos_all):
                    if not rk:
                        continue
                    hit = sub10_cache.get(rk)
                    if hit is None:
                        hit = hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
                        sub10_cache[rk] = hit
                    if hit:
                        sub10_list.append(i_doc)
                        sub10_rk_map[int(i_doc)] = rk
                if len(sub10_list) < 8:
                    raise RuntimeError(f"--sub10_proxy=1 matched too few sessions ({len(sub10_list)})")
                sub10_indices = np.asarray(sub10_list, dtype=np.int64)
                print(
                    f"[sub10_proxy] fallback_meta matched {len(sub10_indices)}/{len(src_offs)} sessions "
                    f"({sum(1 for v in sub10_cache.values() if v)}/{len(sub10_cache)} repos) in {meta_s_sub:.2f}s",
                    flush=True,
                )

        # 2. Fit IsoHomoCopyTikTok BPE across all CPU cores (restricted strictly to `sub10_indices` & excluding `rc<=2` holdout)
        t_tok0 = time.perf_counter()
        pre_hold_src = set()
        need_pre_hold = bool(args.ema_enable or args.swa_enable or args.static_temp_cal)
        if sub10_indices is not None:
            if need_pre_hold and sub10_rk_map:
                rc_s10 = collections.Counter(sub10_rk_map.values())
                pre_hold_src = {idx for idx, rk in sub10_rk_map.items() if rc_s10[rk] <= 2}
                if len(sub10_indices) - len(pre_hold_src) < 32:
                    pre_hold_src = set()
            elif need_pre_hold and len(sub10_indices) >= 64:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(sub10_indices, size=min(36, len(sub10_indices) // 8), replace=False)
                pre_hold_src = set(int(x) for x in cand_pool)
        elif need_pre_hold and len(src_offs) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(len(src_offs), size=min(128, len(src_offs) // 8), replace=False)
            pre_hold_src = set(int(x) for x in cand_pool)
        has_extra_a_cand = bool(args.extra_a_enable and not args.sub10_proxy and _has_extra_candidates(train_dir))
        ctok = fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            exclude_src_set=pre_hold_src,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
            allowed_src_indices=sub10_indices,
            use_system_macros=bool(args.use_system_macros),
            extra_train_dir=(train_dir if has_extra_a_cand else None),
        )
        ctok.save(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 9-cat pretag + hashes`
        t_retok0 = time.perf_counter()
        tagger = ToolArgsTokenTagger(ctok)
        n_total = len(src_offs)

        if sub10_indices is not None:
            cal_mb_s = 0.0
            if 0 < args.max_steps <= 16 and args.seq_len < 8192:
                n_sub_smoke = min(len(sub10_indices), max(96, args.max_steps * args.batch * 10))
                doc_indices = sub10_indices[:n_sub_smoke]
            else:
                doc_indices = sub10_indices
            n_use = len(doc_indices)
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
                ctok.encode_u16(s_cal)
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
        sel_src_toks = int(np.sum(src_offs[doc_indices, 1] - src_offs[doc_indices, 0])) if len(doc_indices) else 0
        has_extra_a_cand = bool(args.extra_a_enable and not args.sub10_proxy and _has_extra_candidates(train_dir))
        extra_rsv_bytes = ((64 << 20) if is_smoke_meta else (14 << 30)) if has_extra_a_cand else 0
        est_u16_bytes = max(1 << 20, int(sel_src_toks * 2.3) + extra_rsv_bytes)
        tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
        extra_streamer = (
            AsyncExtraAStreamer(
                train_dir,
                os.path.join(args.out, "custom_tok.json"),
                tmp_dir,
                max_docs=(96 if is_smoke_meta else int(args.extra_max_docs)),
                timeout_s=float(args.extra_timeout_s),
            )
            if has_extra_a_cand
            else None
        )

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
        if sub10_rk_map is not None:
            repo_fb_list = [sub10_rk_map.get(int(doc_indices[k]), repo_fb_list[k]) for k in range(len(doc_indices))]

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
            "extra_a_launched": bool(extra_streamer is not None and extra_streamer.enabled),
        }
        tmp_flag = ready_flag + f".tmp.{os.getpid()}"
        with open(tmp_flag, "w", encoding="utf-8") as f_rf:
            json.dump(ready_info, f_rf)
        os.replace(tmp_flag, ready_flag)
    else:
        meta_scanner = None
        extra_streamer = None
        repo_fb_list = None
        t_wait0 = time.perf_counter()
        ready_info = None
        max_setup_wait_s = max(420.0, float(args.meta_timeout_s) + 120.0)
        while time.perf_counter() - t_wait0 < max_setup_wait_s:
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
        repo_fb_list, meta_scanner, extra_streamer, tmp_dir, ready_info,
    )


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


@torch.no_grad()
def calibrate_and_fold_static_temperature(model, ctok, toks, cats, offs, val_docs, rank: int, world: int):
    """Single-pass unseen-repo static temperature grid + exact BF16 verification (`0.000s` inference cost)."""
    t0 = time.perf_counter()
    tau_grid = (
        1.000, 0.940, 0.960, 0.975, 0.990,
        1.015, 1.030, 1.045, 1.060, 1.080, 1.100, 1.125, 1.150, 1.180, 1.220, 1.260,
    )
    n_g = len(tau_grid)
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    eot_id = ctok.token_to_id("<|eot_id|>")
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    W_dt = model.compose_head_weight().to(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
    inv_taus = torch.tensor([1.0 / t for t in tau_grid], dtype=torch.float32, device=device)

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
            all_wins.append((slo + lo, slo + hi, score_from))
            if hi >= n:
                break
            prev_hi = hi
            lo += S

    tot_nll = torch.zeros(n_g, dtype=torch.float64, device=device)
    tot_bytes = 0
    for w_lo, w_hi, score_from in all_wins[rank::world]:
        cats_np = np.asarray(cats[w_lo:w_hi], dtype=np.uint8)
        arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
        if np.any(arg_mask):
            ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
            q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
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
            w_cast = W_dt if W_dt.dtype == h.dtype else W_dt.to(h.dtype)
            for c0 in range(0, len(q_ix), 512):
                qc = q_ix[c0 : c0 + 512]
                tc = tgt[c0 : c0 + 512]
                logits = (h.index_select(0, qc) @ w_cast.t()).float()
                tgt_z = logits.gather(1, tc[:, None])[:, 0]
                scaled = logits.unsqueeze(0) * inv_taus[:, None, None]
                lse = torch.logsumexp(scaled, dim=-1)
                nll_g = (lse - tgt_z.unsqueeze(0) * inv_taus[:, None]).sum(dim=-1)
                tot_nll += nll_g.to(torch.float64)
            tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())

    stats = torch.cat([tot_nll, torch.tensor([float(tot_bytes)], dtype=torch.float64, device=device)], dim=0)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    all_bytes = int(round(float(stats[-1].item())))
    if all_bytes <= 0:
        return {"enabled": True, "applied": False, "tau": 1.0, "val_bytes": 0}

    bpbs = [(float(stats[g].item()) / math.log(2.0)) / float(all_bytes) for g in range(n_g)]
    raw_bpb = bpbs[0]
    best_idx = int(np.argmin(bpbs))
    best_tau = float(tau_grid[best_idx])
    best_bpb = float(bpbs[best_idx])
    applied = False
    verified_bpb = raw_bpb
    if best_idx > 0 and best_bpb < raw_bpb - 1e-5:
        w_bak = model.lm_head.weight.data.clone()
        model.lm_head.weight.data.mul_(1.0 / best_tau)
        chk_bpb, chk_b = eval_trunk_bpb(model, ctok, toks, cats, offs, val_docs, rank, world)
        if chk_b > 0 and chk_bpb < raw_bpb - 1e-5:
            applied = True
            verified_bpb = float(chk_bpb)
        else:
            model.lm_head.weight.data.copy_(w_bak)
            best_tau = 1.0

    return {
        "enabled": True,
        "applied": bool(applied),
        "tau": round(best_tau, 5),
        "raw_bpb": round(raw_bpb, 6),
        "post_bpb": round(verified_bpb, 6),
        "delta_bpb": round(verified_bpb - raw_bpb, 6),
        "grid_scores": {f"{tau_grid[g]:.3f}": round(bpbs[g], 6) for g in range(n_g)},
        "val_bytes": int(all_bytes),
        "eval_s": round(time.perf_counter() - t0, 2),
    }


def _run_main():
    t_wall0 = time.perf_counter()
    t_start_epoch = time.time()
    args = parse()
    use_ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    meta_scanner = None
    extra_streamer = None
    loader = None
    _run_ok = False
    try:
        # 1-3. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL!
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, extra_streamer, retok_tmp_dir, retok_stats,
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

        # 4. Zero-wait metadata poll + Unseen-Repo Holdout Split (`val_eval_docs`) + Selection Plan
        smoke_small = (0 < args.max_steps <= 16) or (len(offs) < 1024)
        need_val_docs = bool(
            args.ema_enable or args.swa_enable or args.mem_eval_enable or args.static_temp_cal
        )
        k_cal_fit = 0
        if smoke_small:
            k_val_eval = min(int(args.val_eval_docs), 4, max(2, len(offs) // 32)) if need_val_docs else 0
        elif args.sub10_proxy:
            k_val_eval = min(int(args.val_eval_docs), 20) if need_val_docs else 0
        else:
            k_val_eval = int(args.val_eval_docs) if need_val_docs else 0

        def _pick_train_seen_docs(offs_arr, meta_tup, p_inc_arr, excl_set, k_seen: int, seed_v: int, seq_l: int):
            if k_seen <= 0 or len(offs_arr) == 0:
                return []
            lens_d = offs_arr[:, 1] - offs_arr[:, 0]
            min_l = int(max(512, min(seq_l // 2, float(np.quantile(lens_d, 0.15)))))
            max_l = int(max(seq_l, float(np.quantile(lens_d, 0.90))))
            res_a = meta_tup[0] if meta_tup is not None else np.full(len(offs_arr), -1, dtype=np.int8)
            cands = [
                i for i in range(len(offs_arr))
                if i not in excl_set and float(p_inc_arr[i]) >= 0.95 and min_l <= lens_d[i] <= max_l and int(res_a[i]) == 1
            ]
            if len(cands) < k_seen:
                cands = [
                    i for i in range(len(offs_arr))
                    if i not in excl_set and float(p_inc_arr[i]) > 0.5 and min_l <= lens_d[i] <= max_l
                ]
            if not cands:
                return []
            rng_ts = np.random.default_rng((int(seed_v), 51515))
            rng_ts.shuffle(cands)
            return sorted(int(x) for x in cands[:k_seen])

        n_src_docs = len(src_offs)

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != n_src_docs:
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                res_s = raw_m[0][idx_np]
                rep_s = [raw_m[1][int(i)] for i in idx_np]
                ins_s = [raw_m[2][int(i)] for i in idx_np]
                if len(raw_m) >= 5:
                    lan_s = [raw_m[3][int(i)] for i in idx_np]
                    src_s = [raw_m[4][int(i)] for i in idx_np]
                    return (res_s, rep_s, ins_s, lan_s, src_s)
                return (res_s, rep_s, ins_s)
            return raw_m

        active_meta_r0 = None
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
                    active_meta = (
                        np.full(len(offs), -1, dtype=np.int8),
                        repo_fb_list,
                        [""] * len(offs),
                        [""] * len(offs),
                        [""] * len(offs),
                    )
                active_meta_r0 = active_meta

                # Reserve 1.8x initial unseen holdout pool when `meta_pending` so `meta_hotswap` can filter strictly to `resolved==1`!
                k_fit_init = 0
                k_val_init = int(round(k_val_eval * 1.8)) if (meta_pending and not smoke_small and k_val_eval > 0) else k_val_eval
                fit_pool_init, val_pool_init, train_excl_set = split_and_guard_holdout_docs(
                    offs, active_meta, prompt_hashes, k_fit_init, k_val_init, args.seed, args.seq_len
                )
                cal_fit_docs = fit_pool_init[:k_cal_fit]
                val_eval_docs = val_pool_init[:k_val_eval]
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, active_meta, prompt_hashes, train_excl_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                )
                p_inc_cd, _, sel_cd_stats = compute_selection_plan(
                    offs, active_meta, prompt_hashes, train_excl_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=max(float(args.tier_a_frac), 0.95),
                    repo_alpha=args.repo_alpha,
                    res0_rel=min(float(args.res0_rel), 0.025),
                    dup_rel=args.dup_rel,
                    res1_target_mode=True,
                )
                sel_stats["cd_exp_kept_B"] = sel_cd_stats.get("exp_kept_B", 0.0)
                sel_stats["cd_res1_share"] = sel_cd_stats.get("res1_share", -1.0)
                sel_stats["meta_pending_s1"] = bool(meta_pending)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                train_seen_docs = _pick_train_seen_docs(
                    offs, active_meta, p_inc, train_excl_set, len(val_eval_docs), args.seed, args.seq_len
                )
                sel_stats["n_train_seen"] = len(train_seen_docs)
                plan_pkg = (
                    shard_of, n_prompts, eff_shards, fit_pool_init, val_pool_init, cal_fit_docs, val_eval_docs,
                    train_seen_docs, sorted(train_excl_set),
                    p_inc, p_inc_cd, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending),
                )
            except BaseException as exc:
                traceback.print_exc()
                plan_pkg = ("__ERR__", repr(exc))
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if isinstance(plan_pkg, tuple) and len(plan_pkg) == 2 and plan_pkg[0] == "__ERR__":
            raise RuntimeError(f"Rank 0 plan_pkg failed: {plan_pkg[1]}")
        (
            shard_of, n_prompts, eff_shards, hold_fit_pool, hold_val_pool, cal_fit_docs, val_eval_docs,
            train_seen_docs, train_excl_list,
            p_inc, p_inc_cd, repo_ids, sel_stats, meta_s, meta_err, meta_pending,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)
        holdout_docs = val_eval_docs

        base_resampler = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
        cd_resampler = GoldenEpochResampler(p_inc_cd, repo_ids, train_excl_set, seed=args.seed + 977)
        resampler_box = [base_resampler]
        toks_train_cur = toks
        cats_train_cur = cats_mmap
        offs_train_cur = offs
        shard_of_cur = shard_of
        eff_shards_cur = eff_shards
        sess_hashes_cur = sess_hashes
        base_cursor_saved = [0, 0.0]
        extra_pending = bool(retok_stats.get("extra_a_launched", False))
        extra_mounted = False
        in_extra_cooldown = False
        extra_raw_cache = None
        extra_info = {
            "enabled": bool(args.extra_a_enable),
            "launched": bool(extra_pending),
            "mounted": False,
            "cooldown_restored": False,
        }

        # 5. Build Progressive Context + Two-Stage `/data/train/extra/* -> 100% /data/train` Cooldown schedule
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        min_prog_T = 256 if (extra_pending and args.max_steps >= 6) else 512
        if args.prog_3stage and T_final >= min_prog_T and (args.max_steps == 0 or args.max_steps >= 6):
            if T_final <= 32768:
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
            if args.stage3_double:
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, float(args.stage2_end)),
                    (T3, B3, 2.0),
                ]
            elif extra_pending and float(args.extra_cooldown_start) > float(args.stage1_end) + 0.02:
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, float(args.extra_cooldown_start)),
                    (T2, B2, 2.0),
                ]
            else:
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, 2.0),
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
                offs_train_cur, T_stage, shard_of_cur, eff_shards_cur, resampler_box[0], sess_hashes_cur,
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
            use_attn_sink=bool(args.use_attn_sink),
            use_recency=bool(args.use_recency),
            use_lexsym_init=bool(args.use_lexsym_init),
            s_iso_init=float(args.s_iso_init),
            ctw0_diag_init=float(args.ctw0_diag_init),
            ctw0_bias_init=float(args.ctw0_bias_init),
            holo_gammas=holo_gammas,
            atom_init=float(args.atom_init),
            moe_n_experts=int(args.moe_n_experts),
            moe_mlp_dim=int(args.moe_mlp_dim),
            moe_start_layer=int(args.moe_start_layer),
            moe_target_load=float(args.moe_target_load),
            moe_drop=float(args.moe_drop),
            moe_gate_delta=float(args.moe_gate_delta),
            moe_beta_init=float(args.moe_beta_init),
        )
        model = M.MHGAU(mcfg).to(device)
        model.reset_parameters(args.seed)
        if args.use_surface_emb or args.use_surf_head:
            surf_rows = M.build_surface_rows(
                ctok.pb,
                tagger.canon_lut,
                specials=tuple(ctok.special_tokens.values()) + tuple(ctok.system_bodies.values()),
            ).to(device)
            if args.use_surface_emb:
                model.register_buffer("surface_rows", surf_rows, persistent=False)
            if args.use_surf_head:
                model.register_buffer("surf_head_rows", surf_rows, persistent=False)
            model.zero_surface_non_owners()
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
            router_wd=float(args.router_wd),
            wd_emb=float(args.wd_emb),
            b2_cooldown_target=float(args.b2_cooldown),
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
        # CtxHomoConj (credit sr-26 / sr-34): apply conjugate symmetry on context/source (`cat 0,2,3,8`) while keeping `<tool_args>` (`cat 6,7,9`) strict JSON
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, False, False, True, False],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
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
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else max(0.25, min(1.0, anneal_min + 0.05))
        anneal_min_src = 1.0 if anneal_min >= 0.999 else max(0.50, min(1.0, anneal_min + 0.30))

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
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None, capture_moe_k: bool = False,
            fball_mult_cur: float = 1.0, emb_scale_cur: float = 0.0,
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
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                    k2 = min(mtp_cap, N_loc - 1)
                    w2_key = w2_cand + 1e-4 * torch.rand_like(w2_cand) * (w2_cand > 0.0).to(torch.float32)
                    _, idx2 = torch.topk(w2_key, k=k2, largest=True, sorted=False)
                    w2_sel = w2_cand.index_select(0, idx2)
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap, N_loc - 2)
                    w3_key = w3_cand + 1e-4 * torch.rand_like(w3_cand) * (w3_cand > 0.0).to(torch.float32)
                    _, idx3 = torch.topk(w3_key, k=k3, largest=True, sorted=False)
                    w3_sel = w3_cand.index_select(0, idx3)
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

            drop_end = max(float(args.stage2_end) + 0.06, float(args.swa_start))
            if t_frac_cur <= args.stage2_end:
                drop_scale = 1.0
            elif t_frac_cur >= drop_end:
                drop_scale = 0.0
            else:
                drop_scale = 1.0 - (t_frac_cur - args.stage2_end) / max(1e-6, drop_end - args.stage2_end)

            if args.moe_n_experts > 0:
                model.set_moe_dropout(float(args.moe_drop) * drop_scale)
            model.set_emb_dropout(float(args.emb_dropout) * drop_scale)
            p_head_cur = float(args.head_dropout) * drop_scale
            conf_beta_cur = float(args.conf_beta_max) * drop_scale
            z_loss_cur = float(args.z_loss_c) * drop_scale

            if use_direct_leaf:
                h = model.hidden(
                    ids, cos, sin, doc_keep, cu, mx,
                    log_pos=log_pos, sink_local=sink_local,
                    bf16_layer_views=opt.bf16_layer_views,
                    w_ve_all_leaf=opt.w_ve_all_leaf,
                    capture_moe_k=capture_moe_k,
                )
            else:
                h = model.hidden(
                    ids, cos, sin, doc_keep, cu, mx,
                    log_pos=log_pos, sink_local=sink_local,
                    capture_moe_k=capture_moe_k,
                )
            if do_prof:
                ev1.record()

            h_ce = F.dropout(h, p=p_head_cur, training=True) if p_head_cur > 0.0 else h
            conf_mask_cur = ((cat_tgt != 7).to(torch.float32) * vf) if (args.conf_copy_safe and conf_beta_cur > 0.0) else None
            surf_h_rows = getattr(model, "surf_head_rows", None)
            W_head_eff = model.compose_head_weight(opt.head_act) if surf_h_rows is not None else opt.head_act
            loss_main = CK.FusedDenseBF16CE.apply(
                h_ce, W_head_eff, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True, conf_beta_cur, z_loss_cur, conf_mask_cur,
                surf_h_rows,
            )

            total_loss = loss_main
            if mtp_active:
                W_det = W_head_eff.detach()
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    with torch.no_grad():
                        e1_2 = model.embed_tokens(tgt.index_select(0, idx2))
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
                        e1_3 = model.embed_tokens(tgt.index_select(0, idx3))
                        e2_3 = model.embed_tokens(tgt.index_select(0, idx3 + 1))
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
                    lv = opt.bf16_layer_views[l_idx]
                    w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf = lv[0], lv[1], lv[2], lv[3]
                    g_uvqk = torch.cat(
                        [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                    )
                    w_uvqk_leaf.grad = g_uvqk
                    wo_leaf.grad = blk.w_o.weight.grad
                    if blk.mlp_dim > 0 and w_gu_leaf is not None:
                        w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                        w_down_leaf.grad = blk.w_down.weight.grad
                    if blk.moe_n_experts > 0 and len(lv) >= 6:
                        exp_gu_l, exp_down_l = lv[4], lv[5]
                        for e in range(blk.moe_n_experts):
                            gg = blk.w_exp_gate[e].weight.grad
                            gu = blk.w_exp_up[e].weight.grad
                            gd = blk.w_exp_down[e].weight.grad
                            if gg is not None and gu is not None:
                                exp_gu_l[e].grad = torch.cat([gg, gu], dim=0)
                            if gd is not None:
                                exp_down_l[e].grad = gd
                if opt.w_ve_all_leaf is not None:
                    opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
                for p in opt.muon_params:
                    p.grad = None

            st = opt.step(
                lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
                fball_mult=fball_mult_cur, emb_target_scale=emb_scale_cur,
            )
            if args.moe_n_experts > 0:
                beta_freeze = max(float(args.stage2_end) + 0.06, float(args.swa_start))
                eta_b = float(args.moe_eta_beta) if (lr_cur > 0.0 and t_frac_cur < beta_freeze) else 0.0
                f_load = model.step_router_beta(eta_b, use_ddp=(use_ddp and world > 1))
                st["moe_load"] = f_load
                if capture_moe_k:
                    st["moe_cat_k"] = model.collect_moe_cat_k(cat_tgt, valid)
            if args.ema_enable and lr_cur > 0.0 and t_frac_cur >= float(args.ema_start):
                opt.update_ema(float(args.ema_decay))

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr_ratio = lr_cur / max(1e-12, peak_lr)
                    mtp_lr = peak_mtp_lr * mtp_lr_ratio
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                        grp["weight_decay"] = 0.01 * mtp_lr_ratio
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

        # 7. Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes (CPU `init_sd` saves 1.7 GiB HBM)
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        seen_warm_shapes = set()
        for s_i, (T_s, B_s, _) in enumerate(stages):
            if device.type != "cuda" and s_i > 0:
                break
            if (T_s, B_s) in seen_warm_shapes:
                continue
            seen_warm_shapes.add((T_s, B_s))
            n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
            warm_tf = 0.05 if s_i < 2 else 0.80
            warm_loader = StageLoader(
                toks_train_cur, cats_train_cur, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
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
            toks_train_cur, cats_train_cur, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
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
        post_cal_reserve_s = 10.5 if args.swa_enable else (5.5 if args.ema_enable else 0.0)
        step_budget_s = max(10.0, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"train_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s",
                flush=True,
            )

        # 8. Clocked Speedrun Training Loop + In-Loop TM-SARS & Extra Hot-Swap + Trajectory SWA + Static Temp Cal
        step = 0
        stage_steps = 0
        loader_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        stage_log = []
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
        hs_status_t = torch.zeros(1, dtype=torch.int32, device=device)
        elapsed_s = 0.0
        avg_dt = 0.08
        last_sync_step = 0
        last_sync_tot = 0.0
        fball_F_prev = 0.0
        finalized_in_clock = False
        ema_info = {"enabled": bool(args.ema_enable or args.swa_enable), "used_ema": False}
        temp_cal_info = {"enabled": bool(args.static_temp_cal), "applied": False, "tau": 1.0}
        mem_curve = []
        eff_milestones_str = (
            "120,240,360,480,720,960"
            if (args.sub10_proxy and args.mem_milestones_m == "260,520,780,1500,2500")
            else args.mem_milestones_m
        )
        mem_milestones = (
            [int(round(float(x.strip()) * 1_000_000)) for x in eff_milestones_str.split(",") if x.strip()]
            if (args.mem_eval_enable and args.max_steps == 0)
            else []
        )
        next_mem_idx = 0
        n_swa_snaps = max(1, int(args.swa_snaps))
        swa_targets = (
            [
                float(args.swa_start) + (0.99 - float(args.swa_start)) * k / float(max(1, n_swa_snaps - 1))
                for k in range(n_swa_snaps)
            ]
            if args.swa_enable
            else []
        )
        next_swa_idx = 0

        def _build_combined_extra_pkg(ex_raw):
            """Rank-0 helper: computes combined `(base + extra/a)` selection plan strictly excluding all `train_excl_set` repos/prompts."""
            n_base = len(offs)
            ex_offs_rel = np.asarray(ex_raw["offs"], dtype=np.int64)
            n_ex = len(ex_offs_rel)
            if n_ex <= 0:
                return None
            ex_ph = np.asarray(ex_raw["ph"], dtype=np.uint64)
            ex_sh = np.asarray(ex_raw["sh"], dtype=np.uint64)
            ex_res = np.asarray(ex_raw["res"], dtype=np.int8)
            ex_repos = list(ex_raw["repos"])
            ex_insts = list(ex_raw["insts"])
            ex_langs = list(ex_raw["langs"])

            excl_repos = set()
            excl_phs = set()
            for d_i in train_excl_set:
                if 0 <= int(d_i) < n_base:
                    if active_meta_r0 is not None and int(d_i) < len(active_meta_r0[1]):
                        rk = active_meta_r0[1][int(d_i)]
                        if rk:
                            excl_repos.update(_canon_repo_keys(rk))
                    if int(d_i) < len(repo_fb_list):
                        rk2 = repo_fb_list[int(d_i)]
                        if rk2:
                            excl_repos.update(_canon_repo_keys(rk2))
                    ph_v = int(prompt_hashes[int(d_i)])
                    if ph_v != 0:
                        excl_phs.add(ph_v)

            local_ex_excl = set()
            for j in range(n_ex):
                ex_rks = _canon_repo_keys(ex_repos[j]) if ex_repos[j] else set()
                if (ex_rks and (ex_rks & excl_repos)) or (int(ex_ph[j]) != 0 and int(ex_ph[j]) in excl_phs):
                    local_ex_excl.add(j)

            ex_srcs = list(ex_raw.get("srcs") or (["extra_a"] * n_ex))
            ex_active_meta = (ex_res, ex_repos, ex_insts, ex_langs, ex_srcs)
            p_inc_ex, repo_ids_ex, ex_sel_stats = compute_selection_plan(
                ex_offs_rel, ex_active_meta, ex_ph, local_ex_excl,
                T=args.seq_len,
                one_win_per_sess=bool(args.one_win_per_sess),
                tier_a_frac=args.tier_a_frac,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
            )
            rel_w = float(max(0.0, min(1.0, float(args.extra_rel_weight))))
            p_inc_ex = (p_inc_ex.astype(np.float32) * rel_w).astype(np.float32)
            for j in local_ex_excl:
                p_inc_ex[j] = 0.0

            comb_ph = np.concatenate([prompt_hashes, ex_ph], axis=0)
            comb_sh = np.concatenate([sess_hashes, ex_sh], axis=0)
            comb_shard_of, comb_n_prompts, comb_eff_shards = assign_shards_from_prompt_hashes(
                comb_ph, args.stratify_shards, args.seed + 1000
            )
            comb_offs = np.concatenate([offs, ex_offs_rel + int(len(toks))], axis=0)
            comb_p_inc = np.concatenate([p_inc, p_inc_ex], axis=0)
            rid_off = (int(repo_ids.max()) + 1) if len(repo_ids) > 0 else 0
            comb_repo_ids = np.concatenate([repo_ids, repo_ids_ex + rid_off], axis=0)
            comb_excl_list = sorted(train_excl_set | {n_base + j for j in local_ex_excl})
            ex_meta_summary = {
                "mounted": True,
                "n_docs": int(n_ex),
                "subsets": dict(ex_raw.get("subsets", {})),
                "total_toks": int(ex_raw["total_toks"]),
                "n_excl_holdout_leak": int(len(local_ex_excl)),
                "rel_weight": round(rel_w, 4),
                "worker_s": round(float(ex_raw.get("elapsed_s", 0.0)), 2),
                "sel": ex_sel_stats,
            }
            return (
                str(ex_raw["tok_path"]),
                str(ex_raw["cat_path"]),
                int(ex_raw["total_toks"]),
                comb_offs,
                comb_shard_of,
                int(comb_eff_shards),
                comb_sh,
                comb_p_inc,
                comb_repo_ids,
                comb_excl_list,
                ex_meta_summary,
            )

        def _poll_and_apply_meta_hotswap(wait_s: float = 0.0, reload_loader: bool = False):
            nonlocal meta_pending, active_meta_r0, cal_fit_docs, val_eval_docs, train_seen_docs, train_excl_set
            nonlocal p_inc, repo_ids, sel_stats, meta_s, meta_err, loader, loader_steps
            nonlocal base_resampler, cd_resampler, offs_train_cur, shard_of_cur, eff_shards_cur, sess_hashes_cur, extra_info
            if not meta_pending:
                return False
            raw_m2 = None
            meta_s2 = 0.0
            meta_err2 = None
            if rank == 0:
                try:
                    raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=wait_s, force_kill=False)
                    if raw_m2 is not None:
                        hs_status_t[0] = 1
                    elif meta_err2 == "running":
                        hs_status_t[0] = 0
                    else:
                        hs_status_t[0] = 2
                except BaseException as exc:
                    traceback.print_exc()
                    meta_err2 = repr(exc)
                    hs_status_t[0] = 2
            if use_ddp:
                dist.broadcast(hs_status_t, src=0)
            st_code = int(hs_status_t.item())
            if st_code == 0:
                return False
            if st_code == 2:
                meta_pending = False
                if rank == 0:
                    meta_s, meta_err = round(meta_s2, 2), meta_err2
                    print(f"[meta_hotswap] kept_intrinsic meta_s={meta_s:.1f}s err={meta_err}", flush=True)
                return False

            if rank == 0:
                try:
                    act_m2 = _slice_raw_meta(raw_m2)
                    active_meta_r0 = act_m2
                    fit2, val2, excl2 = split_and_guard_holdout_docs(
                        offs, act_m2, prompt_hashes, k_cal_fit, k_val_eval,
                        args.seed, args.seq_len, prev_fit=hold_fit_pool, prev_val=hold_val_pool,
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
                    p_inc2_cd, _, sel_cd2_stats = compute_selection_plan(
                        offs, act_m2, prompt_hashes, excl2,
                        T=args.seq_len,
                        one_win_per_sess=bool(args.one_win_per_sess),
                        tier_a_frac=max(float(args.tier_a_frac), 0.95),
                        repo_alpha=args.repo_alpha,
                        res0_rel=min(float(args.res0_rel), 0.04),
                        dup_rel=args.dup_rel,
                        res1_target_mode=True,
                    )
                    sel_stats2["cd_exp_kept_B"] = sel_cd2_stats.get("exp_kept_B", 0.0)
                    sel_stats2["cd_res1_share"] = sel_cd2_stats.get("res1_share", -1.0)
                    sel_stats2["meta_hotswapped"] = True
                    sel_stats2["hotswap_step"] = int(step)
                    sel_stats2["n_val_eval"] = len(val2)
                    seen2 = _pick_train_seen_docs(
                        offs, act_m2, p_inc2, excl2, len(val2), args.seed, args.seq_len
                    )
                    sel_stats2["n_train_seen"] = len(seen2)
                    hs_pkg = (fit2, val2, seen2, sorted(excl2), p_inc2, p_inc2_cd, repo_ids2, sel_stats2, round(meta_s2, 2), meta_err2)
                except BaseException as exc:
                    traceback.print_exc()
                    hs_pkg = ("__ERR__", repr(exc))
            else:
                hs_pkg = None
            if use_ddp:
                hs_list = [hs_pkg]
                dist.broadcast_object_list(hs_list, src=0)
                hs_pkg = hs_list[0]
            if isinstance(hs_pkg, tuple) and len(hs_pkg) == 2 and hs_pkg[0] == "__ERR__":
                meta_pending = False
                if rank == 0:
                    print(f"[meta_hotswap] rank0_err={hs_pkg[1]}; keeping initial plan", flush=True)
                return False

            cal_fit_docs, val_eval_docs, train_seen_docs, excl2_l, p_inc, p_inc2_cd, repo_ids, sel_stats, meta_s, meta_err = hs_pkg
            meta_pending = False
            train_excl_set = set(excl2_l)
            base_resampler = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
            cd_resampler = GoldenEpochResampler(p_inc2_cd, repo_ids, train_excl_set, seed=args.seed + 977)

            if extra_mounted and not in_extra_cooldown:
                re_ex_pkg = None
                if rank == 0:
                    try:
                        re_ex_pkg = _build_combined_extra_pkg(extra_raw_cache) if extra_raw_cache is not None else ("__ERR__", "no_cache")
                    except BaseException as exc:
                        traceback.print_exc()
                        re_ex_pkg = ("__ERR__", repr(exc))
                if use_ddp:
                    re_list = [re_ex_pkg]
                    dist.broadcast_object_list(re_list, src=0)
                    re_ex_pkg = re_list[0]
                if re_ex_pkg is not None and not (isinstance(re_ex_pkg, tuple) and len(re_ex_pkg) == 2 and re_ex_pkg[0] == "__ERR__"):
                    (
                        _, _, _, comb_offs, comb_shard_of, comb_eff_shards,
                        comb_sh, comb_p_inc, comb_repo_ids, comb_excl_list, ex_meta_summary,
                    ) = re_ex_pkg
                    offs_train_cur = comb_offs
                    shard_of_cur = comb_shard_of
                    eff_shards_cur = comb_eff_shards
                    sess_hashes_cur = comb_sh
                    resampler_box[0] = GoldenEpochResampler(comb_p_inc, comb_repo_ids, set(comb_excl_list), seed=args.seed + 1777)
                    extra_info.update(ex_meta_summary)
            else:
                resampler_box[0] = cd_resampler if in_extra_cooldown else base_resampler

            if reload_loader and loader is not None:
                ep_hs, frac_hs = loader.cursor_state(loader_steps)
                loader.stop()
                epoch_cache.clear()
                loader_steps = 0
                loader = StageLoader(
                    toks_train_cur, cats_train_cur, cur_T, cur_B, rank, world, args.seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    start_ep=ep_hs, start_frac=frac_hs,
                    orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                )
            else:
                epoch_cache.clear()
            if rank == 0:
                print(
                    f"[meta_hotswap] step={step} meta_s={meta_s:.1f}s err={meta_err} sel={sel_stats}",
                    flush=True,
                )
            return True

        def _poll_and_apply_extra_hotswap(wait_s: float = 0.0, reload_loader: bool = False):
            """Collective-guarded `/data/train/extra/{a,b1_res1}` Stage-2 mount (`00:45 UTC` & `01:20 UTC` compliant)."""
            nonlocal extra_pending, extra_mounted, extra_raw_cache, extra_info
            nonlocal toks_train_cur, cats_train_cur, offs_train_cur, shard_of_cur, eff_shards_cur, sess_hashes_cur
            nonlocal loader, loader_steps
            if (not extra_pending) or extra_mounted or in_extra_cooldown:
                return False
            ex_raw = None
            ex_s = 0.0
            ex_err = None
            if rank == 0:
                try:
                    if extra_streamer is None:
                        ex_err = "no_streamer"
                        hs_status_t[0] = 2
                    else:
                        ex_raw, ex_s, ex_err = extra_streamer.try_join(max_wait_s=wait_s, force_kill=False)
                        if ex_raw is not None:
                            hs_status_t[0] = 1
                        elif ex_err == "running":
                            hs_status_t[0] = 0
                        else:
                            hs_status_t[0] = 2
                except BaseException as exc:
                    traceback.print_exc()
                    ex_err = repr(exc)
                    hs_status_t[0] = 2
            if use_ddp:
                dist.broadcast(hs_status_t, src=0)
            st_code = int(hs_status_t.item())
            if st_code == 0:
                return False
            if st_code == 2:
                extra_pending = False
                extra_info["error"] = str(ex_err)
                if rank == 0:
                    print(f"[extra_a] skipped elapsed={ex_s:.1f}s err={ex_err}", flush=True)
                return False

            if rank == 0:
                try:
                    extra_raw_cache = ex_raw
                    ex_pkg = _build_combined_extra_pkg(ex_raw)
                    if ex_pkg is None:
                        ex_pkg = ("__ERR__", "empty_extra_a")
                except BaseException as exc:
                    traceback.print_exc()
                    ex_pkg = ("__ERR__", repr(exc))
            else:
                ex_pkg = None
            if use_ddp:
                ex_list = [ex_pkg]
                dist.broadcast_object_list(ex_list, src=0)
                ex_pkg = ex_list[0]
            if ex_pkg is None or (isinstance(ex_pkg, tuple) and len(ex_pkg) == 2 and ex_pkg[0] == "__ERR__"):
                extra_pending = False
                err_msg = ex_pkg[1] if isinstance(ex_pkg, tuple) else "none"
                extra_info["error"] = str(err_msg)
                if rank == 0:
                    print(f"[extra_a] rank0_build_err={err_msg}; continuing on /data/train", flush=True)
                return False

            (
                ex_tok_path, ex_cat_path, ex_tot_toks, comb_offs, comb_shard_of, comb_eff_shards,
                comb_sh, comb_p_inc, comb_repo_ids, comb_excl_list, ex_meta_summary,
            ) = ex_pkg

            mm_ok_t = torch.ones(1, dtype=torch.int32, device=device)
            ex_tok_mm = None
            ex_cat_mm = None
            try:
                ex_tok_mm = np.memmap(ex_tok_path, dtype=np.uint16, mode="r", shape=(ex_tot_toks,))
                ex_cat_mm = np.memmap(ex_cat_path, dtype=np.uint8, mode="r", shape=(ex_tot_toks,))
            except BaseException:
                traceback.print_exc()
                mm_ok_t[0] = 0
            if use_ddp:
                dist.all_reduce(mm_ok_t, op=dist.ReduceOp.MIN)
            if int(mm_ok_t.item()) != 1:
                extra_pending = False
                extra_info["error"] = "rank_memmap_open_failed"
                if rank == 0:
                    print("[extra_a] memmap open failed on >=1 rank; continuing on /data/train", flush=True)
                return False

            if loader is not None:
                ep_sv, fr_sv = loader.cursor_state(loader_steps)
                base_cursor_saved[0] = int(ep_sv)
                base_cursor_saved[1] = float(fr_sv)

            toks_train_cur = _ConcatMemmap(toks, ex_tok_mm)
            cats_train_cur = _ConcatMemmap(cats_mmap, ex_cat_mm)
            offs_train_cur = comb_offs
            shard_of_cur = comb_shard_of
            eff_shards_cur = comb_eff_shards
            sess_hashes_cur = comb_sh
            resampler_box[0] = GoldenEpochResampler(comb_p_inc, comb_repo_ids, set(comb_excl_list), seed=args.seed + 1777)
            extra_pending = False
            extra_mounted = True
            ex_meta_summary["mount_step"] = int(step)
            ex_meta_summary["poll_s"] = round(float(ex_s), 2)
            extra_info.update(ex_meta_summary)

            if reload_loader and loader is not None:
                loader.stop()
                epoch_cache.clear()
                loader_steps = 0
                loader = StageLoader(
                    toks_train_cur, cats_train_cur, cur_T, cur_B, rank, world, args.seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    start_ep=0, start_frac=0.0,
                    orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                )
            else:
                epoch_cache.clear()
            if rank == 0:
                print(
                    f"[extra_a_mount] step={step} docs={ex_meta_summary['n_docs']} "
                    f"toks={ex_tot_toks/1e9:.3f}B excl_leak={ex_meta_summary['n_excl_holdout_leak']} "
                    f"rel_w={ex_meta_summary['rel_weight']} worker_s={ex_meta_summary['worker_s']}s",
                    flush=True,
                )
            return True

        while True:
            step += 1
            stage_steps += 1
            loader_steps += 1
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
                cooldown_shape=args.cooldown_shape,
            )
            ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * ratio
            fball_F_cur = max(
                fball_F_prev,
                wsd_lr_integral_frac(t_frac_sched, args.wsd_decay, args.min_lr_frac, args.cooldown_shape),
            )
            dF_step = fball_F_cur - fball_F_prev
            if lr_cur > 0.0:
                fball_F_prev = fball_F_cur
            fball_mult_cur = (
                (float(args.fball_final_scale) ** dF_step)
                if (lr_cur > 0.0 and 0.0 < float(args.fball_final_scale) < 0.999999)
                else 1.0
            )
            emb_scale_cur = (
                (float(args.emb_fball_scale) ** fball_F_cur)
                if (lr_cur > 0.0 and 0.0 < float(args.emb_fball_scale) < 0.999999)
                else 0.0
            )

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
            do_log_step = (step == 1) or (step % args.log_every == 0)
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                capture_moe_k=do_log_step,
                fball_mult_cur=fball_mult_cur, emb_scale_cur=emb_scale_cur,
            )
            if args.swa_enable and lr_cur > 0.0 and next_swa_idx < len(swa_targets) and t_frac_sched >= swa_targets[next_swa_idx]:
                is_late_snap = next_swa_idx >= max(1, len(swa_targets) // 2)
                n_sn = opt.swa_add_snapshot(is_late_half=is_late_snap)
                if rank == 0:
                    print(
                        f"[swa_snap] idx={n_sn}/{len(swa_targets)} late={int(is_late_snap)} step={step} t_frac={t_frac_sched:.4f}",
                        flush=True,
                    )
                next_swa_idx += 1

            should_finalize_now = (not finalized_in_clock) and (
                (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )
            _poll_mod = 3 if (0 < args.max_steps <= 64) else 50
            if meta_pending and (should_finalize_now or (step % _poll_mod == 0)):
                _poll_and_apply_meta_hotswap(
                    wait_s=(0.10 if should_finalize_now else 0.0),
                    reload_loader=(not should_finalize_now),
                )
            if (
                extra_pending
                and not should_finalize_now
                and cur_stage_idx >= 1
                and t_frac_sched < float(args.extra_cooldown_start) - 0.05
                and (step % _poll_mod == 0)
            ):
                _poll_and_apply_extra_hotswap(wait_s=(2.0 if (0 < args.max_steps <= 64) else 0.0), reload_loader=True)

            if (
                not should_finalize_now
                and not finalized_in_clock
                and next_mem_idx < len(mem_milestones)
                and total_tokens >= mem_milestones[next_mem_idx]
                and len(val_eval_docs) > 0
                and len(train_seen_docs) > 0
            ):
                m_tok_target = mem_milestones[next_mem_idx]
                next_mem_idx += 1
                model.eval()
                opt.sync_fp32_to_model(use_ema=False)
                bpb_u_m, vb_m = eval_trunk_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                bpb_s_m, _ = eval_trunk_bpb(model, ctok, toks, cats_mmap, offs, train_seen_docs, rank, world)
                model.train()
                if vb_m > 0:
                    pt_m = {
                        "tag": f"tok_{m_tok_target // 1_000_000}M",
                        "step": int(step),
                        "tokens_B": round(total_tokens / 1e9, 4),
                        "train_seen_bpb": round(bpb_s_m, 6),
                        "val_unseen_bpb": round(bpb_u_m, 6),
                        "mem_gap": round(bpb_u_m - bpb_s_m, 6),
                    }
                    mem_curve.append(pt_m)
                    if rank == 0:
                        print(f"[mem_curve] {pt_m}", flush=True)

            if should_finalize_now:
                if args.swa_enable and lr_cur > 0.0 and getattr(opt, "_swa_n", 0) < len(swa_targets) and t_frac_sched >= float(args.swa_start):
                    opt.swa_add_snapshot(is_late_half=True)
                model.eval()
                opt._raw_adam_backup = None
                opt.sync_fp32_to_model(use_ema=False)
                bpb_raw_val, val_b_raw = (0.0, 0)
                if len(val_eval_docs) > 0 and (args.swa_enable or args.ema_enable or args.mem_eval_enable):
                    bpb_raw_val, val_b_raw = eval_trunk_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                if args.mem_eval_enable and len(train_seen_docs) > 0 and val_b_raw > 0:
                    bpb_seen_raw, _ = eval_trunk_bpb(model, ctok, toks, cats_mmap, offs, train_seen_docs, rank, world)
                    pt_rec = {
                        "tag": "final_raw",
                        "step": int(step),
                        "tokens_B": round(total_tokens / 1e9, 4),
                        "train_seen_bpb": round(bpb_seen_raw, 6),
                        "val_unseen_bpb": round(bpb_raw_val, 6),
                        "mem_gap": round(bpb_raw_val - bpb_seen_raw, 6),
                    }
                    mem_curve.append(pt_rec)
                    if rank == 0:
                        print(f"[mem_curve] {pt_rec}", flush=True)

                if args.swa_enable and getattr(opt, "_swa_n", 0) >= 2 and val_b_raw > 0:
                    t_swa0 = time.perf_counter()
                    swa_cands = [
                        ("euc_0.8", 0.8, False, None),
                        ("euc_0.9", 0.9, False, None),
                        ("euc_1.0", 1.0, False, None),
                        ("sph_0.7", 0.7, True, None),
                        ("sph_0.8", 0.8, True, None),
                        ("sph_1.0", 1.0, True, None),
                    ]
                    if (
                        getattr(opt, "_swa_early_n", 0) >= 1
                        and getattr(opt, "_swa_late_n", 0) >= 1
                    ):
                        swa_cands.extend([
                            ("euc_lawa", 1.0, False, 0.0),
                            ("lawa_sph", 1.0, True, 0.0),
                        ])
                        if args.bema_enable:
                            swa_cands.append(("bema_0.30", 1.0, True, 0.30))
                    if 0 < args.max_steps <= 16:
                        swa_cands = [("euc_0.9", 0.9, False, None), ("sph_0.8", 0.8, True, None)]
                    cand_scores = {"raw": round(bpb_raw_val, 6)}
                    best_name, best_alpha, best_sph, best_bema, best_bpb = "raw", 0.0, False, None, bpb_raw_val
                    for cname, calpha, csph, cbema in swa_cands:
                        opt.sync_swa_candidate_to_model(alpha=calpha, sphere_retract=csph, bema_beta=cbema)
                        cbpb, _ = eval_trunk_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                        cand_scores[cname] = round(cbpb, 6)
                        if cbpb < best_bpb - 1e-5:
                            best_name, best_alpha, best_sph, best_bema, best_bpb = cname, calpha, csph, cbema, cbpb
                    opt.sync_swa_candidate_to_model(
                        alpha=best_alpha, sphere_retract=best_sph, bema_beta=best_bema
                    )
                    used_any_swa = (best_alpha > 0.0) or (best_bema is not None)
                    if used_any_swa and args.mem_eval_enable and len(train_seen_docs) > 0:
                        bpb_seen_swa, _ = eval_trunk_bpb(model, ctok, toks, cats_mmap, offs, train_seen_docs, rank, world)
                        pt_swa = {
                            "tag": f"post_{best_name}",
                            "step": int(step),
                            "tokens_B": round(total_tokens / 1e9, 4),
                            "train_seen_bpb": round(bpb_seen_swa, 6),
                            "val_unseen_bpb": round(best_bpb, 6),
                            "mem_gap": round(best_bpb - bpb_seen_swa, 6),
                        }
                        mem_curve.append(pt_swa)
                        if rank == 0:
                            print(f"[mem_curve] {pt_swa}", flush=True)
                    ema_info = {
                        "enabled": True,
                        "mode": "trajectory_lawa_swa",
                        "n_snaps": int(getattr(opt, "_swa_n", 0)),
                        "n_early": int(getattr(opt, "_swa_early_n", 0)),
                        "n_late": int(getattr(opt, "_swa_late_n", 0)),
                        "used_ema": bool(used_any_swa),
                        "chosen": best_name,
                        "raw_bpb": round(bpb_raw_val, 6),
                        "best_bpb": round(best_bpb, 6),
                        "delta_bpb": round(best_bpb - bpb_raw_val, 6),
                        "cand_scores": cand_scores,
                        "val_bytes": int(val_b_raw),
                        "eval_s": round(time.perf_counter() - t_swa0, 2),
                    }
                    if rank == 0:
                        print(f"[swa_select] {ema_info}", flush=True)
                elif args.ema_enable and getattr(opt, "_ema_steps", 0) > 0 and len(val_eval_docs) > 0:
                    t_ema0 = time.perf_counter()
                    bpb_raw = bpb_raw_val if val_b_raw > 0 else eval_trunk_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)[0]
                    val_b = val_b_raw
                    opt.sync_fp32_to_model(use_ema=True)
                    bpb_ema, _ = eval_trunk_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                    use_ema_win = bool(val_b > 0 and bpb_ema < bpb_raw - 1e-5)
                    if not use_ema_win:
                        opt.sync_fp32_to_model(use_ema=False)
                    ema_info = {
                        "enabled": True,
                        "used_ema": use_ema_win,
                        "raw_bpb": round(bpb_raw, 6),
                        "ema_bpb": round(bpb_ema, 6),
                        "delta_bpb": round(bpb_ema - bpb_raw, 6),
                        "val_bytes": int(val_b),
                        "eval_s": round(time.perf_counter() - t_ema0, 2),
                    }
                    if rank == 0:
                        print(f"[ema_select] {ema_info}", flush=True)

                # Fold compile-away `SurfaceEmbedding` rows into `model.embed.weight` -> 0.000ms inference cost!
                model.fold_surface_rows()
                opt.swa_free()

                # Zero-cost unseen-repo static temperature fold into `model.lm_head.weight` -> 0.000ms inference cost!
                if args.static_temp_cal and len(val_eval_docs) > 0:
                    temp_cal_info = calibrate_and_fold_static_temperature(
                        model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world
                    )
                    if rank == 0:
                        print(f"[static_temp_cal] {temp_cal_info}", flush=True)
                    if temp_cal_info.get("applied") and args.mem_eval_enable and len(train_seen_docs) > 0:
                        bpb_seen_tc, _ = eval_trunk_bpb(model, ctok, toks, cats_mmap, offs, train_seen_docs, rank, world)
                        pt_tc = {
                            "tag": f"post_tau_{temp_cal_info['tau']:.3f}",
                            "step": int(step),
                            "tokens_B": round(total_tokens / 1e9, 4),
                            "train_seen_bpb": round(bpb_seen_tc, 6),
                            "val_unseen_bpb": round(float(temp_cal_info["post_bpb"]), 6),
                            "mem_gap": round(float(temp_cal_info["post_bpb"]) - bpb_seen_tc, 6),
                        }
                        mem_curve.append(pt_tc)
                        if rank == 0:
                            print(f"[mem_curve] {pt_tc}", flush=True)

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
                    except BaseException:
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

            if rank == 0 and (step == 1 or step % args.log_every == 0 or finalized_in_clock or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = clock.total()
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                moe_str = ""
                if st.get("moe_load") is not None:
                    fl = st["moe_load"]
                    f_min = float(fl.min().item())
                    f_max = float(fl.max().item())
                    f_mean = float(fl.mean().item())
                    ck = st.get("moe_cat_k")
                    ck_s = f" k(syn/cpy/ctx)={ck}" if ck is not None else ""
                    moe_str = f" moe_f=({f_min:.2f}/{f_mean:.2f}/{f_max:.2f}){ck_s}"
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f}){moe_str}",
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
                        try:
                            ctrl_t[0] = float(clock.total())
                        except BaseException:
                            traceback.print_exc()
                            ctrl_t[0] = float(elapsed_s)
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t.item())
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = elapsed_s / max(1.0, step_budget_s)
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

                    if meta_pending:
                        _poll_and_apply_meta_hotswap(wait_s=0.25, reload_loader=False)

                    next_stage_idx = cur_stage_idx + 1
                    entering_extra_cooldown = (
                        not args.stage3_double
                        and float(cur_end_frac) >= float(args.extra_cooldown_start) - 1e-4
                        and (extra_mounted or extra_pending)
                    )
                    if entering_extra_cooldown:
                        in_extra_cooldown = True
                        if extra_pending:
                            extra_pending = False
                        toks_train_cur = toks
                        cats_train_cur = cats_mmap
                        offs_train_cur = offs
                        shard_of_cur = shard_of
                        eff_shards_cur = eff_shards
                        sess_hashes_cur = sess_hashes
                        resampler_box[0] = cd_resampler
                        epoch_cache.clear()
                        if extra_mounted:
                            ep_next = int(base_cursor_saved[0])
                            frac_next = float(base_cursor_saved[1])
                        extra_info["cooldown_restored"] = True
                        extra_info["cooldown_step"] = int(step)
                        if rank == 0:
                            print(
                                f"[extra_a_cooldown] step={step} t_frac={t_frac_next:.3f} -> restored 100% /data/train res1-cd "
                                f"(cursor ep={ep_next}, frac={frac_next:.3f})",
                                flush=True,
                            )
                    elif next_stage_idx == 1 and extra_pending and t_frac_next < float(args.extra_cooldown_start) - 0.03:
                        base_cursor_saved[0] = int(ep_next)
                        base_cursor_saved[1] = float(frac_next)
                        ex_w = 2.0 if (0 < args.max_steps <= 16) else 0.25
                        if _poll_and_apply_extra_hotswap(wait_s=ex_w, reload_loader=False):
                            ep_next, frac_next = 0, 0.0

                    cur_stage_idx = next_stage_idx
                    cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    loader_steps = 0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        toks_train_cur, cats_train_cur, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                    )
                    if rank == 0:
                        print(
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                            f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                            flush=True,
                        )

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

        if not finalized_in_clock:
            model.eval()
            opt.sync_fp32_to_model(use_ema=False)
            model.fold_surface_rows()
            opt.swa_free()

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
                        "system_macros": len(ctok.system_bodies),
                        "conj_stats": conj_stats,
                        "selection": sel_stats,
                        "extra_a": extra_info,
                        "sub10_proxy": bool(args.sub10_proxy),
                        "dual_surface": {
                            "use_surface_emb": bool(args.use_surface_emb),
                            "use_surf_head": bool(args.use_surf_head),
                            "head_row_eq": float(args.head_row_eq),
                        },
                        "anti_mem": {
                            "conf_beta_max": float(args.conf_beta_max),
                            "conf_copy_safe": bool(args.conf_copy_safe),
                            "z_loss_c": float(args.z_loss_c),
                            "fball_final_scale": float(args.fball_final_scale),
                            "emb_fball_scale": float(args.emb_fball_scale),
                        },
                        "ema": ema_info,
                        "static_temp_cal": temp_cal_info,
                        "mem_curve": mem_curve,
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                    },
                }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                print(
                    f"[done] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                    f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                    f"macros={len(ctok.system_bodies)} stages={stage_log} ema={ema_info} temp_cal={temp_cal_info}",
                    flush=True,
                )
            except BaseException as exc:
                traceback.print_exc()
                save_err = repr(exc)
        if use_ddp and dist.is_initialized():
            err_box = [save_err]
            dist.broadcast_object_list(err_box, src=0)
            save_err = err_box[0]
        if save_err is not None:
            raise RuntimeError(f"Rank-0 final save failed: {save_err}")
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if meta_scanner is not None:
            meta_scanner.close()
        if extra_streamer is not None:
            extra_streamer.close()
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
    if len(sys.argv) > 1 and sys.argv[1] == "--_extra_a_worker":
        _run_extra_a_worker(sys.argv[2:])
        return
    _run_main()


if __name__ == "__main__":
    main()
