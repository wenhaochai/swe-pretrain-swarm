"""Zero-Pad Heterogeneous K=2 Speedrun (`Wide-16L 402.7M` + `Deep-24L 495.1M`)
+ Gen-10 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Inter-Layer Fused IsoCTW U-GAU
+ `IsoHomoCopyTikTok` + 396-CTA Branchless BF16 SMEM `HomoConj-CE` + Sync-Free `TF-MTP-{2,3}`
+ Zero-Padding 2-Bucket ZeRO-1 `ShardedSplitMuonH` (`emb_wd=0.03`) + Dual-Window SWA + Stage-3 `synth_prior` Anneal
+ Strictly In-Clock Per-Member 2TS+MLP DynEval + Calibrated Log-Linear Ensemble Mixer
+ Split-Gutter Compaction `4096D` Joint `MultiScaleSessionPointer` + `<eos>`-Isolated `RenderCopyV3` (`sr-18/exp03`).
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


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=0.84)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument(
        "--window_schedule",
        type=str,
        default="1024,2048,8192,-1,1024,2048,8192,-1,1024,2048,8192,-1,1024,2048,8192,-1,1024,2048,8192,-1,1024,2048,8192,-1",
    )
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--max_micro_toks", type=int, default=32768)
    ap.add_argument("--surf_emb", type=int, default=1)
    ap.add_argument("--drop_p", type=float, default=0.025)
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
    ap.add_argument("--stage3_double_batch", type=int, default=-1)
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
    ap.add_argument("--tier_a_frac", type=float, default=0.84)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.28)
    ap.add_argument("--dup_rel", type=float, default=0.28)
    ap.add_argument("--meta_timeout_s", type=float, default=90.0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=4000)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=64.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=200.0)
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
    ap.add_argument("--synth_prior", type=int, default=1)
    ap.add_argument("--synth_anneal_start", type=float, default=0.62)
    ap.add_argument("--synth_anneal_end", type=float, default=0.80)
    ap.add_argument("--emb_wd", type=float, default=0.03)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Heterogeneous K=2 Ensemble (`Wide-16L 402.7M` + `Deep-24L 495.1M`, 0.0% Muon shard pad on world=8)
    ap.add_argument("--ensemble_k", type=int, default=2)
    ap.add_argument("--m0_layers", type=int, default=-1)
    ap.add_argument("--m0_hidden", type=int, default=-1)
    ap.add_argument("--m0_mlp_dim", type=int, default=-1)
    ap.add_argument("--m0_heads", type=int, default=-1)
    ap.add_argument("--m0_kv_heads", type=int, default=-1)
    ap.add_argument("--m0_rope_theta", type=float, default=-1.0)
    ap.add_argument("--m0_window_schedule", type=str, default="")
    ap.add_argument("--m0_time_share", type=float, default=0.465)
    ap.add_argument("--m0_lr_mult", type=float, default=0.86)
    ap.add_argument("--m0_seed_off", type=int, default=0)
    ap.add_argument("--m0_rot_off", type=int, default=0)
    ap.add_argument("--m1_seed_off", type=int, default=1337)
    ap.add_argument("--m1_rot_off", type=int, default=1)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Speedrun Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--dyn_eval", type=int, default=1)
    ap.add_argument("--dyn_holdout_docs", type=int, default=32)
    ap.add_argument("--dyn_chunk", type=int, default=256)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--ema_enable", type=int, default=1)
    ap.add_argument("--ema_start", type=float, default=0.78)
    ap.add_argument("--ema_decay", type=float, default=0.985)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_wide_start", type=float, default=0.80)
    ap.add_argument("--swa_start", type=float, default=0.90)
    ap.add_argument("--swa_every", type=int, default=2)
    ap.add_argument("--ptr_enable", type=int, default=1)
    ap.add_argument("--ptr_d", type=int, default=128)
    ap.add_argument("--ptr_fit_docs", type=int, default=96)
    ap.add_argument("--ptr_val_docs", type=int, default=32)
    ap.add_argument("--ptr_steps", type=int, default=320)
    ap.add_argument("--ptr_force_save", type=int, default=0)
    ap.add_argument("--rc_enable", type=int, default=1)
    ap.add_argument("--rc_steps", type=int, default=300)
    ap.add_argument("--target_train_wall", type=float, default=8530.0)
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

    mid_chunk = eff_chunk if smoke_mode else max(eff_chunk, 384)
    mlp_chunk = eff_chunk if smoke_mode else max(eff_chunk, 512)
    candidates = [
        static_cfg,
        {"name": "mlp_256_low", "enabled": True, "head_mode": "sph_multits", "chunk": eff_chunk, "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0, "eta_mlp": 0.08, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.24, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "mlp_256_mid", "enabled": True, "head_mode": "sph_multits", "chunk": eff_chunk, "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0, "eta_mlp": 0.14, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.26, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_256_low", "enabled": True, "head_mode": "sph_multits", "chunk": eff_chunk, "eta_ultra": 0.0, "eta_fast": 0.24, "eta_slow": 0.09, "eta_mlp": 0.0, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.25, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "mlp_384_mid", "enabled": True, "head_mode": "sph_multits", "chunk": mid_chunk, "eta_ultra": 0.0, "eta_fast": 0.24, "eta_slow": 0.09, "eta_mlp": 0.11, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.26, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_xxlow", "enabled": True, "head_mode": "sph_multits", "chunk": mlp_chunk, "eta_ultra": 0.0, "eta_fast": 0.14, "eta_slow": 0.06, "eta_mlp": 0.035, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.20, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": mlp_chunk, "eta_ultra": 0.0, "eta_fast": 0.20, "eta_slow": 0.08, "eta_mlp": 0.0, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.23, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_low", "enabled": True, "head_mode": "sph_multits", "chunk": mlp_chunk, "eta_ultra": 0.0, "eta_fast": 0.30, "eta_slow": 0.12, "eta_mlp": 0.0, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.26, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_mid", "enabled": True, "head_mode": "sph_multits", "chunk": mlp_chunk, "eta_ultra": 0.0, "eta_fast": 0.38, "eta_slow": 0.15, "eta_mlp": 0.0, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_mlp_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": mlp_chunk, "eta_ultra": 0.0, "eta_fast": 0.20, "eta_slow": 0.08, "eta_mlp": 0.05, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.24, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_mlp_low", "enabled": True, "head_mode": "sph_multits", "chunk": mlp_chunk, "eta_ultra": 0.0, "eta_fast": 0.28, "eta_slow": 0.11, "eta_mlp": 0.09, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.27, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_mlp_mid", "enabled": True, "head_mode": "sph_multits", "chunk": mlp_chunk, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.14, "eta_mlp": 0.14, "dec_fast": 0.080, "dec_slow": 0.006, "max_rel_tan": 0.29, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
    ]
    if smoke_mode:
        candidates = [candidates[0], candidates[1], candidates[4], candidates[10]]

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
            if len(ids_list) > seq_len * 3:
                ids_list = ids_list[:seq_len * 3]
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
    valid_w = (doc_bytes[valid_d] / total_bytes).cpu().numpy()
    base_bpb = cand_bpb[0]

    eligible = []
    for c_idx in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_idx]
        won_vec = (per_doc_bpb[c_idx] < per_doc_bpb[0] - 1e-6).astype(np.float64)
        wins_byte = float(np.sum(won_vec * valid_w))
        wins_unw = float(np.mean(won_vec))
        wins = max(wins_byte, wins_unw) if n_valid < 8 else wins_byte
        if gain >= 0.00012 and wins >= 0.55:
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
    n_steps: int = 280,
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
            if len(ids_list) > seq_len * 3:
                ids_list = ids_list[:seq_len * 3]
            offs_list = w_eval.token_offsets(text)
            asst_sp = assistant_spans(text)
            tc_sp = tool_call_spans(text, asst_sp)
            a_spans = tool_args_spans(text, tc_sp)
            a_bytes = span_bytes(text, a_spans)
            if a_bytes <= 0 or not offs_list:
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

            eff_steps = min(int(n_steps), 40) if smoke_mode else int(n_steps)
            lr_hi, lr_lo = 4.0e-3, 4.0e-4
            opt_rc = torch.optim.AdamW(net.parameters(), lr=lr_hi, weight_decay=1.0e-2)
            rng_rc = np.random.default_rng((int(seed), 6061))
            bsz = min(4096, n_fit_q)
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

            with torch.no_grad():
                net.eval()
                fit_dnll = _rc_delta_nll(net, F_val_t, LP_val_t, H_val_t)
                fit_gain_bpb = -float(fit_dnll.double().sum().item() / ln2) / tot_val_b
                if init_gain_bpb > fit_gain_bpb:
                    net.load_state_dict(init_sd_rc)
                    best_rc_gain = init_gain_bpb
                    rc_mode = "init"
                else:
                    best_rc_gain = fit_gain_bpb
                    rc_mode = "trained"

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


def verify_ensemble_causality(
    models: list,
    weights: list,
    member_temps: list,
    dyn_cfgs: list,
    head_fishers: list,
    ctok: M.CopyTikTok,
    device: torch.device,
    seq_len: int,
    pointer=None,
    bonus_sd=None,
) -> float:
    """Runs exact prefix-perturbation causality + cross-call statelessness check on the full K-member ensemble
    (`_EnsembleM` + per-member DynEval + split-gutter `MultiScaleSessionPointer` + `<eos>`-isolated `RenderCopyV3`).
    """
    c_sz = max([64] + [int((dc or {}).get("chunk", 128)) for dc in dyn_cfgs])
    T_chk = min(int(seq_len), max(c_sz * 4 + 73, 640))
    if T_chk < 32:
        return 0.0
    members = [
        M._M(models[m], ctok, device, seq_len, dyn_cfg=dyn_cfgs[m], head_fisher=head_fishers[m])
        for m in range(len(models))
    ]
    bonus_mod = None
    if bonus_sd is not None:
        bonus_mod = R.Bonus().to(device)
        bonus_mod.load_state_dict({k: torch.tensor(v, device=device) for k, v in bonus_sd.items()})
        bonus_mod.eval()
    ens_wrap = M._EnsembleM.from_members(
        members, ctok, device, seq_len, weights, member_temps, pointer=pointer, bonus=bonus_mod
    )
    g = torch.Generator().manual_seed(4242)
    V = int(models[0].c["vocab"])
    x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    st = getattr(ctok, "special_tokens", {})
    tr_s = st.get("<tool_response>", -1)
    tr_e = st.get("</tool_response>", -1)
    tc_s = st.get("<tool_call>", -1)
    tc_e = st.get("</tool_call>", -1)
    cut = T_chk // 2 + 17
    injected = False
    if T_chk >= 220 and tr_s >= 0 and tr_e >= 0 and tc_s >= 0 and tc_e >= 0:
        syn_txt = (
            "<tool_response>\n   149\tdef foo(x):\n   150\t    return x + 1\n  1024\t    pass\n</tool_response>"
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            "<tool_call>{\"name\": \"str_replace\", \"arguments\": {\"old_str\": \"def foo(x):\\n    return"
        )
        syn_ids = ctok.encode(syn_txt)
        if 16 <= len(syn_ids) <= cut - 24:
            p0 = cut - len(syn_ids) - 4
            x[0, max(4, p0 - 6)] = int(models[0].c["eos_id"])
            x[0, p0 : p0 + len(syn_ids)] = torch.tensor(syn_ids, dtype=torch.long)
            injected = True
    if not injected:
        if T_chk >= 96 and tr_s >= 0 and tr_e >= 0 and tc_s >= 0 and tc_e >= 0:
            x[0, 6] = tr_s
            x[0, max(12, T_chk // 6)] = tr_e
            x[0, T_chk // 3] = int(models[0].c["eos_id"])
            p_tr2 = T_chk // 3 + 4
            p_te2 = min(cut - 8, T_chk // 3 + 14)
            if p_te2 > p_tr2 + 2:
                x[0, p_tr2] = tr_s
                x[0, p_te2] = tr_e
                x[0, p_te2 + 2] = tc_s
        elif T_chk > 96:
            x[0, T_chk // 3] = int(models[0].c["eos_id"])
    y = x.clone()
    y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)
    if tc_e >= 0 and cut + 4 < T_chk:
        y[0, cut + 2] = tc_e
    lx = ens_wrap.logits(x)[:, :cut]
    ly = ens_wrap.logits(y)[:, :cut]
    lx2 = ens_wrap.logits(x)[:, :cut]
    diff_cau = float((lx - ly).abs().max().item())
    diff_state = float((lx - lx2).abs().max().item())
    return max(diff_cau, diff_state)


def calibrate_ensemble_mixer(
    models: list,
    dyn_cfgs: list,
    head_fishers: list,
    ctok: M.CopyTikTok,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Strictly IN-CLOCK 8-GPU calibration of convex log-prob mixture weights & per-member temperatures on unseen repos.
    Uses exact normalized density identity `sum_v (w0 * p0_v + w1 * p1_v) == 1` so all grid points evaluate on `[N_sel]`
    target log-probs in <5ms with zero `[N, V]` buffer storage.
    """
    t0 = time.perf_counter()
    K_ens = len(models)
    if K_ens <= 1:
        return [1.0], [1.0], {"status": "single_member", "cal_s": 0.0}
    w_def = [0.47, 0.53] if K_ens == 2 else [1.0 / float(K_ens)] * K_ens
    t_def = [1.0] * K_ens
    n_docs = len(holdout_texts)
    if n_docs < 2:
        return w_def, t_def, {"status": "too_few_docs", "cal_s": 0.0}

    members = [
        M._M(models[m], ctok, device, seq_len, dyn_cfg=dyn_cfgs[m], head_fisher=head_fishers[m])
        for m in range(K_ens)
    ]
    temps_grid = (1.00,) if smoke_mode else (0.97, 1.00, 1.03)
    t_base_i = 0 if smoke_mode else 1

    grid = [("default", list(w_def), [t_base_i] * K_ens)]
    if K_ens == 2:
        w0_list = (0.42, 0.47, 0.50, 0.54) if smoke_mode else (0.35, 0.40, 0.44, 0.47, 0.50, 0.54, 0.58, 0.63)
        for w0 in w0_list:
            for ti0 in range(len(temps_grid)):
                for ti1 in range(len(temps_grid)):
                    if abs(w0 - w_def[0]) < 1e-9 and ti0 == t_base_i and ti1 == t_base_i:
                        continue
                    grid.append((f"w{w0:.2f}_t{temps_grid[ti0]:.2f}_{temps_grid[ti1]:.2f}", [w0, round(1.0 - w0, 6)], [ti0, ti1]))
    else:
        for ti in range(len(temps_grid)):
            if ti != t_base_i:
                grid.append((f"uniform_t{temps_grid[ti]:.2f}", list(w_def), [ti] * K_ens))

    n_cand = len(grid)
    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    single_bits = torch.zeros((K_ens, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)
    ln2 = math.log(2.0)

    doc_order = sorted(range(n_docs), key=lambda i: -len(holdout_texts[i] or ""))
    my_docs = doc_order[rank::world]

    with torch.no_grad():
        for d_idx in my_docs:
            text = holdout_texts[d_idx]
            if not text:
                continue
            if smoke_mode and len(text) > max(seq_len * 24, 32768):
                text = text[: max(seq_len * 24, 32768)]
            ids_list = members[0].tokenize(text)
            if len(ids_list) < 16:
                continue
            offs_list = members[0].token_offsets(text)
            if not offs_list:
                continue
            if len(ids_list) > seq_len * 3:
                ids_list = ids_list[: seq_len * 3]
                offs_list = offs_list[: seq_len * 3]
                text = text[: int(offs_list[-1][1])]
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
                T_w = len(win_ids_list)
                if T_w > sf:
                    sel_rel = np.flatnonzero(win_mask_np[sf:T_w])
                    if len(sel_rel) > 0:
                        ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
                        q_rows = torch.as_tensor(sf - 1 + sel_rel, dtype=torch.long, device=device)
                        tgt_sel = torch.as_tensor(
                            np.asarray(win_ids_list, dtype=np.int64)[sf + sel_rel],
                            dtype=torch.long,
                            device=device,
                        )
                        lp_members = []
                        for m in range(K_ens):
                            out_m, _, _ = members[m]._row_logits_and_states(ids_2d, win_ids_list, False)
                            z_m = out_m.index_select(0, q_rows).float()
                            lp_t_list = []
                            for tau in temps_grid:
                                z_sc = z_m if abs(tau - 1.0) < 1e-6 else (z_m * (1.0 / tau))
                                lp_y = F.log_softmax(z_sc, dim=-1).gather(1, tgt_sel[:, None]).squeeze(1)
                                lp_t_list.append(lp_y)
                            single_bits[m, d_idx] += float((-lp_t_list[t_base_i]).double().sum().item() / ln2)
                            lp_members.append(lp_t_list)
                            del out_m, z_m

                        for c_idx, (_, w_vec, ti_vec) in enumerate(grid):
                            acc_lp = lp_members[0][ti_vec[0]] + math.log(max(w_vec[0], 1e-12))
                            for m in range(1, K_ens):
                                acc_lp = torch.logaddexp(
                                    acc_lp,
                                    lp_members[m][ti_vec[m]] + math.log(max(w_vec[m], 1e-12)),
                                )
                            doc_bits[c_idx, d_idx] += float((-acc_lp).double().sum().item() / ln2)
                if hi == n_tok:
                    break
                prev = hi
                lo += S

    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(single_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)

    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid == 0 or total_bytes <= 0:
        return w_def, t_def, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    single_bpb = (single_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    cand_bpb = (doc_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    per_doc_bpb = (doc_bits[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    valid_w = (doc_bytes[valid_d] / total_bytes).cpu().numpy()
    base_bpb = cand_bpb[0]

    best_idx = 0
    best_gain = 0.0
    best_wins = 0.0
    for c_idx in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_idx]
        won_vec = (per_doc_bpb[c_idx] < per_doc_bpb[0] - 1e-6).astype(np.float64)
        wins_byte = float(np.sum(won_vec * valid_w))
        wins_unw = float(np.mean(won_vec))
        wins = max(wins_byte, wins_unw) if n_valid < 8 else wins_byte
        if gain > best_gain and gain >= 0.00004 and wins >= 0.55:
            best_gain = gain
            best_wins = wins
            best_idx = c_idx

    chosen_name, chosen_w, chosen_ti = grid[best_idx]
    chosen_t = [float(temps_grid[ti]) for ti in chosen_ti]
    best_bpb = cand_bpb[best_idx]
    best_single = min(single_bpb)
    mix_info = {
        "status": f"calibrated:{chosen_name}" if best_idx > 0 else "kept_default",
        "n_valid_docs": n_valid,
        "total_arg_bytes": int(round(total_bytes)),
        "member_bpb": [round(x, 6) for x in single_bpb],
        "default_bpb": round(base_bpb, 6),
        "best_bpb": round(best_bpb, 6),
        "ens_gain_vs_best_single": round(best_single - best_bpb, 6),
        "weights": [round(x, 4) for x in chosen_w],
        "member_temps": [round(x, 4) for x in chosen_t],
        "win_rate": round(best_wins, 3),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[ensemble_mix] {mix_info}", flush=True)
    return chosen_w, chosen_t, mix_info


def calibrate_rendercopy_ensemble(
    models: list,
    weights: list,
    member_temps: list,
    dyn_cfgs: list,
    head_fishers: list,
    ctok: M.CopyTikTok,
    ptr_mod,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    n_steps: int = 300,
    seed: int = 0,
    smoke_mode: bool = False,
):
    """Strictly IN-CLOCK 8-GPU calibration of `<eos>`-isolated `RenderCopyV3` (`R.Bonus`, K=12, NF=17)
    directly on top of out-of-sample ensemble `(weights + member_temps + dyn_cfgs + ptr_mod)` logits,
    gated on disjoint unseen-repo `rc_val` trajectories and `verify_ensemble_causality <= 1e-4`.
    """
    t0 = time.perf_counter()
    n_docs = len(holdout_texts)
    if n_docs < 2:
        return None, {"status": "too_few_docs", "cal_s": 0.0}

    members = [
        M._M(models[m], ctok, device, seq_len, dyn_cfg=dyn_cfgs[m], head_fisher=head_fishers[m])
        for m in range(len(models))
    ]
    w_eval = M._EnsembleM.from_members(
        members, ctok, device, seq_len, weights, member_temps, pointer=ptr_mod, bonus=None
    )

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
            if smoke_mode and len(text) > max(seq_len * 24, 32768):
                text = text[: max(seq_len * 24, 32768)]
            ids_list = w_eval.tokenize(text)
            if len(ids_list) < 16:
                continue
            offs_list = w_eval.token_offsets(text)
            if not offs_list:
                continue
            if len(ids_list) > seq_len * 3:
                ids_list = ids_list[: seq_len * 3]
                offs_list = offs_list[: seq_len * 3]
                text = text[: int(offs_list[-1][1])]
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

            eff_steps = min(int(n_steps), 40) if smoke_mode else int(n_steps)
            lr_hi, lr_lo = 4.0e-3, 4.0e-4
            opt_rc = torch.optim.AdamW(net.parameters(), lr=lr_hi, weight_decay=1.0e-2)
            rng_rc = np.random.default_rng((int(seed), 6061))
            bsz = min(4096, n_fit_q)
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

            with torch.no_grad():
                net.eval()
                fit_dnll = _rc_delta_nll(net, F_val_t, LP_val_t, H_val_t)
                fit_gain_bpb = -float(fit_dnll.double().sum().item() / ln2) / tot_val_b
                if init_gain_bpb > fit_gain_bpb:
                    net.load_state_dict(init_sd_rc)
                    best_rc_gain = init_gain_bpb
                    rc_mode = "init"
                else:
                    best_rc_gain = fit_gain_bpb
                    rc_mode = "trained"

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
    cau_loc = verify_ensemble_causality(
        models, weights, member_temps, dyn_cfgs, head_fishers, ctok, device, seq_len,
        pointer=ptr_mod, bonus_sd=bonus_json,
    )
    if use_ddp:
        c_t = torch.tensor([cau_loc], dtype=torch.float64, device=device)
        dist.all_reduce(c_t, op=dist.ReduceOp.MAX)
        cau_diff = float(c_t.item())
    else:
        cau_diff = float(cau_loc)

    if bonus_json is not None and accepted and math.isfinite(cau_diff) and cau_diff <= 1e-4:
        out_bonus = bonus_json
        status = f"enabled:{rc_mode}"
    elif bonus_json is not None and accepted:
        out_bonus = None
        status = f"rejected_causality:{cau_diff:.3e}"
    else:
        out_bonus = None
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
        print(f"[rendercopy_ensemble] {rc_info}", flush=True)
    return out_bonus, rc_info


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

        # 1. Launch `/usr/bin/gzip -dc` streaming metadata scanner IMMEDIATELY in background
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)

        # 2. Fit IsoHomoCopyTikTok BPE across all 96 CPU cores
        t_tok0 = time.perf_counter()
        pre_hold_src = set()
        if (args.dyn_eval or args.ptr_enable or args.ema_enable or args.rc_enable) and len(src_offs) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(len(src_offs), size=min(128, len(src_offs) // 8), replace=False)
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
        )
        ctok.save(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 9-cat pretag + hashes`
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
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
        ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        t_tok_fit = float(retok_stats["tok_fit_s"])
        pretag_s = 0.0

        # Initialize CUDA + NCCL AFTER forked CPU workers have cleanly exited
        if use_ddp:
            _pg_timeout = datetime.timedelta(seconds=900)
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
        smoke_small = (0 < args.max_steps <= 16) or (len(offs) < 1024)
        if smoke_small:
            k_ptr_fit = min(8, max(2, len(offs) // 16)) if args.ptr_enable else 0
            k_val_eval = min(6, max(2, len(offs) // 24)) if (args.ptr_enable or args.ema_enable or args.dyn_eval or args.rc_enable) else 0
        else:
            k_ptr_fit = int(args.ptr_fit_docs) if args.ptr_enable else 0
            k_val_eval = max(
                int(args.ptr_val_docs) if (args.ptr_enable or args.ema_enable or args.rc_enable) else 0,
                int(args.dyn_holdout_docs) if (args.dyn_eval or args.rc_enable) else 0,
            )

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        if rank == 0:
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
                tier_a_frac=args.tier_a_frac,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
            )
            sel_stats["meta_pending_s1"] = bool(meta_pending)
            sel_stats["n_ptr_fit"] = len(ptr_fit_docs)
            sel_stats["n_val_eval"] = len(val_eval_docs)
            plan_pkg = (
                shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, sorted(train_excl_set),
                p_inc, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending),
            )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            shard_of, n_prompts, eff_shards, ptr_fit_docs, val_eval_docs, train_excl_list,
            p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)
        src_toks = src_offs = src_dec = None

        ens_k = max(1, int(args.ensemble_k))
        if smoke_small and k_val_eval == 0 and ens_k > 1:
            k_val_eval = min(6, max(2, len(offs) // 24))
        elif (not smoke_small) and k_val_eval == 0 and ens_k > 1:
            k_val_eval = int(args.dyn_holdout_docs)

        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)]
        holdout_texts = (
            _decode_docs_from_toks(ctok, toks, offs, val_eval_docs)
            if (args.dyn_eval or args.rc_enable or ens_k > 1)
            else []
        )

        # 5. Build Zero-Pad Heterogeneous Member Specs (`K=1` or `K=2`: `Wide-16L 402.7M` + `Deep-24L 495.1M`)
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)

        if ens_k == 1:
            member_specs = [{
                "name": "single",
                "layers": int(args.layers),
                "hidden": int(args.hidden),
                "mlp_dim": int(args.mlp_dim),
                "heads": int(args.heads),
                "kv_heads": int(args.kv_heads),
                "rope_theta": float(args.rope_theta),
                "window_schedule": str(args.window_schedule),
                "lr_mult": float(args.lr_mult),
                "time_share": 1.0,
                "seed_off": 0,
                "rot_off": 0,
            }]
        else:
            m0_L = (
                int(args.m0_layers)
                if int(args.m0_layers) > 0
                else (16 if int(args.layers) == 24 else max(2, ((int(args.layers) * 2 + 2) // 6) * 2))
            )
            m0_D = int(args.m0_hidden) if int(args.m0_hidden) > 0 else int(args.hidden)
            m0_mlp = (
                int(args.m0_mlp_dim)
                if int(args.m0_mlp_dim) > 0
                else (
                    4096
                    if (int(args.layers) == 24 and int(args.mlp_dim) == 3072)
                    else max(64, ((int(args.mlp_dim) * 4 // 3) // 64) * 64)
                )
            )
            m0_H = int(args.m0_heads) if int(args.m0_heads) > 0 else int(args.heads)
            m0_KV = int(args.m0_kv_heads) if int(args.m0_kv_heads) > 0 else int(args.kv_heads)
            m0_theta = (
                float(args.m0_rope_theta)
                if float(args.m0_rope_theta) > 0.0
                else (500000.0 if abs(float(args.rope_theta) - 1000000.0) < 1.0 else max(10000.0, 0.5 * float(args.rope_theta)))
            )
            m0_win_str = (
                args.m0_window_schedule.strip()
                if args.m0_window_schedule.strip()
                else ("1024,2048,4096,-1" if args.window_schedule.strip() == "1024,2048,8192,-1" else str(args.window_schedule))
            )
            m0_lr_mult = float(args.m0_lr_mult) if float(args.m0_lr_mult) > 0.0 else float(args.lr_mult)
            m0_share = min(0.85, max(0.15, float(args.m0_time_share)))
            rem_share = (1.0 - m0_share) / float(max(1, ens_k - 1))
            member_specs = [{
                "name": "m0_wide",
                "layers": m0_L,
                "hidden": m0_D,
                "mlp_dim": m0_mlp,
                "heads": m0_H,
                "kv_heads": m0_KV,
                "rope_theta": m0_theta,
                "window_schedule": m0_win_str,
                "lr_mult": m0_lr_mult,
                "time_share": m0_share,
                "seed_off": int(args.m0_seed_off),
                "rot_off": int(args.m0_rot_off),
            }]
            for extra_i in range(1, ens_k):
                member_specs.append({
                    "name": f"m{extra_i}_deep",
                    "layers": int(args.layers),
                    "hidden": int(args.hidden),
                    "mlp_dim": int(args.mlp_dim),
                    "heads": int(args.heads),
                    "kv_heads": int(args.kv_heads),
                    "rope_theta": float(args.rope_theta),
                    "window_schedule": str(args.window_schedule),
                    "lr_mult": float(args.lr_mult),
                    "time_share": rem_share,
                    "seed_off": int(args.m1_seed_off) * extra_i,
                    "rot_off": int(args.m1_rot_off) + (extra_i - 1),
                })

        # Shared surface vocabulary maps, SMEM CE kernel check, optimizer helper compile & 10-Category LUTs
        surf_maps = None
        surf_stats = {"enabled": False}
        if args.surf_emb:
            c_map, p_map, s_map, n_canon_surf = M.build_surface_vocab_maps(ctok, ctok.vocab_size)
            surf_maps = (c_map, p_map, s_map, int(n_canon_surf))
            surf_stats = {"enabled": True, "n_canon": int(n_canon_surf)}

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, int(args.hidden), device) if args.smem_ce else False

        if args.compile and device.type == "cuda":
            try:
                torch._dynamo.config.recompile_limit = max(64, int(torch._dynamo.config.recompile_limit))
            except Exception:
                pass
            OZ.compile_optim_helpers()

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
        if bool(args.synth_prior):
            _can_cpu, _em_cpu = PT.tables(ctok, tagger.canon_lut)
            can_gpu = _can_cpu.to(device=device, dtype=torch.long)
            em_gpu = _em_cpu.to(device=device, dtype=torch.long)
            del _can_cpu, _em_cpu
        else:
            can_gpu = em_gpu = None

        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

        import gc

        saved_cpu_models = []
        saved_cpu_fishers = []
        member_cfgs = []
        member_dyn_cfgs = []
        member_dyn_infos = []
        member_ema_infos = []
        member_summaries = []
        total_steps_all = 0
        total_tokens_all = 0
        raw_budget_s = float("inf")
        total_clock_budget_s = float("inf")
        clock_expired = False

        ens_weights = [1.0]
        ens_temps = [1.0]
        mix_info = {"status": "single_member"}
        ptr_info = {"enabled": bool(args.ptr_enable), "saved": False}
        rc_info = {"status": "disabled" if not args.rc_enable else "pending"}
        ens_bonus_json = None
        last_ce_chunk_eff = int(args.ce_chunk)

        for m_idx, m_spec in enumerate(member_specs):
            if clock_expired:
                break
            is_last_member = (m_idx == ens_k - 1)
            m_layers = int(m_spec["layers"])
            m_hidden = int(m_spec["hidden"])
            m_mlp_dim = int(m_spec["mlp_dim"])
            m_heads = int(m_spec["heads"])
            m_kv_heads = int(m_spec["kv_heads"])
            m_theta = float(m_spec["rope_theta"])
            m_win_str = str(m_spec["window_schedule"])
            m_lr_mult = float(m_spec["lr_mult"])
            m_seed_off = int(m_spec["seed_off"])
            m_rot_off = int(m_spec["rot_off"])
            m_seed = int(args.seed) + m_seed_off

            if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
                if T_final <= 32768:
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
                        B3 = (B_final * 2) if (m_layers <= 12 and m_hidden <= 1024 and m_mlp_dim <= 2048) else B_final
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
                bl_tot = max(1, B_s // world)
                mm_toks = int(args.max_micro_toks)
                if mm_toks > 0 and bl_tot * T_s > mm_toks and bl_tot >= 2:
                    bl_m = max(1, mm_toks // max(1, T_s))
                    while bl_tot % bl_m != 0 and bl_m > 1:
                        bl_m -= 1
                    ga = max(1, bl_tot // bl_m)
                    return bl_m * world, ga
                return B_s, 1

            max_local_toks = max((_stage_micro(T_s, B_s)[0] // world) * T_s for (T_s, B_s, _) in stages)

            win_sched = [int(x.strip()) for x in m_win_str.split(",") if x.strip()] if m_win_str else None
            layer_windows = []
            for l_i in range(m_layers):
                if win_sched:
                    w_raw = int(win_sched[l_i % len(win_sched)])
                    layer_windows.append(-1 if (w_raw < 0 or l_i == m_layers - 1) else w_raw)
                else:
                    pat = args.window_pattern.upper()
                    is_long = (pat[l_i % len(pat)] == "L") or (l_i == m_layers - 1)
                    layer_windows.append(-1 if is_long else int(args.short_window))

            resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777 + m_seed_off)
            doc_visits_by_T = {}

            def pack_fn(T_stage: int, ep: int, _rot=m_rot_off, _lw=layer_windows):
                cw = min(int(args.ctx_warmup), T_stage // 4)
                v_arr = doc_visits_by_T.get(int(T_stage))
                if v_arr is None:
                    v_arr = np.full(len(offs), _rot, dtype=np.int32)
                    doc_visits_by_T[int(T_stage)] = v_arr
                return pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=_lw,
                    visit_counts=v_arr,
                )

            epoch_cache = {}
            for (T_s, _, _) in stages:
                if (T_s, 0) not in epoch_cache:
                    epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

            # 6. Build Member Gen-10 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + IsoCTW U-GAU
            mcfg = dict(
                M.CONFIG,
                vocab=ctok.vocab_size,
                bos_id=ctok.bos_id,
                eos_id=ctok.eos_id,
                eot_id=eot_id,
                layers=m_layers,
                hidden=m_hidden,
                mlp_dim=m_mlp_dim,
                heads=m_heads,
                kv_heads=m_kv_heads,
                gate_groups=args.gate_groups,
                head_dim=args.head_dim,
                rope_dim=args.rope_dim,
                seq_len=T_final,
                short_window=args.short_window,
                window_pattern=args.window_pattern,
                window_schedule=win_sched,
                rope_theta=m_theta,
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
            torch.manual_seed(m_seed)
            model = M.MHGAU(mcfg).to(device)
            model.reset_parameters(m_seed)
            if surf_maps is not None:
                model.init_surface_embeddings(
                    surf_maps[0], surf_maps[1], surf_maps[2], surf_maps[3], seed=m_seed + 2027
                )
            _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

            opt = OZ.ShardedSplitMuonH(
                model, rank=rank, world=world,
                horizon_b2=bool(args.horizon_b2),
                mom_warm_steps=200,
                emb_wd=float(args.emb_wd),
            )
            if args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()
            rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, m_theta, device)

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

                def _make_mtp_opt(_params=mtp_params):
                    return torch.optim.AdamW(
                        _params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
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
            last_ce_chunk_eff = ce_chunk_eff
            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=world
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

            def compute_aux_schedules(t_frac: float, af_cur: float, _use_mtp=use_mtp):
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
                lam2_cur = (args.mtp2_weight * stg12_scale) if _use_mtp else 0.0
                lam3_cur = (args.mtp3_weight * stg12_scale) if _use_mtp else 0.0
                return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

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

                af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur, af_cur)
                w_lut_cur = (
                    af_dead * w_dead_lut
                    + af_cur * w_ctx_lut
                    + af_src * w_src_lut
                    + w6_cur * w_synth_lut
                    + w7_cur * w_copy_lut
                )
                mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)

                sp_scale = 0.0
                if bool(args.synth_prior) and can_gpu is not None and t_frac_cur > float(args.stage1_end):
                    sa_lo = float(args.synth_anneal_start)
                    sa_hi = float(args.synth_anneal_end)
                    if t_frac_cur < sa_hi:
                        if t_frac_cur <= sa_lo:
                            sp_scale = 1.0
                        else:
                            sp_prog = (t_frac_cur - sa_lo) / max(1e-6, sa_hi - sa_lo)
                            sp_scale = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, sp_prog))))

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
                    ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
                    vf = valid.to(torch.float32)
                    cat_idx = cat_tgt.long()
                    w_tot = w_lut_cur.index_select(0, cat_idx) * vf
                    a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf

                    odds = None
                    if sp_scale > 0.0:
                        odds = SP.target_odds(ids, tgt, pos_ids, can_gpu, em_gpu)
                        a_mask = a_mask * (1.0 + sp_scale * odds)

                    if beta_conj_cur > 0.0:
                        raw_phi = phi_lut_gpu.index_select(0, tgt)
                        use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                        if odds is not None:
                            use_conj = use_conj & (a_mask <= 1.0)
                        conj_tgt = torch.where(use_conj, raw_phi, -1)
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
                        if (use_ddp and world > 1)
                        else None
                    )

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
                    if do_prof and is_last_mb:
                        ev1.record()

                    loss_main = CK.FusedDenseBF16CE.apply(
                        h, opt.head_act, tgt, w_tot, a_mask,
                        w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                        conj_tgt, beta_conj_cur, True,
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
                )
                if args.ema_enable and lr_cur > 0.0 and t_frac_cur >= float(args.ema_start):
                    opt.update_ema(float(args.ema_decay))
                if args.swa_enable and lr_cur > 0.0:
                    if t_frac_cur >= float(args.swa_wide_start) and (step % max(1, int(args.swa_every))) == 0:
                        opt.update_swa_wide()
                    if t_frac_cur >= float(args.swa_start) and (step % max(1, int(args.swa_every))) == 0:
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
                        f"[prof_cuda_events m{m_idx} {prof_tag}] ga={ga} fwd_last={ev0.elapsed_time(ev1):.2f}ms "
                        f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd_last={ev2.elapsed_time(ev3):.2f}ms "
                        f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                        flush=True,
                    )
                if not use_direct_leaf:
                    opt.sync_fp32_to_model()
                return loss_accum, st

            # 7. Fast unclocked kernel/allocator warmup (strictly resets weights to `init_sd` before clock.start()!)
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
                n_warm = 2 if (m_idx == 0 and w_rank == 0 and args.compile and device.type == "cuda") else 1
                warm_tf = 0.05 if s_i < 2 else 0.80
                warm_loader = StageLoader(
                    toks, cats_mmap, T_s, B_w_micro, rank, world, m_seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                )
                for _ in range(n_warm):
                    mbs_warm = [warm_loader.next(device) for _ in range(ga_w)]
                    run_step(mbs_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                warm_loader.stop()
            model.set_dropout(0.0)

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
                toks, cats_mmap, cur_T, cur_B_micro, rank, world, m_seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=0, start_frac=0.0,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            )
            first_batch = [loader.next(device) for _ in range(cur_grad_accum)]

            if rank == 0:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                if m_idx == 0:
                    print(
                        f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                        f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                        f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                        f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={conj_stats} surf={surf_stats} "
                        f"ens_k={ens_k} m0={m_spec['name']}(L={m_layers},D={m_hidden},mlp={m_mlp_dim},params={n_params/1e6:.2f}M+mtp={n_mtp_p/1e6:.2f}M) "
                        f"FA3=(glob={fa3_glob},win={fa3_win}) triton_trunk={M.TK._HAS_TRITON} "
                        f"smem_ce={smem_ok}(chunk={ce_chunk_eff},fp32_mm={ce_ws.use_mm_fp32_out},addmm={ce_ws.use_addmm_fp32_out}) "
                        f"probe9={[int(x) for x in probe_counts.tolist()]} "
                        f"stages={[(t, b, _stage_micro(t, b), e) for (t, b, e) in stages]} sel={sel_stats}",
                        flush=True,
                    )
                else:
                    print(
                        f"[member_init m{m_idx}={m_spec['name']}] wall={time.perf_counter()-t_wall0:.1f}s "
                        f"L={m_layers} D={m_hidden} mlp={m_mlp_dim} theta={m_theta:.0f} win={m_win_str} "
                        f"seed={m_seed} rot_off={m_rot_off} params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                        f"stages={[(t, b, _stage_micro(t, b), e) for (t, b, e) in stages]}",
                        flush=True,
                    )

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            if m_idx == 0:
                clock.init(args.out)
                raw_budget_s = float(clock.budget_seconds())
                clock_cap_s = max(10.0, raw_budget_s - 4.0) if math.isfinite(raw_budget_s) else raw_budget_s
                eff_target_wall = float(args.target_train_wall)
                if "NANOTB_BUDGET_SECONDS" in os.environ:
                    try:
                        sr_bud = float(os.environ["NANOTB_BUDGET_SECONDS"])
                        if math.isfinite(sr_bud) and sr_bud > 0.0:
                            sr_wall_cap = max(45.0, sr_bud - (350.0 if ens_k > 1 else 200.0))
                            eff_target_wall = sr_wall_cap if eff_target_wall <= 0.0 else min(eff_target_wall, sr_wall_cap)
                    except ValueError:
                        pass
                if eff_target_wall > 0.0:
                    wall_so_far = time.perf_counter() - t_wall0
                    tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
                    if use_ddp:
                        dist.broadcast(tw_t, src=0)
                    wall_so_far = float(tw_t.item())
                    extra_warm_s = (16.0 * (ens_k - 1)) if (ens_k > 1 and device.type == "cuda") else (2.0 * (ens_k - 1))
                    save_reserve_s = 14.0 if ens_k == 1 else 18.0
                    total_clock_budget_s = min(
                        clock_cap_s,
                        max(30.0, eff_target_wall - wall_so_far - extra_warm_s - save_reserve_s),
                    )
                else:
                    total_clock_budget_s = clock_cap_s

                if ens_k == 1:
                    post_cal_reserve_s = (
                        (11.0 if (args.ptr_enable or args.ema_enable or args.swa_enable) else 0.0)
                        + (15.5 if args.dyn_eval else 0.0)
                        + (7.5 if args.rc_enable else 0.0)
                    )
                else:
                    per_m_cal_s = (4.5 if (args.ema_enable or args.swa_enable) else 0.0) + (15.5 if args.dyn_eval else 0.0)
                    joint_cal_s = 8.5 + (14.5 if args.ptr_enable else 0.0) + (11.0 if args.rc_enable else 0.0)
                    post_cal_reserve_s = ens_k * per_m_cal_s + joint_cal_s

                total_step_budget_s = (
                    max(12.0, total_clock_budget_s - post_cal_reserve_s)
                    if math.isfinite(total_clock_budget_s)
                    else total_clock_budget_s
                )
                m_start_clock = 0.0
                m_step_budget_s = (
                    max(6.0, total_step_budget_s * float(m_spec["time_share"]))
                    if math.isfinite(total_step_budget_s)
                    else total_step_budget_s
                )
                m_hard_clock_cap = (
                    total_clock_budget_s
                    if ens_k == 1
                    else (m_start_clock + m_step_budget_s + 24.0)
                )
                if rank == 0:
                    print(
                        f"[clock m0] raw_budget={raw_budget_s:.1f}s target_wall={eff_target_wall:.1f}s "
                        f"total_clock_budget={total_clock_budget_s:.1f}s total_step_budget={total_step_budget_s:.1f}s "
                        f"m0_step_budget={m_step_budget_s:.1f}s",
                        flush=True,
                    )
            else:
                sync_v = torch.zeros(2, dtype=torch.float64, device=device)
                if rank == 0:
                    sync_v[0] = float(clock.total())
                    sync_v[1] = float(time.perf_counter() - t_wall0)
                if use_ddp:
                    dist.broadcast(sync_v, src=0)
                m_start_clock = float(sync_v[0].item())
                wall_now = float(sync_v[1].item())
                rem_clock_s = total_clock_budget_s - m_start_clock
                if eff_target_wall > 0.0 and math.isfinite(rem_clock_s):
                    rem_wall_s = eff_target_wall - wall_now - 18.0
                    rem_avail_s = min(rem_clock_s, rem_wall_s)
                else:
                    rem_avail_s = rem_clock_s
                per_m_cal_s = (4.5 if (args.ema_enable or args.swa_enable) else 0.0) + (15.5 if args.dyn_eval else 0.0)
                joint_cal_s = (8.5 + (14.5 if args.ptr_enable else 0.0) + (11.0 if args.rc_enable else 0.0)) if is_last_member else 0.0
                rem_cal_s = (ens_k - m_idx) * per_m_cal_s + joint_cal_s
                if math.isfinite(rem_avail_s):
                    rem_steps_pool = max(6.0, rem_avail_s - rem_cal_s)
                    share_sum = sum(float(member_specs[j]["time_share"]) for j in range(m_idx, ens_k))
                    rel_share = float(m_spec["time_share"]) / max(1e-6, share_sum)
                    m_step_budget_s = max(6.0, rem_steps_pool * rel_share)
                    m_hard_clock_cap = (
                        (m_start_clock + rem_avail_s)
                        if is_last_member
                        else (m_start_clock + m_step_budget_s + per_m_cal_s + 4.0)
                    )
                else:
                    m_step_budget_s = rem_avail_s
                    m_hard_clock_cap = rem_avail_s
                if rank == 0:
                    print(
                        f"[clock m{m_idx}] start_clock={m_start_clock:.1f}s wall={wall_now:.1f}s "
                        f"rem_avail={rem_avail_s:.1f}s m{m_idx}_step_budget={m_step_budget_s:.1f}s",
                        flush=True,
                    )

            # 8. Clocked Speedrun Member Loop + Strictly In-Clock Dual-Window SWA/EMA, Surface Fold, 2TS+MLP DynEval,
            #    Calibrated Log-Linear Ensemble Mixer, Split-Gutter 4096D Pointer & <eos>-Isolated RenderCopyV3
            step = 0
            stage_steps = 0
            stage_start_s = m_start_clock
            total_tokens = 0
            stage_log = []
            ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
            elapsed_s = m_start_clock
            avg_dt = 0.08
            last_sync_step = 0
            last_sync_tot = m_start_clock
            finalized_in_clock = False
            dyn_cfg = {"enabled": False, "lr_head": 0.0}
            dyn_info = {"status": "disabled" if not args.dyn_eval else "pending"}
            ema_info = {"enabled": bool(args.ema_enable or args.swa_enable), "mode": "raw"}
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
                    m_est_el = max(0.0, est_tot - m_start_clock)
                else:
                    est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                    m_est_el = max(0.0, est_tot - m_start_clock)
                    t_frac_sched = min(1.0, m_est_el / max(1.0, m_step_budget_s))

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
                    or (args.max_steps == 0 and (m_est_el + avg_dt) >= m_step_budget_s)
                )
                if should_finalize_now:
                    model.set_dropout(0.0)
                    model.eval()
                    row_nu_raw = opt.sync_fp32_to_model(avg_mode="raw")
                    has_ema_acc = bool(args.ema_enable and getattr(opt, "_ema_steps", 0) > 0)
                    has_swa_acc = bool(args.swa_enable and getattr(opt, "_swa_steps", 0) > 0)
                    has_swa_wide = bool(args.swa_enable and getattr(opt, "_swa_wide_steps", 0) > 0)
                    if (has_ema_acc or has_swa_acc or has_swa_wide) and len(val_eval_docs) > 0:
                        t_ema0 = time.perf_counter()
                        cand_modes = ["raw"]
                        if has_ema_acc:
                            cand_modes.append("ema")
                        if has_swa_acc:
                            cand_modes.append("swa")
                            cand_modes.append("swa_half")
                        if has_swa_wide:
                            cand_modes.append("swa_wide")
                            cand_modes.append("swa_wide_half")
                        if has_ema_acc and has_swa_acc:
                            cand_modes.append("blend")
                        mode_scores = {}
                        val_b = 0
                        for m_name in cand_modes:
                            if m_name != "raw":
                                opt.sync_fp32_to_model(avg_mode=m_name)
                            bpb_m, b_m = FP.eval_trunk_bpb(model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world)
                            mode_scores[m_name] = float(bpb_m)
                            if m_name == "raw":
                                val_b = int(b_m)
                        best_mode = "raw"
                        best_bpb = mode_scores["raw"]
                        if val_b > 0:
                            for m_name in cand_modes[1:]:
                                if mode_scores[m_name] < best_bpb - 1e-5:
                                    best_bpb = mode_scores[m_name]
                                    best_mode = m_name
                        row_nu_final = opt.sync_fp32_to_model(avg_mode=best_mode)
                        ema_info = {
                            "enabled": True,
                            "mode": best_mode,
                            "used_ema": (best_mode != "raw"),
                            "scores": {k: round(v, 6) for k, v in mode_scores.items()},
                            "delta_bpb": round(best_bpb - mode_scores["raw"], 6),
                            "ema_steps": int(getattr(opt, "_ema_steps", 0)),
                            "swa_steps": int(getattr(opt, "_swa_steps", 0)),
                            "swa_wide_steps": int(getattr(opt, "_swa_wide_steps", 0)),
                            "val_bytes": int(val_b),
                            "eval_s": round(time.perf_counter() - t_ema0, 2),
                        }
                        if rank == 0:
                            print(f"[avg_select m{m_idx}] {ema_info}", flush=True)
                    else:
                        row_nu_final = row_nu_raw

                    # Permanently fold factorized surface embeddings into `embed.weight` inside the clock (`0.0s` scoring overhead)
                    model.fold_surface_embeddings()
                    model.mark_weights_dirty()

                    head_fisher = build_head_fisher_precond(
                        row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
                    )
                    smoke_mode = 0 < args.max_steps <= 16
                    if args.dyn_eval:
                        dyn_cfg, dyn_info = calibrate_dynamic_eval(
                            model, ctok, head_fisher, holdout_texts,
                            seq_len=T_final, dyn_chunk=args.dyn_chunk,
                            device=device, rank=rank, world=world, use_ddp=use_ddp,
                            smoke_mode=smoke_mode,
                        )

                    if ens_k == 1:
                        ptr_mod_saved = None
                        stale_ptr = os.path.join(args.out, "pointer.pt")
                        if rank == 0 and os.path.exists(stale_ptr):
                            try:
                                os.unlink(stale_ptr)
                            except OSError:
                                pass
                        if args.ptr_enable:
                            eff_ptr_steps = min(int(args.ptr_steps), 20) if (smoke_mode and device.type != "cuda") else int(args.ptr_steps)
                            ptr_raw, ptr_info = FP.fit(
                                model, ctok, toks, cats_mmap, offs, tagger,
                                rank, world, args.seed, ptr_fit_docs, val_eval_docs,
                                args.out, n_steps=eff_ptr_steps, force_save=bool(args.ptr_force_save),
                                dyn_cfg=dyn_cfg, head_fisher=head_fisher, d_ptr=int(args.ptr_d),
                            )
                            if ptr_info.get("saved", False):
                                ptr_mod_saved = ptr_raw.eval()
                        if args.rc_enable:
                            dyn_cfg, rc_info = calibrate_rendercopy(
                                model, ctok, head_fisher, dyn_cfg, ptr_mod_saved, holdout_texts,
                                seq_len=T_final, device=device, rank=rank, world=world, use_ddp=use_ddp,
                                n_steps=int(args.rc_steps), seed=args.seed, smoke_mode=smoke_mode,
                            )
                    else:
                        # Free training-only optimizer / CE / MTP HBM BEFORE moving prior members back to GPU (`1.80 GB` total!)
                        opt = ce_ws = mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = None
                        mtp_flat_buf = mtp_flat_views = rope_cos = rope_sin = None
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

                        if not is_last_member:
                            saved_cpu_models.append(model.cpu())
                            saved_cpu_fishers.append(head_fisher.cpu())
                            model = None
                            head_fisher = None
                            gc.collect()
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
                        else:
                            ens_models = [cm.to(device).eval() for cm in saved_cpu_models] + [model.eval()]
                            ens_fishers = [cf.to(device) for cf in saved_cpu_fishers] + [head_fisher]
                            ens_dyn_cfgs = list(member_dyn_cfgs) + [dyn_cfg]
                            saved_cpu_models.clear()
                            saved_cpu_fishers.clear()
                            model = None
                            head_fisher = None

                            ens_weights, ens_temps, mix_info = calibrate_ensemble_mixer(
                                ens_models, ens_dyn_cfgs, ens_fishers, ctok, holdout_texts,
                                seq_len=T_final, device=device, rank=rank, world=world, use_ddp=use_ddp,
                                smoke_mode=smoke_mode,
                            )

                            stale_ptr = os.path.join(args.out, "pointer.pt")
                            if rank == 0 and os.path.exists(stale_ptr):
                                try:
                                    os.unlink(stale_ptr)
                                except OSError:
                                    pass
                            ptr_mod_saved = None
                            if args.ptr_enable:
                                eff_ptr_steps = min(int(args.ptr_steps), 20) if (smoke_mode and device.type != "cuda") else int(args.ptr_steps)
                                ptr_raw, ptr_info = FP.fit_ensemble(
                                    ens_models, ens_weights, ens_temps, ens_dyn_cfgs, ens_fishers,
                                    ctok, toks, cats_mmap, offs, tagger,
                                    rank, world, args.seed, ptr_fit_docs, val_eval_docs,
                                    args.out, n_steps=eff_ptr_steps, d_ptr=int(args.ptr_d),
                                    force_save=bool(args.ptr_force_save),
                                )
                                if ptr_info.get("saved", False):
                                    ptr_mod_saved = ptr_raw.eval()

                            if args.rc_enable:
                                ens_bonus_json, rc_info = calibrate_rendercopy_ensemble(
                                    ens_models, ens_weights, ens_temps, ens_dyn_cfgs, ens_fishers,
                                    ctok, ptr_mod_saved, holdout_texts,
                                    seq_len=T_final, device=device, rank=rank, world=world, use_ddp=use_ddp,
                                    n_steps=int(args.rc_steps), seed=args.seed, smoke_mode=smoke_mode,
                                )
                            else:
                                cau_loc = verify_ensemble_causality(
                                    ens_models, ens_weights, ens_temps, ens_dyn_cfgs, ens_fishers,
                                    ctok, device, T_final, pointer=ptr_mod_saved, bonus_sd=None,
                                )
                                if use_ddp:
                                    c_t = torch.tensor([cau_loc], dtype=torch.float64, device=device)
                                    dist.all_reduce(c_t, op=dist.ReduceOp.MAX)
                                    cau_diff = float(c_t.item())
                                else:
                                    cau_diff = float(cau_loc)
                                rc_info = {"status": "disabled", "causal_max_diff": cau_diff}

                            saved_cpu_models = [em.cpu() for em in ens_models]
                            saved_cpu_fishers = [ef.cpu() for ef in ens_fishers]
                            del ens_models, ens_fishers, ptr_mod_saved
                            gc.collect()
                            if device.type == "cuda":
                                torch.cuda.empty_cache()

                    finalized_in_clock = True

                go = clock.stop()
                if not go:
                    clock_expired = True

                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (not go)
                    or should_finalize_now
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (args.max_steps == 0 and m_est_el >= max(0.0, m_step_budget_s - 25.0))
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
                    m_tag = f"m{m_idx} " if ens_k > 1 else ""
                    print(
                        f"{m_tag}step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}/ga{cur_grad_accum}) "
                        f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                        f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                        flush=True,
                    )

                stop_wall = (args.max_steps == 0 and elapsed_s >= m_hard_clock_cap)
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

                m_el_cur = max(0.0, elapsed_s - m_start_clock)
                t_frac_next = (
                    (step / float(max(1, args.max_steps)))
                    if args.max_steps > 0
                    else (m_el_cur / max(1.0, m_step_budget_s))
                )
                if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                    if args.max_steps == 0 and not near_boundary:
                        if rank == 0:
                            ctrl_t[0] = float(clock.total())
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t.item())
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        m_el_cur = max(0.0, elapsed_s - m_start_clock)
                        t_frac_next = m_el_cur / max(1.0, m_step_budget_s)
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
                            if rank == 0:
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
                                    )
                                    sel_stats2["meta_hotswapped"] = True
                                    sel_stats2["n_ptr_fit"] = len(fit2)
                                    sel_stats2["n_val_eval"] = len(val2)
                                    hs_pkg = ("swapped", fit2, val2, sorted(excl2), p_inc2, repo_ids2, sel_stats2, round(meta_s2, 2), meta_err2)
                                elif still_running:
                                    hs_pkg = ("running", None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                                else:
                                    hs_pkg = ("failed", None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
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
                                resampler_box[0] = GoldenEpochResampler(
                                    p_inc, repo_ids, train_excl_set, seed=args.seed + 777 + m_seed_off
                                )
                                epoch_cache.clear()
                                if args.dyn_eval or args.rc_enable or ens_k > 1:
                                    holdout_texts = _decode_docs_from_toks(ctok, toks, offs, val_eval_docs)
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
                        cur_B_micro, cur_grad_accum = _stage_micro(cur_T, cur_B)
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_start_s = elapsed_s
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B_micro, rank, world, m_seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next,
                            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                        )
                        if rank == 0:
                            m_tag = f"m{m_idx} " if ens_k > 1 else ""
                            print(
                                f"[{m_tag}stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B}(bm={cur_B_micro}x{cur_grad_accum}) "
                                f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                                flush=True,
                            )

            loader.stop()
            loader = None
            if device.type == "cuda":
                torch.cuda.synchronize()

            if not finalized_in_clock and model is not None and opt is not None:
                model.set_dropout(0.0)
                model.eval()
                row_nu_final = opt.sync_fp32_to_model(avg_mode="raw")
                model.fold_surface_embeddings()
                model.mark_weights_dirty()
                head_fisher = build_head_fisher_precond(
                    row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
                )
                if ens_k > 1:
                    saved_cpu_models.append(model.cpu())
                    saved_cpu_fishers.append(head_fisher.cpu())
                    model = None
                    head_fisher = None

            if ens_k == 1 and model is not None:
                saved_cpu_models = [model.cpu()]
                saved_cpu_fishers = [head_fisher.cpu()]
                model = None
                head_fisher = None

            opt = ce_ws = mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = None
            mtp_flat_buf = mtp_flat_views = rope_cos = rope_sin = None
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            m_clock_dt = max(1e-6, elapsed_s - m_start_clock)
            member_cfgs.append(mcfg)
            member_dyn_cfgs.append(dyn_cfg)
            member_dyn_infos.append(dyn_info)
            member_ema_infos.append(ema_info)
            member_summaries.append({
                "member": int(m_idx),
                "name": m_spec["name"],
                "layers": m_layers,
                "hidden": m_hidden,
                "mlp_dim": m_mlp_dim,
                "steps": int(step),
                "total_tokens": int(total_tokens),
                "member_clock_s": round(m_clock_dt, 3),
                "end_clock_s": round(elapsed_s, 3),
                "stages": stage_log,
                "ema": ema_info,
                "dyn_calibration": dyn_info,
            })
            total_steps_all += int(step)
            total_tokens_all += int(total_tokens)

        t_train_done = float(clock.total()) if rank == 0 else elapsed_s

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
            mean_step_s = t_train_done / max(1, total_steps_all)
            overall_tok_s = total_tokens_all / max(1e-6, t_train_done)
            actual_k = len(saved_cpu_models)
            if actual_k <= 1:
                torch.save(saved_cpu_models[0].state_dict(), os.path.join(args.out, "model.pt"))
                torch.save(saved_cpu_fishers[0].cpu(), os.path.join(args.out, "head_fisher.pt"))
                cfg_out = {
                    "model": member_cfgs[0],
                    "tokenizer_path": tok_src_path,
                    "dyn_eval": member_dyn_cfgs[0],
                    "train_summary": {
                        "steps": int(total_steps_all),
                        "total_tokens": int(total_tokens_all),
                        "clock_s": round(t_train_done, 3),
                        "mean_step_s": round(mean_step_s, 5),
                        "tokens_per_s": int(round(overall_tok_s)),
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "stages": member_summaries[0]["stages"],
                        "smem_ce": bool(smem_ok),
                        "ce_chunk": int(last_ce_chunk_eff),
                        "triton_trunk": bool(M.TK._HAS_TRITON),
                        "conj_stats": conj_stats,
                        "surface_emb": surf_stats,
                        "selection": sel_stats,
                        "ema": member_ema_infos[0],
                        "pointer": ptr_info,
                        "rendercopy": rc_info,
                        "dyn_calibration": member_dyn_infos[0],
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                    },
                }
            else:
                if len(ens_weights) != actual_k:
                    ens_weights = [1.0 / float(actual_k)] * actual_k
                if len(ens_temps) != actual_k:
                    ens_temps = [1.0] * actual_k
                members_json = []
                for m_i in range(actual_k):
                    ck_name = f"member_{m_i}.pt"
                    fh_name = f"head_fisher_{m_i}.pt"
                    torch.save(saved_cpu_models[m_i].state_dict(), os.path.join(args.out, ck_name))
                    torch.save(saved_cpu_fishers[m_i].cpu(), os.path.join(args.out, fh_name))
                    members_json.append({
                        "model": member_cfgs[m_i],
                        "ckpt": ck_name,
                        "fisher": fh_name,
                        "dyn_eval": member_dyn_cfgs[m_i],
                    })
                cfg_out = {
                    "ensemble": True,
                    "eos_id": int(ctok.eos_id),
                    "seq_len": int(T_final),
                    "tokenizer_path": tok_src_path,
                    "weights": [float(w) for w in ens_weights],
                    "member_temps": [float(tm) for tm in ens_temps],
                    "pointer_ckpt": "pointer.pt",
                    "bonus": ens_bonus_json,
                    "members": members_json,
                    "model": member_cfgs[-1],
                    "train_summary": {
                        "ensemble_k": int(actual_k),
                        "steps": int(total_steps_all),
                        "total_tokens": int(total_tokens_all),
                        "clock_s": round(t_train_done, 3),
                        "mean_step_s": round(mean_step_s, 5),
                        "tokens_per_s": int(round(overall_tok_s)),
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "members": member_summaries,
                        "mixer": mix_info,
                        "smem_ce": bool(smem_ok),
                        "ce_chunk": int(last_ce_chunk_eff),
                        "triton_trunk": bool(M.TK._HAS_TRITON),
                        "conj_stats": conj_stats,
                        "surface_emb": surf_stats,
                        "selection": sel_stats,
                        "pointer": ptr_info,
                        "rendercopy": rc_info,
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                    },
                }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] ens_k={actual_k} steps={total_steps_all} toks={total_tokens_all/1e9:.3f}B clock={t_train_done:.2f}s "
                f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                f"mix={mix_info.get('status')} ptr={ptr_info} rc={rc_info}",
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
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()
