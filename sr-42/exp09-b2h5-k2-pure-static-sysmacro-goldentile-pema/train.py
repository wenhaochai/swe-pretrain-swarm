"""Gen-10 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Inter-Layer Fused IsoCTW U-GAU
+ `IsoHomoCopyTikTok` + `SystemBodyMacro` + 396-CTA Branchless BF16 SMEM `HomoConj-CE` + Sync-Free `TF-MTP-{2,3}`
+ Zero-Padding 2-Bucket ZeRO-1 `ShardedSplitMuonH` + Horizon-b2 SDE Critical-Batch
+ Dynamic 9-Subset Schema-Norm & Multilingual-Balanced `/data/train/extra/` Streamer + Partial-Alpha Sphere-BEMA + Folded `1/tau*`.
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
import gc
import glob
import hashlib
import heapq
import json
import math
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
import extra_stream_60m as ES
import group_b_utils as GB
import lexical as LEX
import model as M
import optim_zero1 as OZ
from source_bytes import PackedBytes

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
    ap.add_argument("--window_schedule", type=str, default="1024,2048,2048,4096,8192,-1")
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
    ap.add_argument("--mlp_x0_mode", type=int, default=1)
    ap.add_argument("--mlp_x0_init", type=float, default=0.1)
    # 2-Stage OOM-Proof Native-32K Curriculum + Multi-Epoch WSD + MomCooldown + Cooldown SWA + EDM2 Power-EMA
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.20)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.80)
    ap.add_argument("--swa_every", type=int, default=8)
    ap.add_argument("--pema_gamma", type=float, default=6.94)
    ap.add_argument("--pema_min_frac", type=float, default=0.15)
    # Within-Repo PPS + GoldenPartTile Zero-Overlap 32K Trajectory Tiling (pure fraction, zero split-fitted constants)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--golden_part_tile", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--system_body_macro", type=int, default=1)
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
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Speedrun Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--dyn_eval", type=int, default=0)
    ap.add_argument("--dyn_holdout_docs", type=int, default=40)
    ap.add_argument("--dyn_chunk", type=int, default=128)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--fold_head_temp", type=int, default=1)
    ap.add_argument("--ensemble_k", type=int, default=2)
    ap.add_argument("--target_train_wall", type=float, default=8560.0)
    ap.add_argument("--post_reserve_s", type=float, default=32.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    # Group B (Data Efficiency) orthogonal modular axes (pure static, zero copy/ptr/TTA)
    ap.add_argument(
        "--gb_preset",
        type=str,
        default="none",
        choices=["none", "sched_bema", "prefix_ent", "sched_bema_prefix_ent"],
    )
    ap.add_argument("--lr_shape", type=str, default="linear", choices=["linear", "1m_sqrt", "pow15", "cosine"])
    ap.add_argument("--cd_b2_max", type=float, default=0.0)
    ap.add_argument("--cd_b2_start", type=float, default=0.75)
    ap.add_argument("--emb_wd", type=float, default=0.005)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--sphere_bema", type=int, default=1)
    ap.add_argument("--bema_med_frac", type=float, default=0.88)
    ap.add_argument("--bema_short_frac", type=float, default=0.94)
    ap.add_argument("--bema_anchor_frac", type=float, default=0.80)
    ap.add_argument("--twin_rotate", type=int, default=1)
    ap.add_argument("--zero_sys_after_step", type=int, default=0)
    ap.add_argument("--anneal_min_dead", type=float, default=-1.0)
    ap.add_argument("--ctx_ent_weight", type=int, default=0)
    ap.add_argument("--ctx_ent_lo", type=float, default=0.55)
    ap.add_argument("--ctx_ent_hi", type=float, default=1.45)
    ap.add_argument("--ctx_ent_pow", type=float, default=0.75)
    ap.add_argument("--ctx_ent_anneal_start", type=float, default=0.72)
    ap.add_argument("--ctx_ent_fit_docs", type=int, default=400)
    ap.add_argument("--gap_probe", type=int, default=1)
    ap.add_argument("--gap_probe_docs", type=int, default=12)
    ap.add_argument("--curve_probes", type=int, default=0)
    ap.add_argument("--curve_steps", type=str, default="")
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--fix_sampler_inversion", type=int, default=1)
    # Anti-memorization regularizers (Fused SM90 Logit Z-Loss + Length-Invariant NEFTune + DualSurface + RowEq-AdamH)
    ap.add_argument("--z_loss_coeff", type=float, default=1e-4)
    ap.add_argument("--neftune_eta", type=float, default=0.0)
    ap.add_argument("--neftune_anneal_start", type=float, default=0.50)
    ap.add_argument("--neftune_anneal_end", type=float, default=0.75)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    # Zero-idle async `/data/train/extra/` streaming curriculum (strictly dynamic §1.2-compliant discovery)
    ap.add_argument(
        "--extra_mix_mode",
        type=str,
        default="auto",
        choices=["none", "auto"],
    )
    ap.add_argument("--extra_frac", type=float, default=0.45)
    ap.add_argument("--extra_anneal_start", type=float, default=0.62)
    ap.add_argument("--extra_anneal_end", type=float, default=0.80)
    ap.add_argument("--extra_min_frac", type=float, default=0.0)
    ap.add_argument("--extra_r2_keep", type=float, default=0.35)
    ap.add_argument("--extra_repo_pps_cap", type=int, default=8)
    ap.add_argument("--extra_threads", type=int, default=2)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    if args.gb_preset == "sched_bema":
        args.lr_shape = "1m_sqrt"
        args.wsd_decay = 0.55
        args.min_lr_frac = 0.002
        args.cd_b2_max = 0.992
        args.sphere_bema = 1
        args.swa_start = 0.76
    elif args.gb_preset == "prefix_ent":
        args.ctx_ent_weight = 1
        args.twin_rotate = 1
        args.zero_sys_after_step = 64
        args.anneal_min = 0.45
        args.anneal_min_dead = 0.50
    elif args.gb_preset == "sched_bema_prefix_ent":
        args.lr_shape = "1m_sqrt"
        args.wsd_decay = 0.55
        args.min_lr_frac = 0.002
        args.cd_b2_max = 0.992
        args.sphere_bema = 1
        args.swa_start = 0.76
        args.ctx_ent_weight = 1
        args.twin_rotate = 1
        args.zero_sys_after_step = 64
        args.anneal_min = 0.45
        args.anneal_min_dead = 0.50
    return args


# ----------------------------------------------- async streaming metadata scanner (overlapped with BPE fit/retok)
_META_WORKER_CODE = r"""
import json, re, sys, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')

def iter_chunks(file_path):
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip", buffer_size=16 << 20) as s:
            while True:
                buf = s.read(16777216)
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
                    need_hdr = (len(hdr_buf) < 1024)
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


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    """Zero-gzip repository fingerprint strictly after the shared system header."""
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

    # Lossless SystemBodyMacro (`sr-53` nanotb/171): dynamically compress repeatedly observed complete
    # system prompt bodies from `--data/train` into 1 dedicated vocab slot (literal header/EOT, zero cache).
    bodies = []
    if system_body_macro and src_dec.eot_id is not None:
        sb_counts = collections.Counter()
        for idx in cand_idxs[:128]:
            lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[lo:min(hi, lo + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, lo, lo + int(ends[0]))
                if pref.startswith(M.SYSTEM_HEADER):
                    body = pref[len(M.SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        sb_counts[body] += 1
        bodies = [body for body, n in sb_counts.most_common(4) if n >= 4]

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
    ctok = M.CopyTikTok(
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
            est_u16_bytes = (
                int(int((src_offs[:, 1] - src_offs[:, 0]).sum()) * (n_use / max(1, n_total)) * 2.3)
                if n_total
                else (1 << 20)
            )
            tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
            meta = [tmp_dir, int(n_use), float(cal_mb_s), None]
        except Exception as exc:
            traceback.print_exc()
            meta = [None, 0, 0.0, f"retok_rank0_setup_err: {exc}"]
    else:
        meta = [None, 0, 0.0, None]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[3] is not None:
        raise RuntimeError(meta[3])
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

    # Group D (`sr-56/sr42-buffer-gloo`): native NumPy buffer batch encoding (1.2-1.5x faster, bit-exact)
    from concurrent.futures import ThreadPoolExecutor

    def _enc_one(text: str):
        return ctok.encode_to_numpy(text)

    with ThreadPoolExecutor(max_workers=max(1, int(threads_per_rank))) as _enc_pool, open(shard_path, "wb") as f_sh:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = my_docs[i0:i0 + bs_enc]
            texts = []
            flags = []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                texts.append(s)
                flags.append((hb, he))
            enc_list = list(_enc_pool.map(_enc_one, texts))
            parts = []
            for ids, (hb, he) in zip(enc_list, flags):
                n_i = len(ids) + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if len(ids):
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

    m_err = [None]
    if rank == 0:
        try:
            with open(merged_path, "wb") as f_m:
                f_m.truncate(total_toks * 2)
        except Exception as exc:
            traceback.print_exc()
            m_err[0] = f"merged_truncate_err: {exc}"
    if use_ddp:
        dist.broadcast_object_list(m_err, src=0)
    if m_err[0] is not None:
        raise RuntimeError(m_err[0])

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
    c_err = [None]
    if rank == 0:
        try:
            with open(cats_path, "wb") as f_c:
                f_c.truncate(total_toks)
        except Exception as exc:
            traceback.print_exc()
            c_err[0] = f"pretag_truncate_err: {exc}"
    if use_ddp:
        dist.broadcast_object_list(c_err, src=0)
    if c_err[0] is not None:
        raise RuntimeError(c_err[0])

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

    def __init__(
        self,
        p_inc: np.ndarray,
        repo_ids: np.ndarray,
        holdout_set: set,
        seed: int,
        twin_pkg=None,
        force_one_per_repo: bool = False,
    ):
        self.N = len(p_inc)
        self.twin_pkg = twin_pkg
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
            if force_one_per_repo:
                always_list.append(grp[0])
                rem_grp = grp[1:]
            else:
                rem_grp = []
                for idx in grp:
                    if float(p_inc[idx]) >= 0.9999:
                        always_list.append(idx)
                    else:
                        rem_grp.append(idx)
            u0 = float(rng.random())
            if rem_grp:
                r_idxs = np.asarray(rem_grp, dtype=np.int64)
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
        if self.twin_pkg is not None:
            keep = GB.rotate_twin_keep_mask(keep, self.twin_pkg, epoch)
        return keep


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    golden_part_tile: bool = False,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
):
    """Packs `<=T` sessions intact and `>T` sessions via GoldenPartTile (`1.000x` zero-overlap + `>=warm` causal prefix)
    or 1-Window Rotating Eval-Aligned FFD.
    """
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    stride_max = max(1, T - warm)
    PHI = 0.6180339887498949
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
            u_ep = (((hv % 1048573) * PHI) + float(epoch) * PHI) % 1.0
            c1 = min(n, warm + 1 + int(u_ep * stride_max))
            if c1 >= T - 1:
                c1 = T
                full_bins.append([(s_idx, slo, slo + T, 0)])
            else:
                short_segs.append((-(c1 + 1), s_idx, slo, slo + c1, 0))
            prev_c = c1
            while prev_c < n:
                cur_c = min(n, prev_c + stride_max)
                win_lo = max(0, prev_c - warm)
                sf = prev_c - win_lo
                a_lo = slo + win_lo
                a_hi = slo + cur_c
                seg_len = a_hi - a_lo
                if seg_len == T:
                    full_bins.append([(s_idx, a_lo, a_hi, sf)])
                else:
                    pack_len = seg_len + (1 if a_hi < shi else 0)
                    if pack_len >= T:
                        full_bins.append([(s_idx, a_lo, a_hi, sf)])
                    else:
                        short_segs.append((-pack_len, s_idx, a_lo, a_hi, sf))
                prev_c = cur_c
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
                    pack_len = seg_len + (1 if (slo + hi) < shi else 0)
                    if pack_len >= T:
                        full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                    else:
                        short_segs.append((-pack_len, s_idx, slo + lo, slo + hi, sf))
                if hi >= n:
                    break
                prev = hi
                lo += S

    short_segs.sort()
    packed_bins = []
    heap = []
    for neg_len, s_idx, a_lo, a_hi, sf in short_segs:
        pack_len = -neg_len
        if heap and heap[0][0] + pack_len <= T:
            used, b_idx = heapq.heappop(heap)
            packed_bins[b_idx].append((s_idx, a_lo, a_hi, sf))
            if used + pack_len < T:
                heapq.heappush(heap, (used + pack_len, b_idx))
        else:
            b_idx = len(packed_bins)
            packed_bins.append([(s_idx, a_lo, a_hi, sf)])
            if pack_len < T:
                heapq.heappush(heap, (pack_len, b_idx))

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
                golden_part_tile=golden_part_tile,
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
                        golden_part_tile=golden_part_tile,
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


def assemble_and_tag_bin_fast(toks: np.ndarray, cats_mmap: np.ndarray, segs, T: int, bos_id: int, eos_id: int):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` (`100%` bit-exact `<eos>` document isolation)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    n_segs = len(segs)
    for i_seg, (s_idx, a_lo, a_hi, sf) in enumerate(segs):
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]
        elif sf < L:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = 6
        pos += L
        if i_seg + 1 < n_segs and pos < T and pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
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
                        self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id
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




# --------------------- Detached-Head `<tool_call>` Multi-Horizon MTP Adapter (`k=2, 3`)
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


# --------------------- Clock-Fraction WSD Schedule + SDE Critical-Batch Scaling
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
    lr_shape: str = "linear",
):
    """Continuous clock-fraction WSD (`stable_end = 1 - wsd_decay`) + smooth SDE critical-batch compensation
    (`R_B ** crit_batch_exp` across Stage-3 batch-token doubling) + target annealing + MomCooldown.
    Supports `lr_shape` in `{"linear", "1m_sqrt", "pow15", "cosine"}` (Hägele et al. 2024 / Schaipp et al. 2025).
    """
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        if lr_shape == "1m_sqrt":
            dec = 1.0 - math.sqrt(cd_prog)
        elif lr_shape == "pow15":
            dec = max(0.0, 1.0 - cd_prog) ** 1.5
        elif lr_shape == "cosine":
            dec = 0.5 * (1.0 + math.cos(math.pi * cd_prog))
        else:
            dec = 1.0 - cd_prog
        wsd_f = max(min_lr_frac, min_lr_frac + (1.0 - min_lr_frac) * dec)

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


def prepare_holdout_docs_for_rank(
    ctok: M.CopyTikTok,
    holdout_texts: list,
    seq_len: int,
    rank: int,
    world: int,
    smoke_mode: bool = False,
):
    """Pre-tokenizes & builds exact `tool_args` masks ONCE per rank for ultra-fast multi-candidate BEMA scoring."""
    out = []
    n_docs = len(holdout_texts)
    S = max(1, seq_len // 2)
    for d_idx in range(rank, n_docs, world):
        text = holdout_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > max(seq_len * 24, 24000):
            text = text[:max(seq_len * 24, 24000)]
        ids_list = ctok.encode(text)
        if len(ids_list) < 8:
            continue
        offs_list = ctok.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        wins = []
        lo, prev, n_tok = 0, 0, len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids = ids_list[lo:hi]
            win_mask = a_mask[lo:hi]
            if len(win_ids) > sf and bool(win_mask[sf:].any()):
                wins.append((win_ids, win_mask, sf))
            if hi == n_tok:
                break
            prev = hi
            lo += S
        out.append((float(a_bytes), wins))
    return out


@torch.no_grad()
def eval_prepped_bpb(
    model,
    ctok: M.CopyTikTok,
    prepped_docs: list,
    seq_len: int,
    device: torch.device,
    use_ddp: bool,
) -> float:
    """Evaluates exact `tool_args` BPB on rank-sharded precomputed holdout docs (zero redundant CPU tokenization)."""
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg={"enabled": False, "lr_head": 0.0})
    ln2 = math.log(2.0)
    tot_bits = torch.zeros(2, dtype=torch.float64, device=device)
    for a_bytes, wins in prepped_docs:
        tot_bits[1] += a_bytes
        for win_ids, win_mask, sf in wins:
            T_w = len(win_ids)
            sel_np = np.flatnonzero(win_mask[sf:T_w])
            if sel_np.size == 0:
                continue
            ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
            pos_idx = torch.from_numpy((sf - 1) + sel_np).to(device=device, dtype=torch.long)
            logits_sel = w_helper.logits_at_positions(ids_2d, pos_idx)
            tgt_sel = ids_2d[0].index_select(0, pos_idx + 1)
            nll_bits = F.cross_entropy(logits_sel, tgt_sel, reduction="none") / ln2
            tot_bits[0] += float(nll_bits.double().sum().item())
    if use_ddp:
        dist.all_reduce(tot_bits, op=dist.ReduceOp.SUM)
    if float(tot_bits[1].item()) <= 0.0:
        return float("inf")
    return float(tot_bits[0].item() / tot_bits[1].item())


@torch.no_grad()
def calibrate_and_fold_head_temp(
    model,
    ctok: M.CopyTikTok,
    prepped_docs: list,
    seq_len: int,
    device: torch.device,
    use_ddp: bool,
    min_gain_bpb: float = 0.00015,
) -> dict:
    """Zero-FLOP folded `s* = 1 / tau*` calibration on unseen `/data/train` singleton-repo `val_sel` docs."""
    scales = [round(0.84 + 0.01 * k, 4) for k in range(35)]
    idx_1p0 = scales.index(1.0)
    n_g = len(scales)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg={"enabled": False, "lr_head": 0.0})
    ln2 = math.log(2.0)
    tot_vec = torch.zeros(n_g + 1, dtype=torch.float64, device=device)
    for a_bytes, wins in prepped_docs:
        tot_vec[n_g] += a_bytes
        for win_ids, win_mask, sf in wins:
            T_w = len(win_ids)
            sel_np = np.flatnonzero(win_mask[sf:T_w])
            if sel_np.size == 0:
                continue
            ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
            pos_idx = torch.from_numpy((sf - 1) + sel_np).to(device=device, dtype=torch.long)
            logits_sel = w_helper.logits_at_positions(ids_2d, pos_idx)
            tgt_sel = ids_2d[0].index_select(0, pos_idx + 1)
            z_tgt = logits_sel.gather(1, tgt_sel[:, None]).squeeze(1)
            for g_i, s in enumerate(scales):
                if s == 1.0:
                    lse = torch.logsumexp(logits_sel, dim=-1)
                    nll_bits = (lse - z_tgt).double().sum() / ln2
                else:
                    lse = torch.logsumexp(logits_sel * s, dim=-1)
                    nll_bits = (lse - z_tgt * s).double().sum() / ln2
                tot_vec[g_i] += nll_bits
    if use_ddp:
        dist.all_reduce(tot_vec, op=dist.ReduceOp.SUM)
    tot_bytes = float(tot_vec[n_g].item())
    if tot_bytes <= 0.0:
        return {"enabled": True, "applied": False, "scale": 1.0, "reason": "no_bytes"}
    bpbs = [float(tot_vec[g_i].item()) / tot_bytes for g_i in range(n_g)]
    bpb_base = bpbs[idx_1p0]
    best_i = int(np.argmin(bpbs))
    best_s = float(scales[best_i])
    best_bpb = float(bpbs[best_i])
    gain = bpb_base - best_bpb
    applied = bool(math.isfinite(best_bpb) and (best_i != idx_1p0) and (gain >= float(min_gain_bpb)))
    if applied:
        model.lm_head.weight.data.mul_(best_s)
        model._ws_dirty = True
    return {
        "enabled": True,
        "applied": applied,
        "scale": best_s if applied else 1.0,
        "best_cand_scale": best_s,
        "bpb_1p0": round(bpb_base, 6),
        "bpb_best": round(best_bpb, 6),
        "gain_bpb": round(gain, 6),
    }


ENS_TEMP_SCALES = [round(0.86 + 0.02 * k, 4) for k in range(16)]


def build_ensemble_member_specs(args) -> list:
    """Builds pure-static heterogeneous K-member architecture & diversity schedule."""
    K = max(1, int(args.ensemble_k))
    s0 = int(args.seed)
    L0 = int(args.layers)
    D0 = int(args.hidden)
    M0 = int(args.mlp_dim)
    lr0 = float(args.lr_mult)
    if K == 1:
        return [{
            "name": f"m0_L{L0}_m{M0}",
            "layers": L0,
            "hidden": D0,
            "mlp_dim": M0,
            "heads": int(args.heads),
            "kv_heads": int(args.kv_heads),
            "gate_groups": int(args.gate_groups),
            "head_dim": int(args.head_dim),
            "rope_dim": int(args.rope_dim),
            "window_schedule": args.window_schedule,
            "lr_mult": lr0,
            "seed": s0,
            "wall_frac": 1.0,
            "epoch_offset": 0,
        }]

    is_prod_shape = (L0 == 24 and D0 == 1024)
    m0_win = (
        "1024,1024,2048,2048,4096,-1,2048,4096,4096,8192,2048,-1"
        if is_prod_shape
        else args.window_schedule
    )
    m1_layers = 16 if is_prod_shape else max(2, (L0 * 2) // 3)
    m1_mlp = 3072 if is_prod_shape else max(64, ((M0 * 8 // 5) + 63) // 64 * 64)
    m1_win = "1024,2048,4096,8192,2048,-1,1024,2048,4096,8192,-1,1024,2048,4096,8192,-1" if is_prod_shape else "1024,2048,4096,-1,2048,4096,8192,-1"
    m1_lr = round(lr0 * (0.94 / 0.85), 4)

    specs = [
        {
            "name": f"m0_deep{L0}_m{M0}",
            "layers": L0,
            "hidden": D0,
            "mlp_dim": M0,
            "heads": int(args.heads),
            "kv_heads": int(args.kv_heads),
            "gate_groups": int(args.gate_groups),
            "head_dim": int(args.head_dim),
            "rope_dim": int(args.rope_dim),
            "window_schedule": m0_win,
            "lr_mult": lr0,
            "seed": s0,
            "wall_frac": 0.52 if K == 2 else 0.36,
            "epoch_offset": 0,
        },
        {
            "name": f"m1_wide{m1_layers}_m{m1_mlp}",
            "layers": m1_layers,
            "hidden": D0,
            "mlp_dim": m1_mlp,
            "heads": int(args.heads),
            "kv_heads": int(args.kv_heads),
            "gate_groups": int(args.gate_groups),
            "head_dim": int(args.head_dim),
            "rope_dim": int(args.rope_dim),
            "window_schedule": m1_win,
            "lr_mult": m1_lr,
            "seed": s0 + 101,
            "wall_frac": 0.48 if K == 2 else 0.33,
            "epoch_offset": 7,
        },
    ]
    for extra_k in range(2, K):
        mk_layers = 20 if is_prod_shape else max(2, (L0 * 5) // 6)
        mk_mlp = 3072 if is_prod_shape else max(64, ((M0 * 6 // 5) + 63) // 64 * 64)
        specs.append({
            "name": f"m{extra_k}_mid{mk_layers}_m{mk_mlp}",
            "layers": mk_layers,
            "hidden": D0,
            "mlp_dim": mk_mlp,
            "heads": int(args.heads),
            "kv_heads": int(args.kv_heads),
            "gate_groups": int(args.gate_groups),
            "head_dim": int(args.head_dim),
            "rope_dim": int(args.rope_dim),
            "window_schedule": "1024,2048,2048,4096,-1,2048,4096,8192,2048,-1",
            "lr_mult": round(lr0 * (0.88 / 0.85), 4),
            "seed": s0 + 101 * extra_k,
            "wall_frac": 0.31,
            "epoch_offset": 7 * extra_k - 1,
        })
    wf_sum = sum(sp["wall_frac"] for sp in specs)
    for sp in specs:
        sp["wall_frac"] = sp["wall_frac"] / max(1e-9, wf_sum)
    return specs


@torch.no_grad()
def collect_prepped_target_logprobs(
    model,
    ctok: M.CopyTikTok,
    prepped_docs: list,
    seq_len: int,
    scales: list,
    device: torch.device,
):
    """Collects exact `[len(scales), M_loc]` float32 target log-probs on rank-local holdout windows (`<1 MiB` CPU RAM)."""
    n_g = len(scales)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg={"enabled": False, "lr_head": 0.0})
    chunks = []
    tot_bytes = 0.0
    for a_bytes, wins in prepped_docs:
        tot_bytes += float(a_bytes)
        for win_ids, win_mask, sf in wins:
            T_w = len(win_ids)
            sel_np = np.flatnonzero(win_mask[sf:T_w])
            if sel_np.size == 0:
                continue
            ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
            pos_idx = torch.from_numpy((sf - 1) + sel_np).to(device=device, dtype=torch.long)
            logits_sel = w_helper.logits_at_positions(ids_2d, pos_idx)
            tgt_sel = ids_2d[0].index_select(0, pos_idx + 1)
            z_tgt = logits_sel.gather(1, tgt_sel[:, None]).squeeze(1)
            lp_win = torch.empty((n_g, int(sel_np.size)), dtype=torch.float32, device=device)
            for g_i, s in enumerate(scales):
                if abs(s - 1.0) <= 1e-7:
                    lp_win[g_i] = z_tgt - torch.logsumexp(logits_sel, dim=-1)
                else:
                    lp_win[g_i] = z_tgt * s - torch.logsumexp(logits_sel * s, dim=-1)
            chunks.append(lp_win.cpu())
    if chunks:
        return torch.cat(chunks, dim=1), tot_bytes
    return torch.empty((n_g, 0), dtype=torch.float32), tot_bytes


@torch.no_grad()
def calibrate_ensemble_weights_and_temps(
    member_cal_lps: list,
    cal_bytes_loc: float,
    member_val_lps: list,
    val_bytes_loc: float,
    scales: list,
    device: torch.device,
    use_ddp: bool,
) -> dict:
    """Exact zero-VRAM joint `(w_k, inv_tau_k)` probability-mixture calibration on Split A + OOS readout on Split B."""
    K = len(member_cal_lps)
    n_g = len(scales)
    idx_1p0 = scales.index(1.0)
    ln2 = math.log(2.0)

    def _eval_mix_bpb(lps_list, b_loc, weights, s_indices):
        M_loc = int(lps_list[0].shape[1]) if lps_list else 0
        acc = torch.zeros(2, dtype=torch.float64, device=device)
        acc[1] = float(b_loc)
        if M_loc > 0:
            lw = [math.log(max(1e-8, float(w))) for w in weights]
            mix = None
            for k_i in range(K):
                term = lps_list[k_i][int(s_indices[k_i])].to(device=device, dtype=torch.float64) + lw[k_i]
                mix = term if mix is None else torch.logaddexp(mix, term)
            acc[0] = float((-mix.sum() / ln2).item())
        if use_ddp:
            dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        if float(acc[1].item()) <= 0.0:
            return float("inf")
        return float(acc[0].item() / acc[1].item())

    # 1. Individual member Split-A temperature curves
    indiv_cal = torch.zeros((K, n_g + 1), dtype=torch.float64, device=device)
    for k_i in range(K):
        indiv_cal[k_i, n_g] = float(cal_bytes_loc)
        if member_cal_lps[k_i].shape[1] > 0:
            lp_k = member_cal_lps[k_i].to(device=device, dtype=torch.float64)
            indiv_cal[k_i, :n_g] = (-lp_k.sum(dim=1)) / ln2
    if use_ddp:
        dist.all_reduce(indiv_cal, op=dist.ReduceOp.SUM)
    cal_tot_bytes = float(indiv_cal[0, n_g].item()) if K > 0 else 0.0
    if cal_tot_bytes <= 0.0:
        unif_w = [1.0 / K for _ in range(K)]
        return {"applied": False, "weights": unif_w, "inv_temps": [1.0] * K, "reason": "no_cal_bytes"}

    indiv_best_idx = []
    indiv_cal_1p0 = []
    indiv_cal_best = []
    for k_i in range(K):
        curve = [float(indiv_cal[k_i, g].item()) / cal_tot_bytes for g in range(n_g)]
        b_idx = int(np.argmin(curve))
        if curve[idx_1p0] - curve[b_idx] < 0.00015:
            b_idx = idx_1p0
        indiv_best_idx.append(b_idx)
        indiv_cal_1p0.append(round(curve[idx_1p0], 6))
        indiv_cal_best.append(round(curve[b_idx], 6))

    unif_w = [1.0 / K for _ in range(K)]
    bpb_unif_1p0 = _eval_mix_bpb(member_cal_lps, cal_bytes_loc, unif_w, [idx_1p0] * K)
    bpb_unif_indiv = _eval_mix_bpb(member_cal_lps, cal_bytes_loc, unif_w, indiv_best_idx)

    best_w = list(unif_w)
    best_s_idx = list(indiv_best_idx if bpb_unif_indiv + 1e-7 < bpb_unif_1p0 else [idx_1p0] * K)
    best_cal_bpb = min(bpb_unif_1p0, bpb_unif_indiv)

    if K == 2:
        w_grid = [round(0.20 + 0.025 * j, 4) for j in range(25)]
        n_w = len(w_grid)
        grid_bits = torch.zeros((n_g, n_w, n_g), dtype=torch.float64, device=device)
        M_loc = int(member_cal_lps[0].shape[1])
        if M_loc > 0:
            lp0 = member_cal_lps[0].to(device=device, dtype=torch.float32)
            lp1 = member_cal_lps[1].to(device=device, dtype=torch.float32)
            w_t = torch.tensor(w_grid, dtype=torch.float32, device=device).view(n_w, 1, 1)
            omw_t = 1.0 - w_t
            for g0 in range(n_g):
                l0 = lp0[g0].unsqueeze(0)
                mx = torch.maximum(l0, lp1)
                e0 = torch.exp(l0 - mx).unsqueeze(0)
                e1 = torch.exp(lp1 - mx).unsqueeze(0)
                mix_lp = mx.unsqueeze(0) + torch.log((w_t * e0 + omw_t * e1).clamp_min(1e-38))
                grid_bits[g0] = (-mix_lp.double().sum(dim=-1)) / ln2
        if use_ddp:
            dist.all_reduce(grid_bits, op=dist.ReduceOp.SUM)
        grid_bpb = (grid_bits / cal_tot_bytes).cpu().numpy()
        flat_min = int(np.argmin(grid_bpb))
        g0_opt, w_opt_i, g1_opt = np.unravel_index(flat_min, grid_bpb.shape)
        cand_bpb = float(grid_bpb[g0_opt, w_opt_i, g1_opt])
        if math.isfinite(cand_bpb) and (best_cal_bpb - cand_bpb >= 0.00010):
            # Mild 15% shrinkage toward 0.50 to guard Split-A variance
            w0_shrunk = round(0.85 * float(w_grid[w_opt_i]) + 0.15 * 0.50, 4)
            cand_w = [w0_shrunk, round(1.0 - w0_shrunk, 4)]
            cand_s_idx = [int(g0_opt), int(g1_opt)]
            shrunk_bpb = _eval_mix_bpb(member_cal_lps, cal_bytes_loc, cand_w, cand_s_idx)
            if shrunk_bpb <= best_cal_bpb:
                best_w = cand_w
                best_s_idx = cand_s_idx
                best_cal_bpb = shrunk_bpb
    else:
        # Simplex search around uniform for K >= 3 using each member's calibrated temperature
        step_w = 0.05
        cand_ws = [unif_w]
        if K == 3:
            for i0 in range(4, 13):
                for i1 in range(4, 13):
                    i2 = 20 - i0 - i1
                    if 4 <= i2 <= 12:
                        cand_ws.append([round(i0 * step_w, 4), round(i1 * step_w, 4), round(i2 * step_w, 4)])
        for cw in cand_ws:
            cb = _eval_mix_bpb(member_cal_lps, cal_bytes_loc, cw, best_s_idx)
            if cb + 0.00010 < best_cal_bpb:
                best_cal_bpb = cb
                best_w = [round(0.85 * w + 0.15 / K, 4) for w in cw]
        ws_sum = sum(best_w)
        best_w = [round(w / ws_sum, 4) for w in best_w]

    best_inv_temps = [float(scales[idx]) for idx in best_s_idx]

    # 2. Unbiased out-of-sample readout on unseen Split B (`val_indep`)
    val_info = {}
    indiv_val = [
        _eval_mix_bpb(
            [member_val_lps[k_i]], val_bytes_loc, [1.0], [indiv_best_idx[k_i]]
        ) if False else None
        for k_i in range(K)
    ]
    # Exact per-member + ensemble Split-B BPB
    val_vec = torch.zeros(K + 3, dtype=torch.float64, device=device)
    val_vec[K + 2] = float(val_bytes_loc)
    M_val = int(member_val_lps[0].shape[1]) if member_val_lps else 0
    if M_val > 0:
        for k_i in range(K):
            lp_v = member_val_lps[k_i][indiv_best_idx[k_i]].to(device=device, dtype=torch.float64)
            val_vec[k_i] = float((-lp_v.sum() / ln2).item())
        # Uniform (1/K, 1.0)
        mix_u = None
        lw_u = math.log(1.0 / K)
        for k_i in range(K):
            t_u = member_val_lps[k_i][idx_1p0].to(device=device, dtype=torch.float64) + lw_u
            mix_u = t_u if mix_u is None else torch.logaddexp(mix_u, t_u)
        val_vec[K] = float((-mix_u.sum() / ln2).item())
        # Calibrated (best_w, best_s_idx)
        mix_c = None
        for k_i in range(K):
            t_c = member_val_lps[k_i][best_s_idx[k_i]].to(device=device, dtype=torch.float64) + math.log(max(1e-8, best_w[k_i]))
            mix_c = t_c if mix_c is None else torch.logaddexp(mix_c, t_c)
        val_vec[K + 1] = float((-mix_c.sum() / ln2).item())
    if use_ddp:
        dist.all_reduce(val_vec, op=dist.ReduceOp.SUM)
    val_tot_bytes = float(val_vec[K + 2].item())
    if val_tot_bytes > 0.0:
        m_val_bpbs = [round(float(val_vec[k_i].item()) / val_tot_bytes, 6) for k_i in range(K)]
        ens_u_val = float(val_vec[K].item()) / val_tot_bytes
        ens_c_val = float(val_vec[K + 1].item()) / val_tot_bytes
        best_single_val = min(m_val_bpbs)
        val_info = {
            "member_val_indep_bpb": m_val_bpbs,
            "best_single_val_indep_bpb": round(best_single_val, 6),
            "ens_unif_1p0_val_indep_bpb": round(ens_u_val, 6),
            "ens_cal_val_indep_bpb": round(ens_c_val, 6),
            "ens_gain_vs_best_single_bpb": round(best_single_val - ens_c_val, 6),
            "ens_gain_vs_mean_single_bpb": round(float(np.mean(m_val_bpbs)) - ens_c_val, 6),
        }

    return {
        "applied": True,
        "K": K,
        "weights": best_w,
        "inv_temps": best_inv_temps,
        "indiv_cal_1p0_bpb": indiv_cal_1p0,
        "indiv_cal_best_bpb": indiv_cal_best,
        "indiv_best_scales": [float(scales[i]) for i in indiv_best_idx],
        "cal_unif_1p0_bpb": round(bpb_unif_1p0, 6),
        "cal_unif_indiv_bpb": round(bpb_unif_indiv, 6),
        "cal_best_bpb": round(best_cal_bpb, 6),
        "cal_ens_gain_vs_best_single_bpb": round(min(indiv_cal_best) - best_cal_bpb, 6),
        **val_info,
    }


@torch.no_grad()
def verify_ensemble_causality(out_dir: str, device: torch.device, seq_len: int) -> float:
    """Verifies exact prefix-perturbation causality & statelessness on loaded `_EnsembleM`."""
    ens_m = M.load(out_dir, device)
    T_chk = min(int(seq_len), 640)
    if T_chk < 16:
        return 0.0
    g = torch.Generator().manual_seed(4242)
    V = int(ens_m.vocab)
    x = torch.randint(0, max(2, V - 8), (1, T_chk), generator=g, dtype=torch.long)
    if T_chk > 96:
        x[0, T_chk // 3] = int(ens_m.eos_id)
    y = x.clone()
    cut = T_chk // 2 + 17
    y[:, cut:] = torch.randint(0, max(2, V - 8), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = ens_m.logits(x)[:, :cut]
    ly = ens_m.logits(y)[:, :cut]
    diff_cau = float((lx - ly).abs().max().item())
    # Also verify statelessness (rerunning `x` after `y` gives bit-identical output)
    lx2 = ens_m.logits(x)[:, :cut]
    diff_state = float((lx - lx2).abs().max().item())
    del ens_m
    return max(diff_cau, diff_state)


@torch.no_grad()
def eval_static_holdout_bpb(
    model,
    ctok: M.CopyTikTok,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
) -> float:
    """8-GPU parallel exact `tool_args` BPB evaluation for gating Cooldown SWA vs Final FP32 weights."""
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return float("inf")
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg={"enabled": False, "lr_head": 0.0})
    ln2 = math.log(2.0)
    tot_bits = torch.zeros(2, dtype=torch.float64, device=device)
    for d_idx in range(rank, n_docs, world):
        text = holdout_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > max(seq_len * 24, 24000):
            text = text[:max(seq_len * 24, 24000)]
        ids_list = w_helper.tokenize(text)
        if len(ids_list) < 8:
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
        tot_bits[1] += float(a_bytes)
        S = max(1, seq_len // 2)
        lo, prev, n_tok = 0, 0, len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids = ids_list[lo:hi]
            win_mask = a_mask[lo:hi]
            if len(win_ids) > sf and bool(win_mask[sf:].any()):
                ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
                logits = w_helper.logits(ids_2d)[0]
                T_w = len(win_ids)
                sel = torch.from_numpy(win_mask[sf:T_w]).to(device=device, dtype=torch.bool)
                nll_bits = F.cross_entropy(logits[sf - 1:T_w - 1], ids_2d[0, sf:T_w], reduction="none") / ln2
                tot_bits[0] += float(nll_bits[sel].double().sum().item())
            if hi == n_tok:
                break
            prev = hi
            lo += S
    if use_ddp:
        dist.all_reduce(tot_bits, op=dist.ReduceOp.SUM)
    if float(tot_bits[1].item()) <= 0.0:
        return float("inf")
    return float(tot_bits[0].item() / tot_bits[1].item())


@torch.no_grad()
def verify_stack_causality(
    model,
    ctok: M.CopyTikTok,
    device: torch.device,
    seq_len: int,
    dyn_cfg: dict,
    head_fisher,
    bonus=None,
) -> float:
    """Strict prefix-perturbation causality + statelessness check on the full scorer wrapper
    with realistic `<tool_response>` + `<tool_call>` spans before and after `cut`."""
    c_sz = max(64, int((dyn_cfg or {}).get("chunk", 128)))
    T_chk = min(int(seq_len), max(c_sz * 4 + 73, 640))
    if T_chk < 32:
        return 0.0
    w_wrap = M._M(
        model, ctok, device, seq_len,
        dyn_cfg=dyn_cfg, head_fisher=head_fisher, bonus=bonus,
    )
    g = torch.Generator().manual_seed(7171)
    V = int(model.c["vocab"])
    x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    tok_resp = ctok.token_to_id("<tool_response>")
    tok_endresp = ctok.token_to_id("</tool_response>")
    tok_call = ctok.token_to_id("<tool_call>")
    tok_endcall = ctok.token_to_id("</tool_call>")
    if tok_resp is not None and tok_endresp is not None and T_chk > 160:
        x[0, 12] = int(tok_resp)
        x[0, 96] = int(tok_endresp)
    if tok_call is not None and tok_endcall is not None and T_chk > 240:
        x[0, 120] = int(tok_call)
        # Repeat a short sequence from tool_response inside tool_call so exact span match is exercised
        x[0, 130:146] = x[0, 20:36].clone()
        x[0, T_chk - 20] = int(tok_endcall)
    cut = min(T_chk - 16, max(160, T_chk // 2 + 17))
    y = x.clone()
    y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    # Also check statelessness (2nd identical call on x == 1st call on x)
    lx2 = w_wrap.logits(x)[:, :cut]
    diff_cau = float((lx - ly).abs().max().item())
    diff_stateless = float((lx - lx2).abs().max().item())
    return max(diff_cau, diff_stateless)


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
    & Spherical DynEval on unseen `--data/train` singleton repos.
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
        {"name": "mr2_128_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.12, "dec_fast": 0.085, "dec_slow": 0.006, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.0},
        {"name": "mr3_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.0},
        {"name": "mr3_128_mid_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.0},
        {"name": "mr3_128_mid_tilt_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.72, "r0_pow": 0.90, "eta_mlp": 0.0},
        {"name": "mr3_128_conj_mlp_down", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.012, "dec_mlp": 0.03, "mlp_mode": "down"},
        {"name": "mr3_128_conj_mlp_soft", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.004, "dec_mlp": 0.03, "mlp_mode": "full"},
        {"name": "mr3_128_conj_mlp_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.008, "dec_mlp": 0.03, "mlp_mode": "full"},
        {"name": "mr3_128_conj_mlp_strong", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.016, "dec_mlp": 0.04, "mlp_mode": "full"},
        {"name": "mr3_128_tilt_mlp_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.34, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.72, "r0_pow": 0.90, "eta_mlp": 0.008, "dec_mlp": 0.03, "mlp_mode": "full"},
        {"name": "mr3_256_conj_mlp_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.010, "dec_mlp": 0.04, "mlp_mode": "full"},
    ]
    if smoke_mode:
        candidates = [candidates[0], candidates[3], candidates[5], candidates[7]]

    n_cand = len(candidates)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    Wh0 = model.lm_head.weight.detach().float()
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
            if smoke_mode and len(text) > max(seq_len * 24, 24000):
                text = text[:max(seq_len * 24, 24000)]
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
                    has_last_mlp = model.layers[-1].mlp_dim > 0
                    if has_last_mlp:
                        x_mid, h_mlp = model.hidden(
                            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                            log_pos=log_pos_r, sink_local=sink_r, return_pre_last_mlp=True,
                        )
                        h_static = model.finish_last_mlp(x_mid, h_mlp)
                    else:
                        x_mid, h_mlp = None, None
                        h_static = model.hidden(
                            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                            log_pos=log_pos_r, sink_local=sink_r,
                        )
                    w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
                    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                    sel_mask = torch.from_numpy(win_mask_np[sf:len(win_ids_list)]).to(device=device, dtype=torch.bool)
                    cached_windows.append((d_idx, sf, ids_1d, sel_mask, h_static, x_mid, h_mlp, w_tgt, w_np, reset_np))
                if hi == n_tok:
                    break
                prev = hi
                lo += S

        for c_idx, c_cfg in enumerate(candidates):
            use_c_mlp = float(c_cfg.get("eta_mlp", 0.0)) > 0.0 and (model.layers[-1].mlp_dim > 0)
            for (d_idx, sf, ids_1d, sel_mask, h_static, x_mid, h_mlp, w_tgt, w_np, reset_np) in cached_windows:
                if use_c_mlp and x_mid is not None:
                    logits = M.dyn_logits_from_pre_mlp(
                        model, x_mid, h_mlp, ids_1d, w_tgt, w_np, reset_np, head_fisher, c_cfg,
                        bij_lut=w_helper._bij_lut, return_h=False,
                    )
                else:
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
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head", "eta_mlp"):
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


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def _run_main():
    t_wall0 = time.perf_counter()
    args = parse()
    use_ddp = "RANK" in os.environ
    if use_ddp:
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group("nccl", device_id=device)
        else:
            dist.init_process_group("gloo")
            device = torch.device("cpu")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    retok_tmp_dir = None
    loader = None
    extra_loader = None
    _run_ok = False
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        train_dir = args.data if os.path.isfile(os.path.join(args.data, "tokens.bin")) else os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)

        # 1. Start async streaming metadata scan on rank 0 BEFORE BPE fit + parallel retok
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

        # Optional canonical Group B `[B][15m-sub10]` proxy: filter strictly to `sha1(repo_key)[-1] == "0"`
        prejoined_meta = None
        prejoined_meta_s = 0.0
        prejoined_meta_err = ""
        if bool(args.sub10_proxy):
            n_src_orig = len(src_offs)
            if rank == 0:
                try:
                    raw_meta_all, prejoined_meta_s, prejoined_meta_err = meta_scanner.join()
                    if raw_meta_all is None:
                        raise RuntimeError(f"sub10_proxy requires train metadata repo_key (err={prejoined_meta_err})")
                    res_all, repos_all, insts_all = raw_meta_all
                    keep_src = np.asarray(
                        [
                            i for i, rk in enumerate(repos_all)
                            if rk and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
                        ],
                        dtype=np.int64,
                    )
                    if len(keep_src) == 0:
                        raise RuntimeError("sub10_proxy matched 0 sessions on train split")
                    prejoined_meta = (
                        res_all[keep_src],
                        [repos_all[int(i)] for i in keep_src],
                        [insts_all[int(i)] for i in keep_src],
                    )
                    n_sub_repos = len(set(prejoined_meta[1]))
                    sub_src_toks = int((src_offs[keep_src, 1] - src_offs[keep_src, 0]).sum())
                    print(
                        f"[sub10-proxy] sha1(repo_key)[-1]=='0': docs={len(keep_src)}/{n_src_orig} "
                        f"({100.0 * len(keep_src) / max(1, n_src_orig):.2f}%) repos={n_sub_repos} "
                        f"src_toks={sub_src_toks / 1e6:.1f}M meta_s={prejoined_meta_s:.1f}s",
                        flush=True,
                    )
                    keep_pkg = [keep_src, None]
                except Exception as exc:
                    traceback.print_exc()
                    keep_pkg = [None, f"sub10_proxy_err: {exc}"]
            else:
                keep_pkg = [None, None]
            if use_ddp:
                dist.broadcast_object_list(keep_pkg, src=0)
            if keep_pkg[1] is not None:
                raise RuntimeError(keep_pkg[1])
            keep_src = keep_pkg[0]
            src_offs = src_offs[keep_src]
            meta_scanner = None

        need_holdout = bool(args.dyn_eval or args.use_swa or args.fold_head_temp or args.gap_probe)
        pre_hold_src = set()
        if need_holdout and args.dyn_holdout_docs > 0 and len(src_offs) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(len(src_offs), size=min(max(64, int(args.dyn_holdout_docs) * 2), len(src_offs) // 8), replace=False)
            pre_hold_src = set(int(x) for x in cand_pool)

        # 2. Fit IsoHomoCopyTikTok BPE (`V=32,768`, `4200 x 4K` + `10% <tool_call>`) strictly on `--data/train`
        t_tok0 = time.perf_counter()
        tok_status = [None]
        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
                tok_out_tmp = os.path.join(args.out, "custom_tok.json")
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
                )
                ctok.save(tok_out_tmp)
            except Exception as exc:
                traceback.print_exc()
                tok_status[0] = f"fit_copy_tokenizer_err: {exc}"
        if use_ddp:
            dist.broadcast_object_list(tok_status, src=0)
        if tok_status[0] is not None:
            raise RuntimeError(tok_status[0])
        if rank != 0:
            ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Multi-rank parallel corpus re-tokenization + 9-category transducer-canonicalized pre-tagging
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join overlapped metadata scan + Within-Repo PPS (pure fraction) + Unseen Holdout Split
        plan_err = None
        if rank == 0:
            try:
                if prejoined_meta is not None:
                    raw_meta, meta_s, meta_err = prejoined_meta, prejoined_meta_s, prejoined_meta_err
                else:
                    raw_meta, meta_s, meta_err = meta_scanner.join()
                if raw_meta is not None and len(doc_indices) != len(src_offs):
                    res_full, repos_full, insts_full = raw_meta
                    idx_np = np.asarray(doc_indices, dtype=np.int64)
                    meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
                else:
                    meta = raw_meta
                prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                    toks, offs, tagger, args.stratify_shards, args.seed + 1000
                )
                k_hold = int(args.dyn_holdout_docs) if need_holdout else 0
                if bool(args.sub10_proxy) and k_hold > 32:
                    k_hold = 32
                if 0 < args.max_steps <= 16 and need_holdout:
                    k_hold = min(8, max(4, len(offs) // 16))
                holdout_docs = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len)
                holdout_set = set(holdout_docs)
                val_repo_keys = sorted({
                    meta[1][d_i] for d_i in holdout_docs
                    if meta is not None and d_i < len(meta[1]) and meta[1][d_i]
                })
                train_res1_repos = sorted({
                    meta[1][i] for i in range(len(meta[1]))
                    if meta is not None and int(meta[0][i]) == 1 and meta[1][i]
                }) if meta is not None else []
                target_sys_block = ""
                _n_probe_thk = 0
                _n_has_thk = 0
                for _si in range(min(16, len(src_offs))):
                    _slo, _shi = int(src_offs[_si, 0]), int(src_offs[_si, 1])
                    _head_txt, _, _ = src_dec.decode_body(src_toks, _slo, min(_shi, _slo + 8192))
                    if not target_sys_block:
                        _blk = ES.extract_sys_block(_head_txt)
                        if len(_blk) >= 512:
                            target_sys_block = _blk
                    _n_probe_thk += 1
                    if "<think>" in _head_txt:
                        _n_has_thk += 1
                target_has_think = (_n_probe_thk == 0) or (_n_has_thk * 2 >= _n_probe_thk)
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, meta, prompt_hashes, holdout_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess and not args.golden_part_tile),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    fix_sampler_inversion=bool(args.fix_sampler_inversion),
                )
                twin_pkg = (
                    GB.extract_equal_quality_twins(offs, meta, prompt_hashes, holdout_set)
                    if bool(args.twin_rotate)
                    else None
                )
                train_doc_ids = [i for i in range(len(offs)) if i not in holdout_set]
                train_probe_docs = (
                    GB.build_matched_train_probe_docs(
                        offs, cats_mmap, train_doc_ids, holdout_docs[:max(1, int(args.gap_probe_docs))],
                        meta, p_inc, T=args.seq_len, max_windows=2, seed=args.seed + 313,
                    )
                    if bool(args.gap_probe) and len(holdout_docs) > 0
                    else []
                )
                ent_pkg = None
                ent_stats = {"enabled": False}
                if bool(args.ctx_ent_weight):
                    H_big_np, H_tri_np, n_tri_np, ent_stats = GB.fit_causal_prefix_entropy_lut(
                        toks, offs, train_doc_ids, vocab_size=ctok.vocab_size,
                        seed=args.seed + 19, fit_docs=int(args.ctx_ent_fit_docs),
                    )
                    ent_stats["enabled"] = True
                    ent_pkg = (H_big_np, H_tri_np, n_tri_np)
                plan_pkg = (
                    sess_hashes, shard_of, n_prompts, eff_shards, holdout_docs, p_inc, repo_ids,
                    sel_stats, meta_s, meta_err, twin_pkg, train_probe_docs, ent_stats,
                    val_repo_keys, train_res1_repos, target_sys_block, target_has_think,
                )
            except Exception as exc:
                traceback.print_exc()
                plan_pkg = None
                ent_pkg = None
                plan_err = f"plan_rank0_err: {exc}"
        else:
            plan_pkg = None
            ent_pkg = None

        if use_ddp:
            obj_list = [plan_pkg, plan_err]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg, plan_err = obj_list[0], obj_list[1]
        if plan_err is not None:
            raise RuntimeError(plan_err)
        (
            sess_hashes, shard_of, n_prompts, eff_shards, holdout_docs, p_inc, repo_ids,
            sel_stats, meta_s, meta_err, twin_pkg, train_probe_docs, ent_stats,
            val_repo_keys, train_res1_repos, target_sys_block, target_has_think,
        ) = plan_pkg
        holdout_set = set(holdout_docs)
        val_repo_keys_set = set(val_repo_keys)
        train_res1_repos_set = set(train_res1_repos)

        H_big_gpu = H_tri_gpu = n_tri_gpu = None
        if bool(args.ctx_ent_weight):
            M_tri = 1 << 20
            if rank == 0:
                H_big_gpu = torch.from_numpy(ent_pkg[0]).to(device=device, dtype=torch.float32)
                H_tri_gpu = torch.from_numpy(ent_pkg[1]).to(device=device, dtype=torch.float32)
                n_tri_gpu = torch.from_numpy(ent_pkg[2]).to(device=device, dtype=torch.float32)
                ent_pkg = None
            else:
                H_big_gpu = torch.empty(ctok.vocab_size, dtype=torch.float32, device=device)
                H_tri_gpu = torch.empty(M_tri, dtype=torch.float32, device=device)
                n_tri_gpu = torch.empty(M_tri, dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(H_big_gpu, src=0)
                dist.broadcast(H_tri_gpu, src=0)
                dist.broadcast(n_tri_gpu, src=0)

        holdout_texts = []
        if need_holdout:
            for d_i in holdout_docs:
                src_i = int(doc_indices[d_i])
                slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                holdout_texts.append(s_txt)
        train_probe_texts = []
        if train_probe_docs:
            for d_i in train_probe_docs:
                src_i = int(doc_indices[d_i])
                slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                train_probe_texts.append(s_txt)

        # 5. Build OOM-Proof 2-Stage (or optional 3-Stage) Native-32K Progressive Context schedule
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            if T_final <= 32768:
                T1 = max(128, T_final // 2)
                B1 = B_final * 2
                T2 = T_final
                B2 = B_final
                if bool(args.stage3_double):
                    stages = [
                        (T1, B1, float(args.stage1_end)),
                        (T2, B2, float(args.stage2_end)),
                        (T_final, B_final * 2, 2.0),
                    ]
                else:
                    # Constant 32K local tokens/GPU (16Kx16 -> 32Kx8): OOM-proof for L=24 D=1024 & L=16 M=4096!
                    stages = [
                        (T1, B1, float(args.stage1_end)),
                        (T2, B2, 2.0),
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
        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        smoke_mode = 0 < args.max_steps <= 16
        raw_corpus_toks = max(1, int(retok_stats.get("total_toks", 1)))

        # Split unseen holdout docs ONCE across all members:
        #   Split A (`cal_texts`): SWA/BEMA/PEMA selection + folded `1/tau*` or `(w_k, inv_tau_k)` ensemble calibration
        #   Split B (`stack_docs`, `stack_texts`): independent out-of-sample memorization gap & ensemble val probe
        n_hold = len(holdout_texts)
        n_split = max(1, n_hold // 2) if n_hold >= 2 else n_hold
        cal_texts = holdout_texts[:n_split]
        stack_docs = holdout_docs[n_split:] if n_hold >= 2 else holdout_docs
        stack_texts = holdout_texts[n_split:] if n_hold >= 2 else holdout_texts
        cal_prepped = (
            prepare_holdout_docs_for_rank(ctok, cal_texts, T_final, rank, world, smoke_mode=smoke_mode)
            if len(cal_texts) > 0
            else []
        )
        val_indep_prepped = (
            prepare_holdout_docs_for_rank(ctok, stack_texts, T_final, rank, world, smoke_mode=smoke_mode)
            if len(stack_texts) > 0
            else []
        )
        tr_probe_prepped = (
            prepare_holdout_docs_for_rank(ctok, train_probe_texts, T_final, rank, world, smoke_mode=smoke_mode)
            if (bool(args.gap_probe) or bool(args.curve_probes)) and len(train_probe_texts) > 0
            else []
        )

        # Shared 9-Category LUTs & DualSurface owner map
        surf_rows_all = None
        if args.use_in_surface or args.use_surf_head:
            surf_rows_all = LEX.surface_rows(
                ctok.pb,
                tagger.canon_lut,
                specials=(*ctok.special_tokens.values(), *ctok.system_bodies.values(), ctok.bos_id, ctok.eos_id),
            ).to(device=device, dtype=torch.long)

        w_dead_lut = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0],
            dtype=torch.float32, device=device,
        )
        if args.ctx_only_conj:
            conj_cat_lut = torch.tensor(
                [True, False, True, True, False, False, False, False, True],
                dtype=torch.bool, device=device,
            )
        else:
            conj_cat_lut = torch.tensor(
                [True, False, True, True, False, False, True, True, True],
                dtype=torch.bool, device=device,
            )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = (
            float(args.anneal_min_dead)
            if float(args.anneal_min_dead) >= 0.0
            else (1.0 if anneal_min >= 0.999 else 0.25)
        )
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        member_specs = build_ensemble_member_specs(args)
        K_ens = len(member_specs)
        member_cal_lps = []
        member_val_lps = []
        cal_bytes_loc = 0.0
        val_bytes_loc = 0.0
        member_ckpt_entries = []
        member_summaries = []
        if rank == 0 and K_ens >= 2:
            print(f"[ensemble-plan] K={K_ens} specs={member_specs}", flush=True)

        for m_idx, m_spec in enumerate(member_specs):
            m_name = str(m_spec["name"])
            m_layers = int(m_spec["layers"])
            m_hidden = int(m_spec["hidden"])
            m_mlp_dim = int(m_spec["mlp_dim"])
            m_heads = int(m_spec["heads"])
            m_kv_heads = int(m_spec["kv_heads"])
            m_gate_groups = int(m_spec["gate_groups"])
            m_head_dim = int(m_spec["head_dim"])
            m_rope_dim = int(m_spec["rope_dim"])
            m_win_str = str(m_spec["window_schedule"])
            m_lr_mult = float(m_spec["lr_mult"])
            m_seed = int(m_spec["seed"])
            m_wall_frac = float(m_spec["wall_frac"])
            m_ep_off = int(m_spec["epoch_offset"])

            torch.manual_seed(m_seed)
            resampler = GoldenEpochResampler(
                p_inc, repo_ids, holdout_set, seed=m_seed + 777, twin_pkg=twin_pkg,
                force_one_per_repo=(not bool(args.fix_sampler_inversion)),
            )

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

            def pack_fn(T_stage: int, ep: int):
                cw = min(int(args.ctx_warmup), T_stage // 4)
                return pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    golden_part_tile=bool(args.golden_part_tile),
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=layer_windows,
                )

            epoch_cache = {}
            for (T_s, _, _) in stages:
                if (T_s, m_ep_off) not in epoch_cache:
                    epoch_cache[(T_s, m_ep_off)] = pack_fn(T_s, m_ep_off)

            # 6. Build Gen-10 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + IsoCTW + x0-Skip U-GAU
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
                gate_groups=m_gate_groups,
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
                mlp_x0_mode=int(args.mlp_x0_mode),
                mlp_x0_init=float(args.mlp_x0_init),
            )
            model = M.MHGAU(mcfg).to(device)
            model.reset_parameters(m_seed)
            surf_owners_4v = None
            if args.use_in_surface:
                model.surface_rows = surf_rows_all.clone()
                LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
            if args.use_surf_head:
                model.head_surface_rows = surf_rows_all.clone()
                LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)
                surf_owners_4v = LEX.to_owners_4v(model.head_surface_rows)
            _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

            if not args.smem_ce and device.type == "cuda":
                CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
            smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, m_hidden, device) if args.smem_ce else False

            if args.compile and device.type == "cuda":
                OZ.compile_optim_helpers()

            opt = OZ.ShardedSplitMuonH(
                model, rank=rank, world=world,
                horizon_b2=bool(args.horizon_b2),
                mom_warm_steps=200,
                emb_wd=float(args.emb_wd),
                head_row_eq=float(args.head_row_eq),
            )
            if args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()
            rope_cos, rope_sin = M.rope_tables(T_final, m_rope_dim, args.rope_theta, device)

            # Training-only Detached-Head `<tool_call>` TF-MTP-{2,3} with ZERO-COPY flat grad buffer!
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
                step_cur: int = 0, b2_override: float = -1.0,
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
                if int(args.zero_sys_after_step) > 0 and step_cur > int(args.zero_sys_after_step):
                    w_tot = torch.where(cat_tgt == 1, torch.zeros_like(w_tot), w_tot)
                a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * vf
                if H_big_gpu is not None and bool(args.ctx_ent_weight):
                    ent_start = float(args.ctx_ent_anneal_start)
                    if t_frac_cur <= ent_start:
                        ent_str = 1.0
                    else:
                        ent_str = max(0.0, 1.0 - (t_frac_cur - ent_start) / max(1e-6, 1.0 - ent_start))
                    if ent_str > 1e-4:
                        m_ent = GB.compute_prefix_entropy_mult(
                            ids, pos_ids, a_mask, H_big_gpu, H_tri_gpu, n_tri_gpu,
                            lo=float(args.ctx_ent_lo), hi=float(args.ctx_ent_hi),
                            ent_pow=float(args.ctx_ent_pow), strength=ent_str,
                        )
                        w_tot = w_tot * m_ent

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

                if float(args.neftune_eta) > 0.0 and model.training:
                    if t_frac_cur <= float(args.neftune_anneal_start):
                        neftune_cur = float(args.neftune_eta)
                    elif t_frac_cur >= float(args.neftune_anneal_end):
                        neftune_cur = 0.0
                    else:
                        neftune_cur = float(args.neftune_eta) * (float(args.neftune_anneal_end) - t_frac_cur) / max(
                            1e-6, float(args.neftune_anneal_end) - float(args.neftune_anneal_start)
                        )
                else:
                    neftune_cur = 0.0

                if use_direct_leaf:
                    h = model.hidden(
                        ids, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local,
                        bf16_layer_views=opt.bf16_layer_views,
                        w_ve_all_leaf=opt.w_ve_all_leaf,
                        neftune_eta=neftune_cur,
                    )
                else:
                    h = model.hidden(
                        ids, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local,
                        neftune_eta=neftune_cur,
                    )
                if float(args.head_drop) > 0.0 and model.training:
                    h = F.dropout(h, p=float(args.head_drop), training=True)
                if do_prof:
                    ev1.record()

                loss_main = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True, float(args.z_loss_coeff), None, surf_owners_4v,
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
                    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, b2_override=b2_override,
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
                        f"[prof_cuda_events m{m_idx} {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                        f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                        f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                        flush=True,
                    )
                if not use_direct_leaf:
                    opt.sync_fp32_to_model()
                return loss_main, st

            # 7. Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes (CPU `init_sd` saves ~1 GiB VRAM)
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
            for s_i, (T_s, B_s, _) in enumerate(stages):
                if device.type != "cuda" and s_i > 0:
                    break
                n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
                warm_tf = 0.05 if s_i < 2 else 0.80
                warm_loader = StageLoader(
                    toks, cats_mmap, T_s, B_s, rank, world, m_seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    start_ep=m_ep_off, start_frac=0.0,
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
            cur_bl = max(1, cur_B // world)
            base_bt = float(max(1, cur_T * cur_B))
            cur_batch_mult = 1.0
            loader = StageLoader(
                toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=m_ep_off, start_frac=0.0,
            )
            extra_root = os.path.join(args.data, "train", "extra")
            if not os.path.isdir(extra_root):
                extra_root = os.path.join(args.data, "extra")
            if (
                args.extra_mix_mode != "none"
                and float(args.extra_frac) > 0.0
                and os.path.isdir(extra_root)
            ):
                train_sess_path = os.path.join(args.data, "train", "sessions.jsonl.gz")
                if not os.path.isfile(train_sess_path):
                    train_sess_path = os.path.join(args.data, "sessions.jsonl.gz")
                extra_loader = ES.AsyncExtraStreamLoader(
                    extra_root=extra_root,
                    mix_mode=args.extra_mix_mode,
                    ctok=ctok,
                    tagger=tagger,
                    val_repo_keys=val_repo_keys_set,
                    T=cur_T,
                    B=cur_bl,
                    rank=rank,
                    world=world,
                    seed=m_seed + 5000,
                    ctx_warmup=min(1024, cur_T // 8),
                    num_threads=int(args.extra_threads),
                    queue_size=4,
                    train_res1_repos=train_res1_repos_set,
                    r2_keep=float(args.extra_r2_keep),
                    target_sys_block=target_sys_block,
                    target_has_think=bool(target_has_think),
                    train_sessions_path=train_sess_path,
                    member_idx=m_idx,
                    ensemble_k=K_ens,
                    repo_pps_cap=int(args.extra_repo_pps_cap),
                )
                if not extra_loader.active:
                    extra_loader.stop()
                    extra_loader = None
            first_batch = loader.next(device)

            if rank == 0:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                print(
                    f"[setup m{m_idx}/{K_ens} {m_name}] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                    f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                    f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                    f"L={m_layers} D={m_hidden} M={m_mlp_dim} lr_mult={m_lr_mult:.3f} ep_off={m_ep_off} x0={args.mlp_x0_mode} "
                    f"golden_tile={int(bool(args.golden_part_tile))} V={ctok.vocab_size} conj={conj_stats} "
                    f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"FA3=(glob={fa3_glob},win={fa3_win}) triton_trunk={M.TK._HAS_TRITON} "
                    f"smem_ce={smem_ok}(chunk={ce_chunk_eff},fp32_mm={ce_ws.use_mm_fp32_out},addmm={ce_ws.use_addmm_fp32_out}) "
                    f"extra={args.extra_mix_mode if extra_loader is not None else 'off'}"
                    f"(frac={args.extra_frac:.2f}->{args.extra_min_frac:.2f},ann={args.extra_anneal_start:.2f}..{args.extra_anneal_end:.2f},"
                    f"pps_cap={args.extra_repo_pps_cap},r2={args.extra_r2_keep:.2f},r1_repos={len(train_res1_repos_set)}) "
                    f"stages={[(t, b, e) for (t, b, e) in stages]} sel={sel_stats}",
                    flush=True,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            # Per-Member Post-Warmup Wall-Budget Controller (absorbs retok/compile/save variance across members)
            post_res_each = 0.0 if args.max_steps > 0 else float(args.post_reserve_s)
            rem_members = max(1, K_ens - m_idx)
            rem_wall_frac = sum(float(s["wall_frac"]) for s in member_specs[m_idx:])
            my_share = float(m_wall_frac) / max(1e-6, rem_wall_frac)
            mb_t = torch.zeros(3, dtype=torch.float32, device=device)
            if rank == 0:
                m_clk0 = float(clock.total())
                wall_so_far = time.perf_counter() - t_wall0
                raw_rem_clock = max(15.0, raw_budget_s - m_clk0 - rem_members * post_res_each)
                if args.target_train_wall > 0.0:
                    rem_wall_avail = max(15.0, float(args.target_train_wall) - wall_so_far - rem_members * post_res_each)
                    tot_rem_train = min(raw_rem_clock, rem_wall_avail)
                else:
                    tot_rem_train = raw_rem_clock
                m_budget_s = max(15.0, tot_rem_train * my_share)
                mb_t[0] = m_clk0
                mb_t[1] = m_budget_s
                mb_t[2] = wall_so_far
            if use_ddp:
                dist.broadcast(mb_t, src=0)
            member_clock_start = float(mb_t[0].item())
            budget_s = float(mb_t[1].item())
            wall_so_far_m = float(mb_t[2].item())
            if rank == 0:
                print(
                    f"[clock m{m_idx}/{K_ens} {m_name}] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                    f"wall_so_far={wall_so_far_m:.1f}s clk_start={member_clock_start:.1f}s share={my_share:.3f} member_budget={budget_s:.1f}s",
                    flush=True,
                )

            curve_step_targets = (
                sorted({int(x.strip()) for x in args.curve_steps.split(",") if x.strip() and int(x.strip()) > 0})
                if (bool(args.curve_probes) and args.curve_steps.strip() and len(val_indep_prepped) > 0)
                else []
            )
            curve_milestones = (
                [0.25, 0.50, 0.75]
                if (bool(args.curve_probes) and not curve_step_targets and len(val_indep_prepped) > 0)
                else []
            )
            curve_next_idx = 0
            curve_log = []

            # 8. Clocked Training Loop + Zero-Idle Extra Streaming + Strictly In-Clock Post-Trunk
            step = 0
            stage_steps = 0
            stage_target_steps = 0
            extra_steps = 0
            extra_credit = 0.0
            extra_stopped = False
            stage_start_s = 0.0
            total_tokens = 0
            stage_log = []
            ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
            elapsed_s = 0.0
            avg_dt = 0.08
            last_sync_step = 0
            last_sync_tot = 0.0
            dyn_cfg = {"enabled": False, "lr_head": 0.0}
            dyn_info = {"status": "disabled" if not args.dyn_eval else "pending"}
            head_fisher = None

            while True:
                step += 1
                stage_steps += 1
                total_tokens += cur_B * cur_T

                if args.max_steps > 0:
                    t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
                else:
                    est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                    t_frac_sched = min(1.0, est_tot / max(1.0, budget_s))

                if step == 1:
                    batch_cur = first_batch
                    first_batch = None
                    stage_target_steps += 1
                else:
                    use_extra_now = False
                    if extra_loader is not None and not extra_stopped:
                        p_ex = ES.extra_mix_prob(
                            t_frac_sched, float(args.extra_frac),
                            float(args.extra_anneal_start), float(args.extra_anneal_end),
                            float(args.extra_min_frac),
                        )
                        if p_ex <= 0.0 and t_frac_sched >= float(args.extra_anneal_end):
                            extra_loader.stop()
                            extra_stopped = True
                        elif p_ex > 0.0:
                            extra_credit = min(2.0, extra_credit + p_ex)
                            if extra_credit >= 1.0:
                                b_ex = extra_loader.try_next(device, cur_T, cur_bl)
                                if b_ex is not None:
                                    batch_cur = b_ex
                                    extra_credit -= 1.0
                                    extra_steps += 1
                                    use_extra_now = True
                    if not use_extra_now:
                        batch_cur = loader.next(device)
                        stage_target_steps += 1

                clock.start()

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
                    lr_shape=args.lr_shape,
                )
                ratio = lr_cur / max(1e-12, peak_lr)
                adam_lr_cur = peak_adam_lr * ratio
                b2_ovr = -1.0
                if float(args.cd_b2_max) > 0.0 and t_frac_sched >= float(args.cd_b2_start):
                    p_b2 = min(1.0, max(0.0, (t_frac_sched - float(args.cd_b2_start)) / max(1e-6, 1.0 - float(args.cd_b2_start))))
                    b2_ovr = 0.98 + (float(args.cd_b2_max) - 0.98) * p_b2

                prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
                loss, st = run_step(
                    batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                    step_cur=step, b2_override=b2_ovr,
                )

                # Zero-comm ZeRO-1 Shard-Local EDM2 Power-EMA (`pema_gamma > 0`) + Cooldown Sphere-BEMA
                if float(args.pema_gamma) > 0.0 and (smoke_mode or step == 1 or step % 2 == 0):
                    opt.update_pema(
                        t_frac_sched,
                        gamma=float(args.pema_gamma),
                        min_frac=float(args.pema_min_frac),
                    )
                if bool(args.use_swa) and t_frac_sched >= float(args.swa_start):
                    swa_int = 1 if smoke_mode else max(1, int(args.swa_every))
                    if (opt.swa_n == 0) or (step % swa_int == 0):
                        if bool(args.sphere_bema):
                            opt.update_swa_multi(
                                t_frac_sched,
                                med_frac=float(args.bema_med_frac),
                                short_frac=float(args.bema_short_frac),
                                anchor_frac=float(args.bema_anchor_frac),
                            )
                        else:
                            opt.update_swa()

                should_cal_now = False
                go = clock.stop()

                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (not go)
                    or should_cal_now
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (args.max_steps == 0 and elapsed_s >= max(0.0, budget_s - 24.0))
                )
                if near_boundary:
                    if rank == 0:
                        ctrl_t[0] = max(0.0, float(clock.total()) - member_clock_start)
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_tot = float(ctrl_t.item())
                    if step > last_sync_step and not should_cal_now:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot
                else:
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

                if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0_all = float(clock.total())
                    tot_r0 = max(0.0, tot_r0_all - member_clock_start)
                    stg_dt = max(1e-6, tot_r0 - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    m_pref = f"[m{m_idx}] " if K_ens >= 2 else ""
                    print(
                        f"{m_pref}step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={tot_r0:6.1f}s(tot={tot_r0_all:6.1f}s) step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                        f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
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
                do_curve_probe = False
                curve_tag = None
                if curve_step_targets:
                    if curve_next_idx < len(curve_step_targets) and step >= curve_step_targets[curve_next_idx]:
                        do_curve_probe = True
                        curve_tag = f"step_{curve_step_targets[curve_next_idx]}"
                elif near_boundary and curve_next_idx < len(curve_milestones) and t_frac_next >= curve_milestones[curve_next_idx]:
                    do_curve_probe = True
                    curve_tag = f"frac_{curve_milestones[curve_next_idx]:.2f}"
                if do_curve_probe:
                    if use_direct_leaf:
                        opt.sync_fp32_to_model()
                    model.eval()
                    b_vi = eval_prepped_bpb(model, ctok, val_indep_prepped, T_final, device, use_ddp)
                    b_tp = (
                        eval_prepped_bpb(model, ctok, tr_probe_prepped, T_final, device, use_ddp)
                        if len(train_probe_texts) > 0
                        else float("nan")
                    )
                    model.train()
                    pt = {
                        "member": int(m_idx),
                        "tag": curve_tag,
                        "step": int(step),
                        "tokens_M": round(total_tokens / 1e6, 2),
                        "raw_ep": round(total_tokens / float(raw_corpus_toks), 3),
                        "clock_s": round(elapsed_s, 2),
                        "val_indep_bpb": round(b_vi, 6),
                        "train_probe_bpb": round(b_tp, 6) if math.isfinite(b_tp) else None,
                        "mem_gap_bpb": round(b_vi - b_tp, 6) if math.isfinite(b_tp) else None,
                    }
                    curve_log.append(pt)
                    if rank == 0:
                        print(f"[curve m{m_idx}] {pt}", flush=True)
                    curve_next_idx += 1

                if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                    if args.max_steps == 0 and not near_boundary:
                        if rank == 0:
                            ctrl_t[0] = max(0.0, float(clock.total()) - member_clock_start)
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t.item())
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        t_frac_next = elapsed_s / max(1.0, budget_s)
                    if t_frac_next >= cur_end_frac:
                        ep_next, frac_next = loader.cursor_state(stage_target_steps)
                        if use_ddp:
                            ho_pkg = [int(ep_next), float(frac_next)]
                            dist.broadcast_object_list(ho_pkg, src=0)
                            ep_next, frac_next = int(ho_pkg[0]), float(ho_pkg[1])
                        stg_dt = max(1e-6, elapsed_s - stage_start_s)
                        stage_log.append({
                            "stage": cur_stage_idx + 1,
                            "T": cur_T,
                            "B": cur_B,
                            "steps": stage_steps,
                            "target_steps": stage_target_steps,
                            "end_s": round(elapsed_s, 2),
                            "step_s": round(stg_dt / max(1, stage_steps), 5),
                            "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                            "handoff": (int(ep_next), round(float(frac_next), 4)),
                        })
                        loader.stop()
                        cur_stage_idx += 1
                        cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                        cur_bl = max(1, cur_B // world)
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_target_steps = 0
                        stage_start_s = elapsed_s
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next,
                        )
                        if extra_loader is not None and not extra_stopped:
                            extra_loader.set_shape(cur_T, cur_bl)
                        if rank == 0:
                            print(
                                f"[stage-> {cur_stage_idx+1} m{m_idx}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                                flush=True,
                            )

            loader.stop()
            loader = None
            extra_stats = {
                "mode": args.extra_mix_mode if extra_loader is not None else "off",
                "extra_steps": int(extra_steps),
                "extra_frac_actual": round(extra_steps / float(max(1, step)), 4),
                "docs_encoded": int(extra_loader.docs_encoded) if extra_loader is not None else 0,
                "batches_produced": int(extra_loader.batches_produced) if extra_loader is not None else 0,
                "batches_served": int(extra_loader.batches_served) if extra_loader is not None else 0,
                "fallback_misses": int(extra_loader.fallback_misses) if extra_loader is not None else 0,
                "errors": int(extra_loader.errors) if extra_loader is not None else 0,
                **(extra_loader.tier_counts() if extra_loader is not None else {}),
            }
            if extra_loader is not None:
                extra_loader.stop()
                extra_loader = None
            if device.type == "cuda":
                torch.cuda.synchronize()

            del ce_ws
            if mtp_ws is not None:
                del mtp_ws
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Strictly IN-CLOCK post-trunk pipeline: SWA/BEMA/PEMA Gate -> DualSurface Fold -> Calibrate/Collect
            in_post_clock = False
            if not clock.init().done:
                clock.start()
                in_post_clock = True

            model.eval()
            row_nu_final = opt.sync_fp32_to_model()
            head_fisher = build_head_fisher_precond(
                row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
            )

            # A. Cooldown SWA / Multi-Horizon Frobenius-Sphere BEMA + EDM2 Power-EMA Gate on unseen Split A (`val_sel`)
            swa_info = {
                "enabled": bool(args.use_swa),
                "sphere_bema": bool(args.sphere_bema),
                "swa_n": int(opt.swa_n),
                "med_n": int(opt.bema_med_n),
                "short_n": int(opt.bema_short_n),
                "pema_n": int(opt.pema_n),
                "chosen": "final",
            }
            if (bool(args.use_swa) or opt.pema_n >= 2) and (opt.swa_n >= 2 or opt.pema_n >= 2) and len(cal_prepped) > 0:
                bpb_final = eval_prepped_bpb(model, ctok, cal_prepped, T_final, device, use_ddp)
                if bool(args.sphere_bema):
                    opt.ensure_final_adam_backup()
                    ref_muon_norms, ref_head_norm = opt.compute_final_sphere_norms()
                    final_adam = opt._final_adam_backup

                    def _blend_shard(terms):
                        P_out = {}
                        for k in opt.P_sh.keys():
                            acc = None
                            for w, Pd, _, _ in terms:
                                t = Pd[k] * float(w)
                                acc = t if acc is None else acc.add_(t)
                            P_out[k] = acc
                        h_out = None
                        for w, _, hd, _ in terms:
                            t = hd * float(w)
                            h_out = t if h_out is None else h_out.add_(t)
                        ad_out = []
                        for i in range(len(final_adam)):
                            acc = None
                            for w, _, _, al in terms:
                                t = al[i] * float(w)
                                acc = t if acc is None else acc.add_(t)
                            ad_out.append(acc)
                        return P_out, h_out, ad_out

                    cand_specs = []
                    if opt.swa_n >= 2 and opt.swa_P_sh is not None:
                        cand_specs.append(("wide", [(1.0, opt.swa_P_sh, opt.swa_head_sh, opt.swa_adam)], 0.0))
                        cand_specs.append(("wide_sph_a70", [(1.0, opt.swa_P_sh, opt.swa_head_sh, opt.swa_adam)], 0.70))
                        cand_specs.append(("wide_sph", [(1.0, opt.swa_P_sh, opt.swa_head_sh, opt.swa_adam)], 1.0))
                        cand_specs.append(("mix_fw70_sph", [(0.3, opt.P_sh, opt.head_sh, final_adam), (0.7, opt.swa_P_sh, opt.swa_head_sh, opt.swa_adam)], 1.0))
                    if opt.pema_n >= 2 and opt.pema_P_sh is not None:
                        cand_specs.append(("pema", [(1.0, opt.pema_P_sh, opt.pema_head_sh, opt.pema_adam)], 0.0))
                        cand_specs.append(("pema_sph_a70", [(1.0, opt.pema_P_sh, opt.pema_head_sh, opt.pema_adam)], 0.70))
                        cand_specs.append(("pema_sph", [(1.0, opt.pema_P_sh, opt.pema_head_sh, opt.pema_adam)], 1.0))
                        if opt.swa_n >= 2 and opt.swa_P_sh is not None:
                            cand_specs.append(("mix_pw50_sph", [(0.5, opt.pema_P_sh, opt.pema_head_sh, opt.pema_adam), (0.5, opt.swa_P_sh, opt.swa_head_sh, opt.swa_adam)], 1.0))
                    if opt.bema_med_n >= 2 and opt.bema_med_P_sh is not None:
                        cand_specs.append(("med_sph", [(1.0, opt.bema_med_P_sh, opt.bema_med_head_sh, opt.bema_med_adam)], 1.0))
                    if opt.bema_short_n >= 2 and opt.bema_short_P_sh is not None:
                        cand_specs.append(("short_sph", [(1.0, opt.bema_short_P_sh, opt.bema_short_head_sh, opt.bema_short_adam)], 1.0))
                        cand_specs.append(("mix_fs50_sph", [(0.5, opt.P_sh, opt.head_sh, final_adam), (0.5, opt.bema_short_P_sh, opt.bema_short_head_sh, opt.bema_short_adam)], 1.0))
                    if opt.bema_anc_P_sh is not None and opt.swa_n >= 2 and opt.swa_P_sh is not None:
                        cand_specs.append((
                            "bema_w_a15_sph",
                            [
                                (1.0, opt.swa_P_sh, opt.swa_head_sh, opt.swa_adam),
                                (0.15, opt.P_sh, opt.head_sh, final_adam),
                                (-0.15, opt.bema_anc_P_sh, opt.bema_anc_head_sh, opt.bema_anc_adam),
                            ],
                            1.0,
                        ))

                    cand_scores = {"final": round(bpb_final, 6)}
                    best_name = "final"
                    best_bpb = bpb_final
                    best_spec = None
                    for cname, terms, sph_alpha in cand_specs:
                        if len(terms) == 1 and abs(terms[0][0] - 1.0) < 1e-9:
                            _, Pd, hd, al = terms[0]
                            opt.sync_shard_combo_to_model(
                                Pd, hd, al, project_sphere=(sph_alpha > 0.0),
                                ref_muon_norms=ref_muon_norms, ref_head_norm=ref_head_norm,
                                sphere_alpha=sph_alpha,
                            )
                        else:
                            Pd, hd, al = _blend_shard(terms)
                            opt.sync_shard_combo_to_model(
                                Pd, hd, al, project_sphere=(sph_alpha > 0.0),
                                ref_muon_norms=ref_muon_norms, ref_head_norm=ref_head_norm,
                                sphere_alpha=sph_alpha,
                            )
                            del Pd, hd, al
                        bpb_c = eval_prepped_bpb(model, ctok, cal_prepped, T_final, device, use_ddp)
                        cand_scores[cname] = round(bpb_c, 6)
                        if math.isfinite(bpb_c) and bpb_c < best_bpb:
                            best_bpb = bpb_c
                            best_name = cname
                            best_spec = (terms, sph_alpha)

                    if best_spec is None:
                        opt.restore_final_to_model()
                    else:
                        terms, sph_alpha = best_spec
                        if len(terms) == 1 and abs(terms[0][0] - 1.0) < 1e-9:
                            _, Pd, hd, al = terms[0]
                            opt.sync_shard_combo_to_model(
                                Pd, hd, al, project_sphere=(sph_alpha > 0.0),
                                ref_muon_norms=ref_muon_norms, ref_head_norm=ref_head_norm,
                                sphere_alpha=sph_alpha,
                            )
                        else:
                            Pd, hd, al = _blend_shard(terms)
                            opt.sync_shard_combo_to_model(
                                Pd, hd, al, project_sphere=(sph_alpha > 0.0),
                                ref_muon_norms=ref_muon_norms, ref_head_norm=ref_head_norm,
                                sphere_alpha=sph_alpha,
                            )
                            del Pd, hd, al
                    swa_info.update({
                        "chosen": best_name,
                        "bpb_final": round(bpb_final, 6),
                        "bpb_best": round(best_bpb, 6),
                        "bpb_swa": cand_scores.get("wide", round(bpb_final, 6)),
                        "gain_bpb": round(bpb_final - best_bpb, 6),
                        "gain_vs_wide": round(cand_scores.get("wide", bpb_final) - best_bpb, 6),
                        "candidates": cand_scores,
                    })
                    if rank == 0:
                        print(f"[sphere-bema m{m_idx}] chosen={best_name} final={bpb_final:.6f} best={best_bpb:.6f} gain={bpb_final-best_bpb:+.6f} cands={cand_scores}", flush=True)
                elif opt.swa_n >= 2 and opt.swa_P_sh is not None:
                    opt.sync_swa_to_model()
                    bpb_swa = eval_prepped_bpb(model, ctok, cal_prepped, T_final, device, use_ddp)
                    use_swa_winner = math.isfinite(bpb_swa) and (bpb_swa < bpb_final)
                    if not use_swa_winner:
                        opt.restore_final_to_model()
                    swa_info.update({
                        "chosen": "swa" if use_swa_winner else "final",
                        "bpb_final": round(bpb_final, 6),
                        "bpb_swa": round(bpb_swa, 6),
                        "gain_bpb": round(bpb_final - bpb_swa, 6),
                    })
                    if rank == 0:
                        print(f"[swa-gate m{m_idx}] {swa_info}", flush=True)
            opt.clear_swa()
            # Bit-exact compile-away fold of DualSurface (`InSurface` + `SurfHead`) into static MHGAU weights (`0.000s` eval cost)
            if model.surface_rows is not None and model.surface_rows.numel() > 0:
                LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
                model.surface_rows = None
            if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
                LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
                model.head_surface_rows = None
            model._ws_dirty = True
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if K_ens == 1:
                # Single-model path: fold `1/tau*` + gap probe + causality gate + save `model.pt`
                temp_cal_info = {"enabled": bool(args.fold_head_temp), "applied": False, "scale": 1.0}
                if bool(args.fold_head_temp) and len(cal_prepped) > 0:
                    temp_cal_info = calibrate_and_fold_head_temp(
                        model, ctok, cal_prepped, T_final, device, use_ddp
                    )
                    if rank == 0:
                        print(f"[head-temp-cal] {temp_cal_info}", flush=True)

                gap_info = {"enabled": bool(args.gap_probe)}
                if bool(args.gap_probe) and len(val_indep_prepped) > 0:
                    bpb_val_indep = eval_prepped_bpb(model, ctok, val_indep_prepped, T_final, device, use_ddp)
                    gap_info["val_indep_bpb"] = round(bpb_val_indep, 6)
                    if len(tr_probe_prepped) > 0:
                        bpb_tr_probe = eval_prepped_bpb(model, ctok, tr_probe_prepped, T_final, device, use_ddp)
                        gap_info["train_probe_bpb"] = round(bpb_tr_probe, 6)
                        gap_info["mem_gap_bpb"] = round(bpb_val_indep - bpb_tr_probe, 6)
                    if rank == 0:
                        print(f"[gap-probe] {gap_info}", flush=True)

                if bool(args.dyn_eval) and len(cal_texts) > 0:
                    dyn_cfg, dyn_info = calibrate_dynamic_eval(
                        model, ctok, head_fisher, cal_texts,
                        seq_len=T_final, dyn_chunk=args.dyn_chunk,
                        device=device, rank=rank, world=world, use_ddp=use_ddp,
                        smoke_mode=smoke_mode,
                    )
                    if rank == 0:
                        print(f"[dyn-cal] {dyn_info}", flush=True)

                stack_cau = 0.0
                if rank == 0:
                    stack_cau = verify_stack_causality(
                        model, ctok, device, T_final, dyn_cfg, head_fisher, bonus=None
                    )
                    if not (math.isfinite(stack_cau) and stack_cau <= 1e-4):
                        print(f"[stack-causality] WARN diff={stack_cau:.3e}, disabling dyn_eval...", flush=True)
                        if dyn_cfg.get("enabled"):
                            dyn_cfg = {"enabled": False, "lr_head": 0.0}
                            dyn_info["status"] = f"rejected_causality:{stack_cau:.3e}"
                            stack_cau = verify_stack_causality(
                                model, ctok, device, T_final, dyn_cfg, head_fisher, bonus=None
                            )
                    print(
                        f"[stack-causality] final_max_diff={stack_cau:.3e} "
                        f"dyn={bool(dyn_cfg.get('enabled'))} pure_static=True",
                        flush=True,
                    )

                if in_post_clock:
                    clock.stop()

                t_train_done = float(clock.total()) if rank == 0 else elapsed_s

                save_err = [None]
                if rank == 0:
                    try:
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
                            "pure_static": True,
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
                                "swa_info": swa_info,
                                "temp_cal_info": temp_cal_info,
                                "gap_info": gap_info,
                                "curve_log": curve_log,
                                "gb_config": {
                                    "sub10_proxy": bool(args.sub10_proxy),
                                    "fix_sampler_inversion": bool(args.fix_sampler_inversion),
                                    "golden_part_tile": bool(args.golden_part_tile),
                                    "mlp_x0_mode": int(args.mlp_x0_mode),
                                    "pema_gamma": float(args.pema_gamma),
                                    "gb_preset": args.gb_preset,
                                    "lr_shape": args.lr_shape,
                                    "cd_b2_max": float(args.cd_b2_max),
                                    "cd_b2_start": float(args.cd_b2_start),
                                    "emb_wd": float(args.emb_wd),
                                    "head_drop": float(args.head_drop),
                                    "sphere_bema": bool(args.sphere_bema),
                                    "fold_head_temp": bool(args.fold_head_temp),
                                    "twin_rotate": bool(args.twin_rotate),
                                    "zero_sys_after_step": int(args.zero_sys_after_step),
                                    "anneal_min_dead": float(args.anneal_min_dead),
                                    "ctx_ent_weight": bool(args.ctx_ent_weight),
                                    "z_loss_coeff": float(args.z_loss_coeff),
                                    "neftune_eta": float(args.neftune_eta),
                                    "neftune_anneal_start": float(args.neftune_anneal_start),
                                    "neftune_anneal_end": float(args.neftune_anneal_end),
                                    "extra_mix_mode": args.extra_mix_mode,
                                    "extra_frac": float(args.extra_frac),
                                    "extra_anneal_start": float(args.extra_anneal_start),
                                    "extra_anneal_end": float(args.extra_anneal_end),
                                    "extra_min_frac": float(args.extra_min_frac),
                                    "extra_repo_pps_cap": int(args.extra_repo_pps_cap),
                                },
                                "extra_stats": extra_stats,
                                "dyn_calibration": dyn_info,
                                "stack_causal_max_diff": float(stack_cau),
                                "probe_counts": [int(x) for x in probe_counts.tolist()],
                            },
                        }
                        with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                            json.dump(cfg_out, f, indent=2)
                        print(
                            f"[done] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                            f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                            f"extra={extra_stats} stages={stage_log} swa={swa_info} temp_cal={temp_cal_info} cau={stack_cau:.3e}",
                            flush=True,
                        )
                    except Exception as exc:
                        traceback.print_exc()
                        save_err[0] = f"rank0_save_err: {exc}"
                if use_ddp:
                    dist.broadcast_object_list(save_err, src=0)
                if save_err[0] is not None:
                    raise RuntimeError(save_err[0])
            else:
                # K >= 2 Ensemble path: collect target log-probs across ENS_TEMP_SCALES on Split A & Split B (<1 MiB CPU RAM)
                lp_cal_m, cal_bytes_m = collect_prepped_target_logprobs(
                    model, ctok, cal_prepped, T_final, ENS_TEMP_SCALES, device
                )
                lp_val_m, val_bytes_m = collect_prepped_target_logprobs(
                    model, ctok, val_indep_prepped, T_final, ENS_TEMP_SCALES, device
                )
                member_cal_lps.append(lp_cal_m)
                member_val_lps.append(lp_val_m)
                cal_bytes_loc = cal_bytes_m
                val_bytes_loc = val_bytes_m

                m_gap_info = {"enabled": bool(args.gap_probe)}
                if bool(args.gap_probe) and len(tr_probe_prepped) > 0:
                    bpb_tr_m = eval_prepped_bpb(model, ctok, tr_probe_prepped, T_final, device, use_ddp)
                    m_gap_info["train_probe_bpb"] = round(bpb_tr_m, 6)

                if in_post_clock:
                    clock.stop()
                    in_post_clock = False

                m_clk_done = max(0.0, float(clock.total()) - member_clock_start) if rank == 0 else elapsed_s
                m_rel_ckpt = f"members/member_{m_idx}.pt"
                m_save_err = [None]
                if rank == 0:
                    try:
                        os.makedirs(os.path.join(args.out, "members"), exist_ok=True)
                        torch.save(model.state_dict(), os.path.join(args.out, m_rel_ckpt))
                        print(
                            f"[member-done m{m_idx}/{K_ens} {m_name}] steps={step} toks={total_tokens/1e9:.3f}B "
                            f"m_clock={m_clk_done:.2f}s tot_clock={float(clock.total()):.2f}s wall={time.perf_counter()-t_wall0:.1f}s "
                            f"swa={swa_info.get('chosen')}({swa_info.get('gain_bpb', 0.0):+.5f}) extra={extra_stats}",
                            flush=True,
                        )
                    except Exception as exc:
                        traceback.print_exc()
                        m_save_err[0] = f"member_{m_idx}_save_err: {exc}"
                if use_ddp:
                    dist.broadcast_object_list(m_save_err, src=0)
                if m_save_err[0] is not None:
                    raise RuntimeError(m_save_err[0])

                member_ckpt_entries.append({
                    "name": m_name,
                    "ckpt": m_rel_ckpt,
                    "model": mcfg,
                })
                member_summaries.append({
                    "member_idx": int(m_idx),
                    "name": m_name,
                    "steps": int(step),
                    "total_tokens": int(total_tokens),
                    "member_clock_s": round(m_clk_done, 3),
                    "stages": stage_log,
                    "swa_info": swa_info,
                    "gap_info": m_gap_info,
                    "curve_log": curve_log,
                    "extra_stats": extra_stats,
                })

                # Free all member GPU memory & Dynamo caches before constructing next member
                del model, opt, head_fisher, mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_params
                del rope_cos, rope_sin, epoch_cache
                torch._dynamo.reset()
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                if use_ddp:
                    dist.barrier()

        if K_ens >= 2:
            in_ens_clock = False
            if not clock.init().done:
                clock.start()
                in_ens_clock = True
            ens_cal_info = calibrate_ensemble_weights_and_temps(
                member_cal_lps, cal_bytes_loc, member_val_lps, val_bytes_loc,
                ENS_TEMP_SCALES, device, use_ddp,
            )
            if in_ens_clock:
                clock.stop()
            t_train_done = float(clock.total()) if rank == 0 else 0.0
            if rank == 0:
                print(f"[ensemble-cal] {ens_cal_info}", flush=True)

            save_err = [None]
            if rank == 0:
                try:
                    os.makedirs(args.out, exist_ok=True)
                    ctok.save(os.path.join(args.out, "custom_tok.json"))
                    ens_members_cfg = []
                    w_list = ens_cal_info.get("weights", [1.0 / K_ens] * K_ens)
                    s_list = ens_cal_info.get("inv_temps", [1.0] * K_ens)
                    for idx_e, ent in enumerate(member_ckpt_entries):
                        ens_members_cfg.append({
                            "name": ent["name"],
                            "ckpt": ent["ckpt"],
                            "weight": float(w_list[idx_e]),
                            "inv_temp": float(s_list[idx_e]),
                            "model": ent["model"],
                        })
                    tot_steps_all = sum(int(s["steps"]) for s in member_summaries)
                    tot_toks_all = sum(int(s["total_tokens"]) for s in member_summaries)
                    cfg_out = {
                        "model": member_ckpt_entries[0]["model"],
                        "ensemble": {
                            "seq_len": T_final,
                            "members": ens_members_cfg,
                        },
                        "tokenizer_path": tok_src_path,
                        "dyn_eval": {"enabled": False, "lr_head": 0.0},
                        "pure_static": True,
                        "train_summary": {
                            "ensemble_k": int(K_ens),
                            "steps": int(tot_steps_all),
                            "total_tokens": int(tot_toks_all),
                            "clock_s": round(t_train_done, 3),
                            "wall_s": round(time.perf_counter() - t_wall0, 2),
                            "ensemble_cal": ens_cal_info,
                            "members": member_summaries,
                            "selection": sel_stats,
                            "conj_stats": conj_stats,
                            "gb_config": {
                                "ensemble_k": int(K_ens),
                                "golden_part_tile": bool(args.golden_part_tile),
                                "mlp_x0_mode": int(args.mlp_x0_mode),
                                "pema_gamma": float(args.pema_gamma),
                                "fix_sampler_inversion": bool(args.fix_sampler_inversion),
                                "tier_a_frac": float(args.tier_a_frac),
                                "extra_mix_mode": args.extra_mix_mode,
                                "extra_frac": float(args.extra_frac),
                                "extra_repo_pps_cap": int(args.extra_repo_pps_cap),
                            },
                            "stack_causal_max_diff": 0.0,
                            "probe_counts": [int(x) for x in probe_counts.tolist()],
                        },
                    }
                    cfg_path = os.path.join(args.out, "config.json")
                    with open(cfg_path, "w", encoding="utf-8") as f:
                        json.dump(cfg_out, f, indent=2)

                    # End-to-end causality & statelessness verification on exact exported `M.load(args.out, device)`
                    stack_cau = verify_ensemble_causality(args.out, device, T_final)
                    cfg_out["train_summary"]["stack_causal_max_diff"] = float(stack_cau)
                    with open(cfg_path, "w", encoding="utf-8") as f:
                        json.dump(cfg_out, f, indent=2)
                    print(
                        f"[done-ensemble] K={K_ens} steps={tot_steps_all} toks={tot_toks_all/1e9:.3f}B "
                        f"clock={t_train_done:.2f}s wall={time.perf_counter()-t_wall0:.1f}s "
                        f"weights={w_list} inv_temps={s_list} cal={ens_cal_info} cau={stack_cau:.3e}",
                        flush=True,
                    )
                    if not (math.isfinite(stack_cau) and stack_cau <= 1e-4):
                        raise RuntimeError(f"ensemble causality gate failed: max_diff={stack_cau:.3e}")
                except Exception as exc:
                    traceback.print_exc()
                    save_err[0] = f"rank0_ens_save_err: {exc}"
            if use_ddp:
                dist.broadcast_object_list(save_err, src=0)
            if save_err[0] is not None:
                raise RuntimeError(save_err[0])

        _run_ok = True
    finally:
        if extra_loader is not None:
            extra_loader.stop()
        if loader is not None:
            loader.stop()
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
