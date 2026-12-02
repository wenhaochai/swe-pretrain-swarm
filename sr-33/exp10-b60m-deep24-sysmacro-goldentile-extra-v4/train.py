"""Pure-Static Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Inter-Layer Fused IsoCTW U-GAU
+ `IsoHomoCopyTikTok` + 396-CTA Branchless BF16 SMEM `HomoConj-CE` + Sync-Free `TF-MTP-{2,3}`
+ Zero-Padding 2-Bucket ZeRO-1 `ShardedSplitMuonH` + Horizon-b2 SDE Critical-Batch
+ Group B Extra-Data Runtime DSIR Curation + Power-EMA + Pure-Static Temperature Calibration.
"""
import os

# Compliance Fix #5: Per-rank isolated /tmp JIT caches BEFORE `import torch` / `triton` to avoid GPFS lock races
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_tag = os.environ.get("NANOTB_JIT_TAG", "main")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{_jit_tag}_r{_local_rank_env}"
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
import queue
import re
import shutil
import signal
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
import eval_utils as EU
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
    ap.add_argument("--lr_mult", type=float, default=0.90)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,8192,2048,-1,1024,2048,4096,8192,-1,1024,2048,4096,8192,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=16)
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
    # 3-Stage Native-32K Critical-Batch + SDE Step/Beta2 Scaling + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=-1)
    ap.add_argument("--stage1_end", type=float, default=0.20)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--lr_decay_shape", type=str, default="linear", choices=["linear", "1msqrt", "air"])
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD (pure fraction, zero split-fitted constants)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--golden_part_tile", type=int, default=0)
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--work_match_block", type=int, default=256)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--cd_res0_rel", type=float, default=-1.0)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--use_system_macros", type=int, default=0)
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
    # Multi-Epoch Regularization + SWA / Power-EMA + Shared-Tok Ensemble
    ap.add_argument("--emb_drop", type=float, default=0.03)
    ap.add_argument("--head_drop", type=float, default=0.03)
    ap.add_argument("--emb_wd", type=float, default=0.03)
    ap.add_argument("--swa_k", type=int, default=8)
    ap.add_argument("--swa_start", type=float, default=0.80)
    ap.add_argument("--pema_gammas", type=str, default="")
    ap.add_argument("--pema_start", type=float, default=0.10)
    ap.add_argument("--pema_origin", type=float, default=-1.0)
    ap.add_argument("--pema_n", type=int, default=36)
    ap.add_argument("--holdout_docs", type=int, default=96)
    ap.add_argument("--post_reserve_s", type=float, default=35.0)
    ap.add_argument("--ensemble", type=int, default=1)
    # Group B Data-Efficiency Interventions & Diagnostics (strictly static trunk; 1-component ablatable)
    ap.add_argument("--sub10", type=int, default=0)
    ap.add_argument("--data_subset_frac", type=float, default=1.0)
    ap.add_argument("--completep_alpha", type=float, default=0.0)
    ap.add_argument("--completep_base_layers", type=float, default=16.0)
    ap.add_argument("--aurora_iters", type=int, default=0)
    ap.add_argument("--aurora_min_aspect", type=float, default=2.1)
    ap.add_argument("--muon_geom", type=str, default="sphere", choices=["sphere", "radial_brake", "muon_sw", "fball_lri"])
    ap.add_argument("--muon_wd", type=float, default=0.0)
    ap.add_argument("--head_wd", type=float, default=0.0)
    ap.add_argument("--radial_brake_alpha", type=float, default=0.5)
    ap.add_argument("--fball_final_scale", type=float, default=0.85)
    ap.add_argument("--head_fball_scale", type=float, default=1.0)
    ap.add_argument("--emb_wd_swa_anneal", type=int, default=0)
    ap.add_argument("--adamc", type=int, default=0)
    ap.add_argument("--mtp_adamc", type=int, default=0)
    ap.add_argument("--multipass_full_win", type=int, default=0)
    ap.add_argument("--ctx_homo_conj", type=int, default=0)
    ap.add_argument("--unbiased_mtp", type=int, default=0)
    ap.add_argument("--mask_empty_args", type=int, default=0)
    ap.add_argument("--bpe_drop_p", type=float, default=0.0)
    ap.add_argument("--bpe_drop_end", type=float, default=0.70)
    ap.add_argument("--bpe_drop_mode", type=str, default="noncopy", choices=["noncopy", "ctx_only"])
    ap.add_argument("--conf_beta", type=float, default=0.0)
    ap.add_argument("--conf_beta_end", type=float, default=0.85)
    ap.add_argument("--conf_copy_safe", type=int, default=1)
    ap.add_argument("--use_surface_emb", type=int, default=0)
    ap.add_argument("--use_surf_head", type=int, default=0)
    ap.add_argument("--head_row_eq", type=float, default=0.0)
    ap.add_argument("--temp_cal", type=int, default=0)
    ap.add_argument("--cal_temp", type=int, default=1)
    ap.add_argument("--m1_completep_alpha", type=float, default=-1.0)
    ap.add_argument("--log_seen_gap", type=int, default=1)
    ap.add_argument("--probe_tokens_b", type=str, default="0.25,0.50,0.75,1.00")
    ap.add_argument("--val_probe_docs", type=int, default=48)
    ap.add_argument("--shared_prep_dir", type=str, default="")
    ap.add_argument("--prep_only", type=int, default=0)
    # Zero-Idle Async /data/train/extra/ Curated Streamer & WSD Cooldown Annealing
    ap.add_argument(
        "--extra_mode", type=str, default="off",
        choices=["off", "tier0_only", "curated_anneal", "naive"],
    )
    ap.add_argument("--extra_root", type=str, default="")
    ap.add_argument("--extra_tier0_subsets", type=str, default="auto")
    ap.add_argument("--extra_tier1_subsets", type=str, default="auto")
    ap.add_argument("--extra_body_p", type=float, default=0.62)
    ap.add_argument("--extra_t0_share", type=float, default=0.55)
    ap.add_argument("--extra_anneal_start", type=float, default=0.72)
    ap.add_argument("--extra_zero_frac", type=float, default=0.78)
    ap.add_argument("--extra_cd_t0_start", type=float, default=-1.0)
    ap.add_argument("--extra_cd_t0_end", type=float, default=0.0)
    ap.add_argument("--extra_cd_t1_end", type=float, default=0.0)
    ap.add_argument("--extra_ctx_warmup", type=int, default=2048)
    ap.add_argument("--extra_mask_empty_args", type=int, default=1)
    ap.add_argument("--extra_max_toks_t0_b", type=float, default=1.35)
    ap.add_argument("--extra_max_toks_t1_b", type=float, default=3.50)
    ap.add_argument("--extra_max_gb", type=float, default=16.0)
    ap.add_argument("--extra_shard_toks_m", type=float, default=18.0)
    ap.add_argument("--extra_threads", type=int, default=8)
    ap.add_argument("--extra_norm_v3", type=int, default=0)
    ap.add_argument("--extra_r01_gate", type=int, default=0)
    ap.add_argument("--extra_r2_keep", type=float, default=1.0)
    ap.add_argument("--extra_excl_nonsub10", type=int, default=0)
    ap.add_argument("--m1_layers", type=int, default=16)
    ap.add_argument("--m1_hidden", type=int, default=0)
    ap.add_argument("--m1_mlp_dim", type=int, default=3072)
    ap.add_argument("--m1_heads", type=int, default=0)
    ap.add_argument("--m1_kv_heads", type=int, default=0)
    ap.add_argument("--m1_head_dim", type=int, default=0)
    ap.add_argument("--m1_window_schedule", type=str, default="1024,4096,-1,2048,8192,-1")
    ap.add_argument("--m1_seed_delta", type=int, default=1337)
    ap.add_argument("--m1_frac", type=float, default=0.48)
    ap.add_argument("--m1_lr_mult", type=float, default=0.0)
    ap.add_argument("--target_train_wall", type=float, default=6850.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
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
        with pa.input_stream(file_path, compression="gzip") as s:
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


_RE_WS_SLUG = re.compile(r"/workspace/([A-Za-z0-9_.\-]+)")


def _extract_exact_repo_key_marin(src_toks, src_offs, src_dec, doc_idx: int) -> str:
    """Extracts exact OpenHands `repo_key` (`<owner>_<repo>`, lowercased) from random-access `tokens.bin` without gzip I/O (@sr-17 #ae0513e)."""
    slo, shi = int(src_offs[doc_idx, 0]), int(src_offs[doc_idx, 1])
    if shi <= slo:
        return ""
    eot = getattr(src_dec, "eot_id", None)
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
    for a, b in spans:
        if b <= a:
            continue
        txt = src_dec.decode_body(src_toks, a, b)[0]
        for m in _RE_WS_SLUG.finditer(txt):
            slug = m.group(1)
            if "__" in slug:
                parts = slug.split("__")
                if len(parts) >= 2 and parts[0] and parts[1]:
                    return f"{parts[0]}_{parts[1]}".lower()
    return ""


def scan_sub10_fast(src_toks, src_offs, src_dec, rank: int, world: int, use_ddp: bool):
    """DDP + thread-parallel `tokens.bin` repo_key scan (~1.5s on 8 ranks, exact 48,035/48,035 parity on /data/train, zero fork)."""
    t0 = time.perf_counter()
    n = len(src_offs)
    r_lo = (n * rank) // max(1, world)
    r_hi = (n * (rank + 1)) // max(1, world)
    n_local = r_hi - r_lo
    nw = min(4, max(1, n_local // 64))

    def _chunk(bounds):
        lo, hi = bounds
        return [_extract_exact_repo_key_marin(src_toks, src_offs, src_dec, i) for i in range(lo, hi)]

    if nw > 1:
        b = np.linspace(r_lo, r_hi, nw + 1, dtype=np.int64)
        tasks = [(int(b[k]), int(b[k + 1])) for k in range(nw)]
        with ThreadPoolExecutor(max_workers=nw) as ex:
            local_rks = [rk for part in ex.map(_chunk, tasks) for rk in part]
    else:
        local_rks = _chunk((r_lo, r_hi))

    if use_ddp and world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local_rks)
        all_rks = [rk for part in gathered for rk in part]
    else:
        all_rks = local_rks

    sub10_idx = np.asarray(
        [i for i, rk in enumerate(all_rks) if rk and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")],
        dtype=np.int64,
    )
    return sub10_idx, all_rks, time.perf_counter() - t0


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
        self._pa_table = None
        try:
            import pyarrow as pa
            from itertools import accumulate
            pa_offs = np.fromiter(accumulate(map(len, pb), initial=0), dtype=np.int64)
            self._pa_table = pa.Array.from_buffers(
                pa.large_binary(),
                len(pb),
                [None, pa.py_buffer(pa_offs), pa.py_buffer(b"".join(pb))],
            )
        except Exception:
            self._pa_table = None

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        if self._pa_table is not None:
            try:
                import pyarrow as pa
                import pyarrow.compute as pc
                idx = np.ascontiguousarray(toks[lo:hi], dtype=np.uint32)
                keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
                values = pc.take(self._pa_table, keys, boundscheck=True)
                _, offsets, data = values.buffers()
                end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
                if data is None or end <= 0:
                    return "", has_bos, has_eos
                return str(memoryview(data)[:end], "utf-8", "replace"), has_bos, has_eos
            except Exception:
                pass
        pb = self.pb
        raw_b = b"".join(map(pb.__getitem__, toks[lo:hi].tolist()))
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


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
    use_system_macros: bool = False,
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

    # Runtime §1.2-compliant SystemBodyMacro discovery strictly between special-token system delimiters (0 hardcoded text)
    sys_bodies_list = []
    sys_probe_samples = []
    if use_system_macros:
        sys_counts = collections.Counter()
        n_probed = 0
        sys_wrappers = (
            ("<|start_header_id|>system<|end_header_id|>", "<|eot_id|>"),
            ("<|im_start|>system", "<|im_end|>"),
        )
        for idx in cand_idxs[: min(128, len(cand_idxs))]:
            slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            if shi - slo <= 8:
                continue
            sh_s, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 4096))
            if not sh_s:
                continue
            n_probed += 1
            if len(sys_probe_samples) < 4:
                sys_probe_samples.append(sh_s)
            for op, cl in sys_wrappers:
                p0 = sh_s.find(op)
                if 0 <= p0 <= 64:
                    b0 = p0 + len(op)
                    p1 = sh_s.find(cl, b0)
                    if p1 > b0:
                        b_str = sh_s[b0:p1]
                        b_len = len(b_str.encode("utf-8"))
                        if 256 <= b_len <= 32768:
                            sys_counts[b_str] += 1
                    break
        min_hits = max(4, int(0.05 * max(1, n_probed)))
        for b_str, cnt in sys_counts.most_common(4):
            if cnt >= min_hits:
                sys_bodies_list.append(b_str)
        if sys_bodies_list:
            print(
                f"[sys_macros] discovered {len(sys_bodies_list)} lossless system body macro(s) from {n_probed} docs: "
                f"byte_lens={[len(x.encode('utf-8')) for x in sys_bodies_list]}",
                flush=True,
            )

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

    sys_body_map = {}
    for b_str in sys_bodies_list:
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
        system_bodies=sys_body_map if sys_body_map else None,
    )

    for s in (sys_probe_samples + texts[:min(8, len(texts))]):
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


def _encode_array_one(ctok, text: str):
    return ctok.encode_to_numpy(text)


def _encode_array_batch(ctok, texts, num_threads: int):
    if len(texts) == 0:
        return []
    enc_np = getattr(getattr(ctok, "_enc", None), "encode_to_numpy", None)
    if enc_np is None and not getattr(ctok, "system_bodies", None):
        return ctok.encode_batch(texts, num_threads=num_threads)
    from functools import partial
    with ThreadPoolExecutor(max_workers=max(1, int(num_threads))) as pool:
        return list(pool.map(partial(_encode_array_one, ctok), texts))


def retokenize_corpus_parallel(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    ctok: M.CopyTikTok,
    args,
    rank: int,
    world: int,
    use_ddp: bool,
    forced_tmp_dir: str = "",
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
                _encode_array_batch(ctok, cal_texts, num_threads=threads_per_rank)
                tc = max(1e-3, time.perf_counter() - tc0)
                cal_mb_s = (cal_bytes / 1e6) / tc
                est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
                est_wall_s = est_total_mb / max(0.5, cal_mb_s * world * 0.85)
                if est_wall_s <= args.retok_max_s:
                    n_use = n_total
                else:
                    frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
                    n_use = min(n_total, max(1, int(round(n_total * frac))))
            est_src_toks = int((src_offs[:, 1] - src_offs[:, 0]).sum()) if n_total else 0
            est_u16_bytes = int(est_src_toks * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
            if forced_tmp_dir:
                os.makedirs(forced_tmp_dir, exist_ok=True)
                tmp_dir = forced_tmp_dir
            else:
                tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
            meta = [tmp_dir, int(n_use), float(cal_mb_s), None]
        except BaseException as exc:
            traceback.print_exc()
            meta = [None, 0, 0.0, f"{type(exc).__name__}: {exc}"]
    else:
        meta = [None, 0, 0.0, None]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[3] is not None:
        raise RuntimeError(f"rank-0 retokenize setup failed: {meta[3]}")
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
            enc_list = _encode_array_batch(ctok, texts, num_threads=threads_per_rank)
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

    def tag_session_slice(
        self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, mask_empty_args: bool = None
    ) -> np.ndarray:
        if mask_empty_args is None:
            mask_empty_args = self.mask_empty_args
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
                    arg_spans = []
                    empty_arg_spans = []
                    for m in ARGS_B.finditer(b_raw, pos):
                        if mask_empty_args and m.group(1).strip() == b"{}":
                            empty_arg_spans.append((m.start(1), m.end(1)))
                        else:
                            arg_spans.append((m.start(1), m.end(1)))
                    is_sc = valid_tok & (last_b >= pos)
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                        body_cat[is_tc] = 5
                    if empty_arg_spans:
                        es_arr = np.array([x[0] for x in empty_arg_spans], dtype=np.int64)
                        ee_arr = np.array([x[1] for x in empty_arg_spans], dtype=np.int64)
                        je = np.searchsorted(es_arr, last_b, side="right") - 1
                        is_ea = is_sc & (je >= 0) & (last_b < ee_arr[np.clip(je, 0, None)])
                        body_cat[is_ea] = 9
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
    """10-category corpus probe (`0s` overhead via pre-tagged `cats_mmap`) with dataset-agnostic fallback."""
    n_probe = min(len(offs), 64)
    counts = np.zeros(10, dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            counts += np.bincount(cats_mmap[slo:shi], minlength=10)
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
    """Picks up to `k_holdout` strictly unseen-repo sessions from `--data/train` with zero sibling-repo leakage.

    When `meta` repo keys are available, selects length-eligible `rc == 1` singleton repos first; if fewer than
    `k_holdout` exist (e.g. small subsets), adds whole `rc == 2` repos (all sessions of each chosen repo held out
    together) and NEVER falls through to `rc > 2` multi-session repos (avoiding seen-repo leakage into `val_sub`).
    """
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
        _, repos, _ = meta
        by_repo = collections.defaultdict(list)
        for i in range(n):
            if repos[i]:
                by_repo[repos[i]].append(i)
        if by_repo:
            rc1 = [idxs[0] for idxs in by_repo.values() if len(idxs) == 1 and min_l <= lens[idxs[0]] <= max_l]
            rng.shuffle(rc1)
            chosen = list(rc1[:k_holdout])
            if len(chosen) < k_holdout:
                rc2_groups = [
                    idxs for idxs in by_repo.values()
                    if len(idxs) == 2 and all(min_l <= lens[j] <= max_l for j in idxs)
                ]
                rng.shuffle(rc2_groups)
                for grp in rc2_groups:
                    if len(chosen) + len(grp) <= k_holdout:
                        chosen.extend(grp)
                    if len(chosen) >= k_holdout:
                        break
            if chosen:
                return sorted(int(x) for x in chosen)

    pc = collections.Counter(int(x) for x in prompt_hashes)
    singletons = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l]
    if len(singletons) < k_holdout:
        s_set = set(singletons)
        singletons.extend(i for i in range(n) if lens[i] >= min_l and i not in s_set)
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
    data_subset_frac: float = 1.0,
    subset_seed: int = 4242,
):
    """Within-Repo Token-Weighted Normalized Adaptive Selection, excluding `holdout_set` (with optional DataDecide repo-stratified subset)."""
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

    # Optional DataDecide (Magnusson et al., 2025) repo-stratified subset for 15m multi-epoch proxy screens
    is_sub_excl = np.zeros(N, dtype=bool)
    sub_frac = float(data_subset_frac)
    if 0.0 < sub_frac < 0.999:
        rng_sub = np.random.default_rng(int(subset_seed))
        if use_repo and n_repos >= 4:
            r_toks_raw = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
            active_r = [r for r in range(n_repos) if r_toks_raw[r] > 0.0]
            active_r.sort(key=lambda r: (-r_toks_raw[r], r))
            keep_repos = set()
            # Stratified quantile bins of 20 repos so top/mid/tail repo distribution matches 100% corpus
            for blk_i in range(0, len(active_r), 20):
                blk = list(active_r[blk_i : blk_i + 20])
                rng_sub.shuffle(blk)
                k_keep = max(1, int(round(len(blk) * sub_frac)))
                keep_repos.update(blk[:k_keep])
            for i in range(N):
                if (not is_hold[i]) and (int(repo_ids[i]) not in keep_repos):
                    is_sub_excl[i] = True
        else:
            cand = np.flatnonzero(~is_hold)
            k_keep = max(1, int(round(len(cand) * sub_frac)))
            keep_idx = set(int(x) for x in rng_sub.choice(cand, size=k_keep, replace=False))
            for i in cand:
                if int(i) not in keep_idx:
                    is_sub_excl[int(i)] = True
    is_excl = is_hold | is_sub_excl
    eff_L_train = np.where(is_excl, 0.0, eff_L)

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
    q_raw[is_excl] = 0.0

    # Unbiased quality weighting: do NOT divide by per-repo mean_q (which cancelled res0_rel on pure-res0 repos; @sr-39 #a9cebe1)
    score = repo_w[repo_ids] * q_raw
    score[is_excl] = 0.0

    tot_eff = float(eff_L_train.sum())
    if (not use_repo) and (not use_res) and (not use_inst):
        p_inc = np.where(is_excl, 0.0, 1.0).astype(np.float32)
    else:
        target_t = float(tier_a_frac) * tot_eff
        if target_t >= 0.995 * tot_eff:
            p_inc = np.where(is_excl, 0.0, 1.0).astype(np.float32)
        else:
            lo, hi = 0.0, 200.0
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(1.0, mid * score) * eff_L_train)) < target_t:
                    lo = mid
                else:
                    hi = mid
            p_inc = np.minimum(1.0, 0.5 * (lo + hi) * score).astype(np.float32)
            p_inc[is_excl] = 0.0

    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "n_sub_excl": int(is_sub_excl.sum()),
        "data_subset_frac": round(sub_frac, 4),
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
            u0 = float(rng.random())
            # Exact systematic PPS: only force inclusion when p_inc >= 1.0 (fixes singleton res=0 100% leak; @sr-39 #a9cebe1)
            pps_grp = []
            for idx in grp:
                if float(p_inc[idx]) >= 0.999999:
                    always_list.append(idx)
                else:
                    pps_grp.append(idx)
            if pps_grp:
                r_idxs = np.asarray(pps_grp, dtype=np.int64)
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
    """Packs `<=T` sessions intact and `>T` sessions via 1-Window Rotating Eval-Aligned FFD (`L=T, S=T//2`)."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    full_bins = []
    short_segs = []
    long_pref_unused = []
    long_pref_all = []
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
            if golden_part_tile:
                q_key = ((hv * 2654435761) + int(epoch) * 1640531527) & 0xFFFFFFFF
                cand = (q_key, s_idx, slo, shi)
                if w > 0:
                    long_pref_unused.append(cand)
                else:
                    long_pref_all.append(cand)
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

    if golden_part_tile and heap:
        cands = long_pref_unused if long_pref_unused else long_pref_all
        if cands:
            cands.sort()
            gaps = sorted(((T - used, b_idx) for (used, b_idx) in heap if (T - used) >= 2048), reverse=True)
            n_c = len(cands)
            for g_i, (rem, b_idx) in enumerate(gaps):
                _, p_idx, p_lo, p_hi = cands[g_i % n_c]
                take = min(rem, p_hi - p_lo)
                if take >= 2048:
                    packed_bins[b_idx].append((p_idx, p_lo, p_lo + take, 0))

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


def assemble_and_tag_bin_fast(toks: np.ndarray, cats_mmap: np.ndarray, segs, T: int, bos_id: int, eos_id: int):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` (`100%` bit-exact to `assemble_and_tag_bin`)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    n_segs = len(segs)
    for seg_i, (s_idx, a_lo, a_hi, sf) in enumerate(segs):
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]
        elif sf < L:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = 6
        pos += L
        if seg_i + 1 < n_segs and L > 0 and ids[pos - 1] != eos_id:
            ids[pos - 1] = eos_id
            cats[pos - 1] = 0
            elig_tgt[pos - 1] = False
    _pad_tail_2048(ids, pos, T, eos_id)
    return ids, cats, elig_tgt


def build_bpe_split_lut(ctok) -> tuple:
    """Build exact deterministic O(1) BPE parent-split LUTs `(left_lut, right_lut)` from `ctok.mergeable_ranks`.

    Guarantees `ctok.pb[left] + ctok.pb[right] == ctok.pb[tid]` for every splittable token,
    and sets `-1` for all single-byte tokens and special tokens.
    """
    V = int(ctok.vocab_size)
    left_lut = np.full(V, -1, dtype=np.int32)
    right_lut = np.full(V, -1, dtype=np.int32)
    ranks = getattr(ctok, "mergeable_ranks", None)
    if not ranks:
        return left_lut, right_lut, 0
    special_ids = set(int(v) for v in getattr(ctok, "special_tokens", {}).values())
    special_ids.add(int(ctok.bos_id))
    special_ids.add(int(ctok.eos_id))
    n_split = 0
    for b_seq, tid in ranks.items():
        tid = int(tid)
        if tid in special_ids or tid < 0 or tid >= V:
            continue
        blen = len(b_seq)
        if blen < 2:
            continue
        best_pair = None
        best_key = (1 << 30, 1 << 30)
        for k in range(1, blen):
            r_l = ranks.get(b_seq[:k])
            if r_l is None or r_l >= tid:
                continue
            r_r = ranks.get(b_seq[k:])
            if r_r is None or r_r >= tid:
                continue
            key = (max(r_l, r_r), min(r_l, r_r))
            if key < best_key:
                best_key = key
                best_pair = (int(r_l), int(r_r))
        if best_pair is not None:
            left_lut[tid] = best_pair[0]
            right_lut[tid] = best_pair[1]
            n_split += 1
    return left_lut, right_lut, n_split


def apply_bpe_dropout_1d(
    ids: np.ndarray,
    cats: np.ndarray,
    elig: np.ndarray,
    left_lut: np.ndarray,
    right_lut: np.ndarray,
    safe_cat_lut: np.ndarray,
    p: float,
    rng: np.random.Generator,
    eos_id: int,
):
    """Vectorized O(T) copy-safe byte-lossless BPE-dropout (Kudo 2018; Su 2023/2026)."""
    if p <= 0.0:
        return ids, cats, elig
    T = len(ids)
    can_split = (left_lut[ids] >= 0) & safe_cat_lut[cats]
    if not bool(can_split.any()):
        return ids, cats, elig
    do_split = can_split & (rng.random(T) < p)
    if not bool(do_split.any()):
        return ids, cats, elig

    out_len = 1 + do_split.astype(np.int64)
    dst = np.empty(T, dtype=np.int64)
    dst[0] = 0
    if T > 1:
        np.cumsum(out_len[:-1], out=dst[1:])
    fit = (dst + out_len) <= T
    idx_keep = np.flatnonzero(fit)
    d_keep = dst[idx_keep]
    s_mask = do_split[idx_keep]

    out_ids = np.full(T, eos_id, dtype=np.int64)
    out_cats = np.zeros(T, dtype=np.uint8)
    out_elig = np.zeros(T, dtype=bool)

    ns_i = idx_keep[~s_mask]
    ns_d = d_keep[~s_mask]
    out_ids[ns_d] = ids[ns_i]
    out_cats[ns_d] = cats[ns_i]
    out_elig[ns_d] = elig[ns_i]

    sp_i = idx_keep[s_mask]
    sp_d = d_keep[s_mask]
    if len(sp_i) > 0:
        sp_toks = ids[sp_i]
        out_ids[sp_d] = left_lut[sp_toks]
        out_ids[sp_d + 1] = right_lut[sp_toks]
        out_cats[sp_d] = cats[sp_i]
        out_cats[sp_d + 1] = cats[sp_i]
        out_elig[sp_d] = elig[sp_i]
        out_elig[sp_d + 1] = elig[sp_i]
    return out_ids, out_cats, out_elig


def build_dense_targets(ids_2d: np.ndarray, cats_2d: np.ndarray, elig_tgt_2d: np.ndarray, eos_id: int):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    elig_pred = np.roll(elig_tgt_2d, -1, axis=1)
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (~elig_pred)
    boundary[:, -1] = True
    valid = ~boundary
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid.reshape(-1)


class ExtraShardPool:
    """Thread-safe zero-stall read-only mmap pool for background-tokenized `/data/train/extra/` shards.

    Supports Tier-0 (`extra/a`: 100% same-agent <think> resolved) and Tier-1 (`extra/{b4,b1,b3}`:
    same-harness <think> resolved=1) with WSD cooldown annealing back to Tier-0 + primary `/data/train`.
    Each DDP rank draws strictly from its disjoint doc stripe (`doc_i % world == rank`) so no two GPUs
    ever train on the same extra session simultaneously.
    """

    def __init__(
        self,
        mode: str,
        rank: int,
        world: int,
        seed: int,
        body_p: float = 0.62,
        t0_share: float = 0.55,
        anneal_start: float = 0.72,
        zero_frac: float = 0.78,
        cd_t0_start: float = -1.0,
        cd_t0_end: float = 0.0,
        cd_t1_end: float = 0.0,
        ctx_warmup: int = 2048,
    ):
        self.mode = str(mode)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.body_p = max(0.0, min(0.95, float(body_p)))
        self.t0_share = max(0.0, min(1.0, float(t0_share)))
        self.anneal_start = max(0.10, min(0.99, float(anneal_start)))
        self.zero_frac = max(self.anneal_start + 0.01, min(1.0, float(zero_frac)))
        self.cd_t0_start = float(cd_t0_start)
        self.cd_t0_end = max(0.0, min(0.95, float(cd_t0_end)))
        self.cd_t1_end = max(0.0, min(0.95, float(cd_t1_end)))
        self.ctx_warmup = int(ctx_warmup)

        self._lock = threading.Lock()
        self._seen_keys = set()
        self._shards = {0: [], 1: []}
        self._cur = {0: [0, 0, 0], 1: [0, 0, 0]}  # [shard_pos, doc_pos, pass_idx]
        self._t_frac = 0.0
        self.tot_toks_ready = {0: 0, 1: 0}
        self.tot_docs_ready = {0: 0, 1: 0}
        self.bins_drawn = {0: 0, 1: 0}
        self.toks_drawn = {0: 0, 1: 0}

    def set_t_frac(self, t_frac: float):
        self._t_frac = max(0.0, min(1.0, float(t_frac)))

    def add_shards(self, metas: list) -> int:
        added = 0
        for m in metas:
            if not isinstance(m, dict):
                continue
            key = str(m.get("prefix", ""))
            if not key or key in self._seen_keys:
                continue
            tier = int(m.get("tier", 0))
            if tier not in (0, 1):
                continue
            tok_p = m.get("tok_path", "")
            cat_p = m.get("cat_path", "")
            off_p = m.get("off_path", "")
            n_toks = int(m.get("n_toks", 0))
            if n_toks <= 0 or (not os.path.isfile(tok_p)) or (not os.path.isfile(cat_p)) or (not os.path.isfile(off_p)):
                continue
            try:
                toks_mm = np.memmap(tok_p, dtype=np.uint16, mode="r", shape=(n_toks,))
                cats_mm = np.memmap(cat_p, dtype=np.uint8, mode="r", shape=(n_toks,))
                offs = np.load(off_p)
                n_docs = len(offs)
                if n_docs <= 0:
                    continue
                my_docs = np.arange(self.rank, n_docs, self.world, dtype=np.int64)
                if len(my_docs) == 0:
                    my_docs = np.arange(n_docs, dtype=np.int64)
                rng_s = np.random.default_rng((self.seed, tier, int(m.get("shard_idx", 0)), self.rank))
                rng_s.shuffle(my_docs)
                entry = {
                    "toks": toks_mm,
                    "cats": cats_mm,
                    "offs": offs,
                    "my_docs": my_docs,
                    "n_toks": n_toks,
                    "n_docs": n_docs,
                    "subsets": m.get("subsets", []),
                }
                with self._lock:
                    self._seen_keys.add(key)
                    self._shards[tier].append(entry)
                    self.tot_toks_ready[tier] += n_toks
                    self.tot_docs_ready[tier] += n_docs
                added += 1
            except Exception:
                continue
        return added

    def current_probs(self):
        """Return `(p_t0, p_t1)` active probabilities given ready shards and WSD schedule `t_frac`."""
        if self.mode == "off":
            return 0.0, 0.0
        with self._lock:
            has0 = len(self._shards[0]) > 0
            has1 = len(self._shards[1]) > 0
        if (not has0) and (not has1):
            return 0.0, 0.0

        tf = self._t_frac
        if self.mode == "naive":
            # Flat unannealed mixture replicating Measurement 1/2
            return (self.body_p if has0 else 0.0), 0.0

        if self.mode == "tier0_only":
            if not has0:
                return 0.0, 0.0
            if tf < self.anneal_start:
                return self.body_p, 0.0
            end_f = self.zero_frac if self.cd_t0_end <= 1e-6 else 1.0
            if self.cd_t0_end <= 1e-6 and tf >= end_f:
                return 0.0, 0.0
            p0_s = self.body_p if self.cd_t0_start < 0.0 else max(0.0, min(0.95, self.cd_t0_start))
            u = min(1.0, (tf - self.anneal_start) / max(1e-6, end_f - self.anneal_start))
            p0 = p0_s + u * (self.cd_t0_end - p0_s)
            return max(0.0, min(0.95, p0)), 0.0

        # curated_anneal: Body mixes Tier-0 + Tier-1; anneals to 0 by `zero_frac` so WSD cooldown is 100% pure /data/train!
        if tf < self.anneal_start:
            if has0 and has1:
                p0 = self.body_p * self.t0_share
                p1 = self.body_p * (1.0 - self.t0_share)
                return p0, p1
            if has0:
                return self.body_p, 0.0
            return 0.0, self.body_p

        zero_both = (self.cd_t0_end <= 1e-6 and self.cd_t1_end <= 1e-6)
        end_f = self.zero_frac if zero_both else 1.0
        if zero_both and tf >= end_f:
            return 0.0, 0.0
        u = min(1.0, (tf - self.anneal_start) / max(1e-6, end_f - self.anneal_start))
        # Rapidly anneal Tier-1 (schema-harmonized subsets) to cd_t1_end in first half of anneal ramp
        u1 = min(1.0, u * 2.0)
        p1_start = self.body_p * (1.0 - self.t0_share) if has1 else 0.0
        p0_body = (self.body_p * self.t0_share) if (has0 and has1) else (self.body_p if has0 else 0.0)
        p0_start = p0_body if self.cd_t0_start < 0.0 else max(0.0, min(0.95, self.cd_t0_start))
        p1 = max(0.0, p1_start + u1 * (self.cd_t1_end - p1_start)) if has1 else 0.0
        p0 = max(0.0, p0_start + u * (self.cd_t0_end - p0_start)) if has0 else 0.0
        tot = p0 + p1
        if tot > 0.95:
            sc = 0.95 / tot
            p0 *= sc
            p1 *= sc
        return p0, p1

    def _next_doc(self, tier: int):
        """Pop next `(entry, doc_idx, pass_idx)` from `tier` under lock (never repeating until full pass wraps)."""
        with self._lock:
            sh_list = self._shards[tier]
            if not sh_list:
                return None
            sp, dp, p_idx = self._cur[tier]
            if sp >= len(sh_list):
                sp, dp, p_idx = 0, 0, p_idx + 1
            entry = sh_list[sp]
            if dp >= len(entry["my_docs"]):
                sp += 1
                dp = 0
                if sp >= len(sh_list):
                    sp = 0
                    p_idx += 1
                entry = sh_list[sp]
            doc_idx = int(entry["my_docs"][dp])
            dp += 1
            self._cur[tier] = [sp, dp, p_idx]
            return entry, doc_idx, p_idx

    def sample_bin(self, tier: int, T: int, bos_id: int, eos_id: int):
        """Pack a zero-waste length-`T` bin from consecutive docs in `tier`."""
        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0
        warm = min(max(0, self.ctx_warmup), T // 4)
        S = max(1, T // 2)
        for _ in range(16):
            if pos >= T:
                break
            rem = T - pos
            if pos > 0 and rem < 256:
                break
            nxt = self._next_doc(tier)
            if nxt is None:
                break
            entry, d_idx, p_idx = nxt
            slo = int(entry["offs"][d_idx, 0])
            shi = int(entry["offs"][d_idx, 1])
            n = shi - slo
            if n <= 1:
                continue
            if n <= rem:
                ids[pos:pos + n] = entry["toks"][slo:shi]
                cats[pos:pos + n] = entry["cats"][slo:shi]
                elig[pos:pos + n] = True
                pos += n
            elif pos == 0:
                # Document > T: keep anchored prefix w=0 on pass 0 (preserves system macro + issue + copy antecedents; #28ffad2 a6)
                n_win = (n - T + S - 1) // S + 1
                w = p_idx % n_win
                if w == 0:
                    a_lo, a_hi, sf = slo, slo + T, 0
                elif w == n_win - 1:
                    a_lo, a_hi, sf = shi - T, shi, warm
                else:
                    a_lo, a_hi, sf = slo + w * S, slo + w * S + T, warm
                ids[:] = entry["toks"][a_lo:a_hi]
                cats[sf:] = entry["cats"][a_lo + sf:a_hi]
                elig[sf:] = True
                pos = T
                break
            else:
                # Fit prefix of next doc cleanly in remaining space if >= 1024 tokens
                if rem >= 1024:
                    ids[pos:T] = entry["toks"][slo:slo + rem]
                    cats[pos:T] = entry["cats"][slo:slo + rem]
                    elig[pos:T] = True
                    pos = T
                break
        _pad_tail_2048(ids, pos, T, eos_id)
        self.bins_drawn[tier] += 1
        self.toks_drawn[tier] += pos
        return ids, cats, elig

    def summary(self) -> dict:
        with self._lock:
            return {
                "mode": self.mode,
                "t0_shards": len(self._shards[0]),
                "t1_shards": len(self._shards[1]),
                "t0_ready_M": round(self.tot_toks_ready[0] / 1e6, 1),
                "t1_ready_M": round(self.tot_toks_ready[1] / 1e6, 1),
                "t0_drawn_M": round(self.toks_drawn[0] / 1e6, 1),
                "t1_drawn_M": round(self.toks_drawn[1] / 1e6, 1),
                "t0_bins": int(self.bins_drawn[0]),
                "t1_bins": int(self.bins_drawn[1]),
            }


def start_extra_worker(
    args,
    tok_json: str,
    extra_dir: str,
    stop_file: str,
    train_dir: str = "",
    hold_repos_file: str = "",
    r2_repos_file: str = "",
):
    """Spawn independent rank-0 `extra_worker.py` subprocess (zero CUDA, zero fork() after NCCL, §1.2 runtime discovery)."""
    mode = str(args.extra_mode)
    if mode == "off":
        return None
    worker_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extra_worker.py")
    if not os.path.isfile(worker_py):
        print(f"[extra_worker] missing {worker_py}, disabling extra streaming", flush=True)
        return None
    extra_root = str(args.extra_root).strip() or (os.path.join(train_dir, "extra") if train_dir else "")
    primary_jsonl = os.path.join(train_dir, "sessions.jsonl.gz") if train_dir else ""
    if not extra_root or not os.path.isdir(extra_root):
        print(f"[extra_worker] extra_root={extra_root!r} absent; running primary-only", flush=True)
        return None

    raw_t0 = args.extra_tier0_subsets.strip()
    raw_t1 = args.extra_tier1_subsets.strip()
    if mode == "naive":
        t0_subs = "auto_naive" if raw_t0 in ("", "auto") else raw_t0
        t1_subs = "none"
        t0_think, t0_res1, t0_rr = 0, 0, 1
        t1_think, t1_res1, t1_rr = 0, 0, 0
        max_t0 = max(float(args.extra_max_toks_t0_b), float(args.extra_max_toks_t0_b) + float(args.extra_max_toks_t1_b))
        max_t1 = 0.0
    elif mode == "tier0_only":
        t0_subs = "auto" if raw_t0 in ("", "auto") else raw_t0
        t1_subs = "none"
        t0_think, t0_res1, t0_rr = 1, 1, 1
        t1_think, t1_res1, t1_rr = 1, 1, 0
        max_t0 = float(args.extra_max_toks_t0_b)
        max_t1 = 0.0
    else:
        # curated_anneal: §1.2-compliant runtime DSIR discovery (Tier-0 = closest exact-harness <think> res=1, Tier-1 = remaining compatible)
        t0_subs = "auto" if raw_t0 in ("", "auto") else raw_t0
        t1_subs = "auto" if raw_t1 in ("", "auto") else raw_t1
        t0_think, t0_res1, t0_rr = 1, 1, 1
        t1_think, t1_res1, t1_rr = 1, 1, 1
        max_t0 = float(args.extra_max_toks_t0_b)
        max_t1 = float(args.extra_max_toks_t1_b)

    os.makedirs(extra_dir, exist_ok=True)
    cmd = [
        sys.executable, worker_py,
        "--tok_json", tok_json,
        "--primary_jsonl", primary_jsonl,
        "--extra_root", extra_root,
        "--out_dir", extra_dir,
        "--stop_file", stop_file,
        "--tier0_subsets", t0_subs,
        "--tier1_subsets", t1_subs,
        "--t0_require_think", str(t0_think),
        "--t0_res1_only", str(t0_res1),
        "--t0_round_robin", str(t0_rr),
        "--t1_require_think", str(t1_think),
        "--t1_res1_only", str(t1_res1),
        "--t1_round_robin", str(t1_rr),
        "--shard_toks_m", str(float(args.extra_shard_toks_m)),
        "--max_toks_t0_b", str(max_t0),
        "--max_toks_t1_b", str(max_t1),
        "--max_gb", str(float(args.extra_max_gb)),
        "--threads", str(max(1, int(args.extra_threads))),
        "--extra_norm_v3", str(int(bool(args.extra_norm_v3))),
        "--mask_empty_args", str(int(bool(args.extra_mask_empty_args) or bool(args.mask_empty_args))),
        "--excl_nonsub10", str(int(bool(args.extra_excl_nonsub10))),
    ]
    if hold_repos_file:
        cmd.extend(["--hold_repos_file", hold_repos_file])
    if r2_repos_file and float(args.extra_r2_keep) < 1.0:
        cmd.extend(["--r2_repos_file", r2_repos_file, "--r2_keep", str(float(args.extra_r2_keep))])
    print(
        f"[extra_worker] spawning mode={mode} root={extra_root} t0={t0_subs}(think={t0_think},res1={t0_res1}) "
        f"t1={t1_subs}(think={t1_think},res1={t1_res1}) norm_v3={int(bool(args.extra_norm_v3))} "
        f"r01={int(bool(args.extra_r01_gate))}(r2={args.extra_r2_keep}) max_gb={args.extra_max_gb} dir={extra_dir}",
        flush=True,
    )
    return subprocess.Popen(cmd, close_fds=True)


def poll_extra_shards_ddp(extra_dir: str, seen_files: set, extra_pool: ExtraShardPool, rank: int, use_ddp: bool) -> int:
    """Rank-0-guarded (00:45 UTC rule) discovery & DDP broadcast of newly ready extra shards."""
    new_metas = []
    if rank == 0 and extra_dir:
        try:
            if os.path.isdir(extra_dir):
                for fn in sorted(os.listdir(extra_dir)):
                    if not fn.endswith(".ready.json") or fn in seen_files:
                        continue
                    fp = os.path.join(extra_dir, fn)
                    try:
                        with open(fp, "r", encoding="utf-8") as f:
                            m = json.load(f)
                        seen_files.add(fn)
                        new_metas.append(m)
                    except Exception:
                        pass
        except Exception:
            traceback.print_exc()
            new_metas = []
    if use_ddp:
        obj = [new_metas]
        dist.broadcast_object_list(obj, src=0)
        new_metas = obj[0] if isinstance(obj[0], list) else []
    if new_metas:
        return extra_pool.add_shards(new_metas)
    return 0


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
        bpe_drop_cfg=None,
        extra_pool: ExtraShardPool = None,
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
        self.bpe_drop_cfg = bpe_drop_cfg
        self.extra_pool = extra_pool
        self._bpe_rng = np.random.default_rng((int(data_seed), int(rank), 314159))
        self._extra_rng = np.random.default_rng((int(data_seed), int(rank), 271828))
        self.prim_bins_drawn = 0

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
                bpe_p_cur = float(self.bpe_drop_cfg["p_state"][0]) if self.bpe_drop_cfg is not None else 0.0
                p_t0, p_t1 = self.extra_pool.current_probs() if self.extra_pool is not None else (0.0, 0.0)
                used_prim = False
                base = pos * self.B + self.lo
                for j in range(self.bl):
                    u_ex = self._extra_rng.random() if (p_t0 > 0.0 or p_t1 > 0.0) else 1.0
                    if u_ex < p_t0:
                        ids_1d, cats_1d, elig_1d = self.extra_pool.sample_bin(0, T, self.bos_id, self.eos_id)
                    elif u_ex < p_t0 + p_t1:
                        ids_1d, cats_1d, elig_1d = self.extra_pool.sample_bin(1, T, self.bos_id, self.eos_id)
                    else:
                        b_idx = int(self._perm[base + j])
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id
                        )
                        self.prim_bins_drawn += 1
                        used_prim = True
                    if bpe_p_cur > 0.0:
                        ids_1d, cats_1d, elig_1d = apply_bpe_dropout_1d(
                            ids_1d, cats_1d, elig_1d,
                            self.bpe_drop_cfg["left_lut"],
                            self.bpe_drop_cfg["right_lut"],
                            self.bpe_drop_cfg["safe_cat_lut"],
                            bpe_p_cur,
                            self._bpe_rng,
                            self.eos_id,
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
                if used_prim or (p_t0 == 0.0 and p_t1 == 0.0):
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




# --------------------- Teacher-Forced MTP Horizon Heads & Clock-Fraction WSD Schedule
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
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.68,
    anneal_min: float = 0.30,
    mom_cooldown: bool = True,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    crit_batch_exp: float = 0.35,
    sde_ramp_steps: int = 32,
    lr_decay_shape: str = "linear",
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
        if lr_decay_shape == "1msqrt":
            dec = math.sqrt(cd_prog)
        elif lr_decay_shape == "air":
            # Exact AIR (Affine Inverse-square-Root, arXiv:2610.40362) with alpha = K / 8 -> k / alpha = 8 * cd_prog
            q_u = (1.0 + 8.0 * cd_prog) ** -0.5
            f_air = (q_u - (1.0 / 3.0)) / (2.0 / 3.0)
            dec = min(1.0, max(0.0, 1.0 - f_air))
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


def wsd_fball_scale(t_frac: float, final_scale: float, wsd_decay: float, min_lr_frac: float) -> float:
    """Exact closed-form WSD LR-integral Contracting Frobenius-Ball scale (100% step-count & throughput invariant)."""
    sf = float(final_scale)
    if sf >= 0.999999 or sf <= 0.0:
        return 1.0
    d = max(1e-6, min(1.0, float(wsd_decay)))
    s0 = max(0.0, 1.0 - d)
    m = max(0.0, min(1.0, float(min_lr_frac)))
    t = max(0.0, min(1.0, float(t_frac)))
    F1 = s0 + d * 0.5 * (1.0 + m)
    if t <= s0:
        Ft = t
    else:
        u = (t - s0) / d
        Ft = s0 + d * (u - 0.5 * (1.0 - m) * u * u)
    return sf ** (Ft / max(1e-12, F1))


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def _run_screen_orchestrator(args, plan_path: str, t_wall0: float):
    """Top-level 0-CUDA-context orchestrator for multi-arm parallel Group B screens.

    Invoked automatically when `screen_plan.json` is present next to `train.py` and `--shared_prep_dir` is empty.
    1. All ranks run shared tokenizer fit + parallel retokenization + pre-tagging + metadata scan ONCE over Gloo
       (zero CUDA context -> 0 MiB GPU HBM on parent ranks).
    2. Ranks 1..W-1 exit cleanly (`rc=0`); Rank 0 launches all arms in parallel on disjoint GPU slices with
       isolated Triton/Inductor caches and shared read-only memmaps.
    3. Rank 0 runs `analyze_screen.py`, promotes the winning arm's artifacts to `args.out` for official dev scoring,
       and removes the temporary shared prep directory before exit.
    """
    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)

    for k, v in plan.get("prep_overrides", {}).items():
        if hasattr(args, k):
            setattr(args, k, v)

    use_ddp = "RANK" in os.environ
    if use_ddp:
        dist.init_process_group("gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1

    prep_dir = None
    try:
        train_dir = args.data if os.path.isfile(os.path.join(args.data, "tokens.bin")) else os.path.join(args.data, "train")
        tok_root = os.path.dirname(train_dir) if train_dir == args.data else args.data
        tok_src_path = M.resolve_tokenizer_path(os.path.join(tok_root, "tokenizer.json"), tok_root)
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)

        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
                prep_dir = _pick_retok_dir(8 << 30, args.out)
                os.makedirs(prep_dir, exist_ok=True)
                p_list = [prep_dir, None]
            except BaseException as exc:
                traceback.print_exc()
                p_list = [None, f"{type(exc).__name__}: {exc}"]
        else:
            p_list = [None, None]
        if use_ddp:
            dist.broadcast_object_list(p_list, src=0)
        if p_list[1] is not None:
            raise RuntimeError(f"rank-0 prep_dir setup failed: {p_list[1]}")
        prep_dir = p_list[0]

        meta_scanner = None
        raw_meta_p = None
        meta_s_p = 0.0
        meta_err_p = None
        raw_meta_joined = False
        src_map = None
        src_offs_work = src_offs

        if args.sub10:
            sub10_idx, all_rks, fast_s = scan_sub10_fast(src_toks, src_offs, src_dec, rank, world, use_ddp)
            if len(sub10_idx) > 0:
                if rank == 0:
                    raw_meta_p = (np.full(len(src_offs), -1, dtype=np.int8), all_rks, [""] * len(src_offs))
                    meta_s_p = fast_s
                    raw_meta_joined = True
                    print(
                        f"[screen_sub10] fast tokens.bin filter matched {len(sub10_idx)}/{len(src_offs)} docs "
                        f"({100.0 * len(sub10_idx) / max(1, len(src_offs)):.2f}%) in {fast_s:.2f}s (0s gzip stall)",
                        flush=True,
                    )
            else:
                meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None
                sub10_idx = None
                sub10_err = None
                if rank == 0:
                    try:
                        raw_meta_p, meta_s_p, meta_err_p = meta_scanner.join()
                        raw_meta_joined = True
                        if raw_meta_p is None:
                            raise RuntimeError(f"screen --sub10 1 requires repo_key metadata, scan failed: {meta_err_p}")
                        sub10_idx = np.asarray(
                            [
                                i for i, rk in enumerate(raw_meta_p[1])
                                if hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
                            ],
                            dtype=np.int64,
                        )
                        if len(sub10_idx) == 0:
                            raise RuntimeError("screen --sub10 1 matched 0 sessions in /data/train")
                        print(
                            f"[screen_sub10] gzip fallback filtered {len(sub10_idx)}/{len(src_offs)} docs "
                            f"({100.0 * len(sub10_idx) / max(1, len(src_offs)):.2f}%) meta={meta_s_p:.1f}s",
                            flush=True,
                        )
                    except BaseException as exc:
                        traceback.print_exc()
                        sub10_idx = None
                        sub10_err = f"{type(exc).__name__}: {exc}"
                if use_ddp:
                    obj = [sub10_idx, sub10_err] if rank == 0 else [None, None]
                    dist.broadcast_object_list(obj, src=0)
                    sub10_idx, sub10_err = obj[0], obj[1]
                if sub10_err is not None:
                    raise RuntimeError(f"rank-0 screen sub10 failed: {sub10_err}")
            src_map = sub10_idx
            src_offs_work = src_offs[sub10_idx]
        else:
            meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

        t_tok0 = time.perf_counter()
        tok_err = None
        if rank == 0:
            try:
                ctok = fit_copy_tokenizer(
                    src_toks, src_offs_work, src_dec,
                    target_vocab=args.target_vocab,
                    fit_docs=args.tok_fit_docs,
                    seed=args.seed,
                    exclude_src_set=set(),
                    slice_toks=args.tok_fit_slice_toks,
                    max_mb=args.tok_fit_max_mb,
                    tc_frac=args.tok_fit_tc_frac,
                    use_system_macros=bool(args.use_system_macros),
                )
                ctok.save(os.path.join(prep_dir, "custom_tok.json"))
            except BaseException as exc:
                traceback.print_exc()
                tok_err = f"{type(exc).__name__}: {exc}"
        if use_ddp:
            tok_sig = [tok_err] if rank == 0 else [None]
            dist.broadcast_object_list(tok_sig, src=0)
            tok_err = tok_sig[0]
        if tok_err is not None:
            raise RuntimeError(f"rank-0 tokenizer fit failed: {tok_err}")
        if rank != 0:
            ctok = M.CopyTikTok.load(os.path.join(prep_dir, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        toks, offs, doc_indices, _, retok_stats = retokenize_corpus_parallel(
            src_toks, src_offs_work, src_dec, ctok, args, rank, world, use_ddp, forced_tmp_dir=prep_dir
        )
        if src_map is not None:
            doc_indices = src_map[doc_indices]
        tagger = ToolArgsTokenTagger(ctok, mask_empty_args=bool(args.mask_empty_args))
        cats_mmap, pretag_s = pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, prep_dir, rank, world, use_ddp
        )

        if rank == 0:
            if not raw_meta_joined:
                raw_meta_p, meta_s_p, meta_err_p = meta_scanner.join()
            np.save(os.path.join(prep_dir, "offs.npy"), offs)
            np.save(os.path.join(prep_dir, "doc_indices.npy"), doc_indices)
            if raw_meta_p is not None:
                np.save(os.path.join(prep_dir, "meta_res.npy"), raw_meta_p[0])
                with open(os.path.join(prep_dir, "meta_str.json"), "w", encoding="utf-8") as f_ms:
                    json.dump({"repos": raw_meta_p[1], "insts": raw_meta_p[2]}, f_ms)
            with open(os.path.join(prep_dir, "prep_manifest.json"), "w", encoding="utf-8") as f_pm:
                json.dump({
                    "total_toks": int(len(toks)),
                    "sub10": bool(args.sub10),
                    "use_system_macros": bool(args.use_system_macros),
                    "mask_empty_args": bool(args.mask_empty_args),
                    "t_tok_fit": round(t_tok_fit, 2),
                    "pretag_s": float(pretag_s),
                    "meta_s": round(meta_s_p, 2),
                    "meta_err": meta_err_p,
                    "retok_stats": retok_stats,
                }, f_pm, indent=2)
            print(
                f"[screen_prep] plan={plan.get('name', 'screen')} sub10={bool(args.sub10)} prep_dir={prep_dir} docs={len(offs)} "
                f"toks={len(toks)/1e9:.3f}B tok_fit={t_tok_fit:.1f}s retok={retok_stats.get('retok_s', 0):.1f}s "
                f"pretag={pretag_s:.1f}s meta={meta_s_p:.1f}s wall={time.perf_counter()-t_wall0:.1f}s",
                flush=True,
            )

        del toks, cats_mmap, src_toks
        if use_ddp:
            dist.barrier()
            dist.destroy_process_group()

        if rank != 0:
            return

        # Rank 0 launches all screen arms in parallel on disjoint GPU slices
        here = os.path.dirname(os.path.abspath(__file__))
        train_py = os.path.join(here, "train.py")
        analyze_py = os.path.join(here, "analyze_screen.py")
        common_flags = [str(x) for x in plan.get("common_flags", [])]
        arms = list(plan["arms"])
        base_port = int(plan.get("base_port", 29610))
        omp_threads = str(plan.get("omp_threads", 4))
        budget_s = float(os.environ.get("NANOTB_BUDGET_SECONDS", os.environ.get("NANOTB_TRAIN_SECONDS", "900")))
        max_screen_wall_s = float(plan.get("max_screen_wall_s", 0.0))
        if max_screen_wall_s > 0.0:
            budget_s = min(budget_s, max_screen_wall_s)
        arm_deadline = t_wall0 + max(60.0, budget_s - float(plan.get("finalize_reserve_s", 55.0)))

        scrub_keys = {
            "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
            "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK", "ROLE_WORLD_SIZE",
            "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RUN_ID",
            "TORCHELASTIC_RESTART_COUNT", "TORCHELASTIC_MAX_RESTARTS",
            "TORCHELASTIC_USE_AGENT_STORE", "PET_NODE_RANK",
        }

        procs = []
        log_fps = []
        for i, arm in enumerate(arms):
            arm_out = os.path.join(args.out, f"arm_{i}")
            os.makedirs(arm_out, exist_ok=True)
            arm_log = os.path.join(args.out, f"arm_{i}.log")
            nproc = int(arm.get("nproc", 2))
            arm_seed = int(arm.get("seed", args.seed))
            arm_flags = [str(x) for x in arm.get("flags", [])]

            env = {k: v for k, v in os.environ.items() if (k not in scrub_keys and not k.startswith("TORCHELASTIC_"))}
            for jk in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR"):
                env.pop(jk, None)
            if arm.get("gpus") is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(arm["gpus"])
            env["MASTER_ADDR"] = "127.0.0.1"
            env["OMP_NUM_THREADS"] = omp_threads
            env["NANOTB_JIT_TAG"] = f"arm_{i}"

            if nproc > 1:
                cmd = [
                    sys.executable, "-m", "torch.distributed.run",
                    f"--nproc_per_node={nproc}",
                    "--master_addr=127.0.0.1",
                    f"--master_port={base_port + i}",
                    train_py,
                ]
            else:
                cmd = [sys.executable, train_py]
            cmd.extend([
                "--data", args.data,
                "--out", arm_out,
                "--seed", str(arm_seed),
                "--shared_prep_dir", prep_dir,
                "--prep_only", "0",
                *common_flags,
                *arm_flags,
            ])
            fp = open(arm_log, "w", encoding="utf-8", buffering=1)
            log_fps.append(fp)
            print(
                f"[screen_launch] arm_{i}={arm['name']} gpus={arm.get('gpus', 'auto')} nproc={nproc} out={arm_out}",
                flush=True,
            )
            p = subprocess.Popen(cmd, cwd=here, env=env, stdout=fp, stderr=subprocess.STDOUT, start_new_session=True)
            procs.append((i, arm["name"], p, arm_log))

        # Wait for all arms up to arm_deadline
        try:
            for i, name, p, arm_log in procs:
                rem = max(1.0, arm_deadline - time.perf_counter())
                try:
                    rc = p.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    print(f"[screen_timeout] arm_{i} ({name}) exceeded deadline; terminating", flush=True)
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        rc = p.wait(timeout=10.0)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        rc = p.wait()
                print(f"[screen_arm_done] arm_{i} ({name}) rc={rc} wall={time.perf_counter()-t_wall0:.1f}s", flush=True)
        finally:
            for fp in log_fps:
                try:
                    fp.close()
                except Exception:
                    pass

        # Print concise diagnostics from each arm log into main train.log
        for i, name, _, arm_log in procs:
            print(f"\n--- arm_{i} ({name}) key log lines ---", flush=True)
            if os.path.isfile(arm_log):
                with open(arm_log, "r", encoding="utf-8", errors="ignore") as f_l:
                    lines = f_l.readlines()
                keep = [
                    ln.rstrip("\n") for ln in lines
                    if any(tok in ln for tok in (
                        "[sub10]", "[bpe_drop]", "[clock]", "[setup", "m0 step=", "[val_curve", "[token_curve",
                        "[surface_emb", "[final_gap", "[swa", "[temp-cal]", "[ensemble-cal]", "[done]", "Traceback", "Error:", "RuntimeError",
                    ))
                ]
                if not keep:
                    keep = [ln.rstrip("\n") for ln in lines[-20:]]
                for ln in keep[-50:]:
                    print(f"  [arm_{i}] {ln}", flush=True)

        # Run paired bootstrap analysis and promote winning arm to args.out
        arm_names_csv = ",".join(a["name"] for a in arms)
        report_path = os.path.join(args.out, "screen_report.json")
        winner_path = os.path.join(args.out, "screen_winner.txt")
        subprocess.run(
            [
                sys.executable, analyze_py,
                "--root", args.out,
                "--arms", arm_names_csv,
                "--report_out", report_path,
                "--winner_file", winner_path,
            ],
            check=False,
        )

        win_idx = 0
        if os.path.isfile(winner_path):
            try:
                win_idx = int(open(winner_path).read().strip())
            except Exception:
                win_idx = 0
        win_dir = os.path.join(args.out, f"arm_{win_idx}")
        if not os.path.isfile(os.path.join(win_dir, "config.json")):
            for i in range(len(arms)):
                cand = os.path.join(args.out, f"arm_{i}")
                if os.path.isfile(os.path.join(cand, "config.json")):
                    win_idx, win_dir = i, cand
                    break

        for fn in ("model.pt", "config.json", "custom_tok.json", "clock.jsonl"):
            src_f = os.path.join(win_dir, fn)
            if os.path.isfile(src_f):
                shutil.copy2(src_f, os.path.join(args.out, fn))

        cfg_dst = os.path.join(args.out, "config.json")
        if os.path.isfile(cfg_dst) and os.path.isfile(report_path):
            try:
                cfg_obj = json.load(open(cfg_dst, "r", encoding="utf-8"))
                cfg_obj["screen_report"] = json.load(open(report_path, "r", encoding="utf-8"))
                with open(cfg_dst, "w", encoding="utf-8") as f_c:
                    json.dump(cfg_obj, f_c, indent=2)
            except Exception:
                pass

        print(
            f"[screen_done] promoted arm_{win_idx} ({arms[win_idx]['name']}) -> {args.out} "
            f"total_wall={time.perf_counter()-t_wall0:.1f}s",
            flush=True,
        )
    finally:
        if rank == 0 and prep_dir and os.path.isdir(prep_dir):
            shutil.rmtree(prep_dir, ignore_errors=True)


def _run_main():
    t_wall0 = time.perf_counter()
    args = parse()
    here_dir = os.path.dirname(os.path.abspath(__file__))
    screen_plan_path = os.path.join(here_dir, "screen_plan.json")
    if (
        (not str(args.shared_prep_dir or "").strip())
        and (not args.prep_only)
        and os.path.isfile(screen_plan_path)
    ):
        _run_screen_orchestrator(args, screen_plan_path, t_wall0)
        return
    run_cfg_path = os.path.join(here_dir, "run_config.json")
    run_cfg_applied = {}
    if os.path.isfile(run_cfg_path):
        with open(run_cfg_path, "r", encoding="utf-8") as f_rc:
            rc_ov = json.load(f_rc)
        cli_flags = {tok.split("=")[0].lstrip("-") for tok in sys.argv[1:] if tok.startswith("--")}
        for k, v in rc_ov.items():
            if hasattr(args, k) and k not in cli_flags:
                setattr(args, k, v)
                run_cfg_applied[k] = v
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

    if rank == 0 and run_cfg_applied:
        print(f"[run_config] applied {len(run_cfg_applied)} overrides: {run_cfg_applied}", flush=True)

    retok_tmp_dir = None
    loader = None
    extra_proc = None
    extra_dir = ""
    extra_stop_file = ""
    extra_pool = None
    extra_seen_files = set()
    _run_ok = False
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        train_dir = args.data if os.path.isfile(os.path.join(args.data, "tokens.bin")) else os.path.join(args.data, "train")
        tok_root = os.path.dirname(train_dir) if train_dir == args.data else args.data
        tok_src_path = M.resolve_tokenizer_path(os.path.join(tok_root, "tokenizer.json"), tok_root)
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)

        prep_dir = str(args.shared_prep_dir or "").strip()
        prep_manifest_path = os.path.join(prep_dir, "prep_manifest.json") if prep_dir else ""
        use_shared_prep = bool(prep_dir and (not args.prep_only) and os.path.isfile(prep_manifest_path))

        if use_shared_prep:
            with open(prep_manifest_path, "r", encoding="utf-8") as f_pm:
                pm = json.load(f_pm)
            if (
                bool(args.sub10) != bool(pm.get("sub10", False))
                or bool(args.use_system_macros) != bool(pm.get("use_system_macros", False))
                or bool(args.mask_empty_args) != bool(pm.get("mask_empty_args", False))
            ):
                raise RuntimeError(
                    f"Shared prep mismatch vs prep_manifest: sub10={bool(args.sub10)}/{bool(pm.get('sub10', False))} "
                    f"macros={bool(args.use_system_macros)}/{bool(pm.get('use_system_macros', False))} "
                    f"mask_empty={bool(args.mask_empty_args)}/{bool(pm.get('mask_empty_args', False))}"
                )
            t_tok_fit = float(pm.get("t_tok_fit", 0.0))
            pretag_s = float(pm.get("pretag_s", 0.0))
            retok_stats = dict(pm.get("retok_stats", {}))
            total_toks_pm = int(pm["total_toks"])
            ctok = M.CopyTikTok.load(os.path.join(prep_dir, "custom_tok.json"))
            if rank == 0:
                os.makedirs(args.out, exist_ok=True)
                ctok.save(os.path.join(args.out, "custom_tok.json"))
            offs = np.load(os.path.join(prep_dir, "offs.npy"))
            doc_indices = np.load(os.path.join(prep_dir, "doc_indices.npy"))
            toks = np.memmap(os.path.join(prep_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(total_toks_pm,))
            cats_mmap = np.memmap(os.path.join(prep_dir, "merged_cats.u8"), dtype=np.uint8, mode="r", shape=(total_toks_pm,))
            tagger = ToolArgsTokenTagger(ctok, mask_empty_args=bool(args.mask_empty_args))
            retok_tmp_dir = None
            meta_scanner = None
            raw_meta_joined = True
            if rank == 0:
                meta_s = float(pm.get("meta_s", 0.0))
                meta_err = pm.get("meta_err")
                meta_res_p = os.path.join(prep_dir, "meta_res.npy")
                meta_str_p = os.path.join(prep_dir, "meta_str.json")
                if os.path.isfile(meta_res_p) and os.path.isfile(meta_str_p):
                    res_full = np.load(meta_res_p)
                    with open(meta_str_p, "r", encoding="utf-8") as f_ms:
                        ms = json.load(f_ms)
                    raw_meta = (res_full, ms["repos"], ms["insts"])
                else:
                    raw_meta = None
            probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)
        else:
            # 1. Metadata scan: fast ~1.5s tokens.bin scan for --sub10 1, async gzip scan for full-data runs
            meta_scanner = None
            raw_meta = None
            meta_s = 0.0
            meta_err = None
            raw_meta_joined = False
            src_map = None
            src_offs_work = src_offs

            # Official Group B 10% subset proxy: sessions whose sha1(repo_key) hex digest ends in "0"
            if args.sub10:
                sub10_idx, all_rks, fast_s = scan_sub10_fast(src_toks, src_offs, src_dec, rank, world, use_ddp)
                if len(sub10_idx) > 0:
                    if rank == 0:
                        raw_meta = (np.full(len(src_offs), -1, dtype=np.int8), all_rks, [""] * len(src_offs))
                        meta_s = fast_s
                        raw_meta_joined = True
                        print(
                            f"[sub10] fast tokens.bin filter matched {len(sub10_idx)}/{len(src_offs)} docs "
                            f"({100.0 * len(sub10_idx) / max(1, len(src_offs)):.2f}%) in {fast_s:.2f}s (0s gzip stall)",
                            flush=True,
                        )
                else:
                    meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None
                    sub10_idx = None
                    sub10_err = None
                    if rank == 0:
                        try:
                            raw_meta, meta_s, meta_err = meta_scanner.join()
                            raw_meta_joined = True
                            if raw_meta is None:
                                raise RuntimeError(f"--sub10 1 requires repo_key metadata, scan failed: {meta_err}")
                            sub10_idx = np.asarray(
                                [
                                    i for i, rk in enumerate(raw_meta[1])
                                    if hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
                                ],
                                dtype=np.int64,
                            )
                            if len(sub10_idx) == 0:
                                raise RuntimeError("--sub10 1 matched 0 sessions in /data/train")
                            print(
                                f"[sub10] gzip fallback filtered {len(sub10_idx)}/{len(src_offs)} docs "
                                f"({100.0 * len(sub10_idx) / max(1, len(src_offs)):.2f}%) meta={meta_s:.1f}s",
                                flush=True,
                            )
                        except BaseException as exc:
                            traceback.print_exc()
                            sub10_idx = None
                            sub10_err = f"{type(exc).__name__}: {exc}"
                    if use_ddp:
                        obj = [sub10_idx, sub10_err] if rank == 0 else [None, None]
                        dist.broadcast_object_list(obj, src=0)
                        sub10_idx, sub10_err = obj[0], obj[1]
                    if sub10_err is not None:
                        raise RuntimeError(f"rank-0 sub10 failed: {sub10_err}")
                src_map = sub10_idx
                src_offs_work = src_offs[sub10_idx]
            else:
                meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

            pre_hold_src = set()

            # 2. Fit IsoHomoCopyTikTok BPE (`V=32,768`, `4200 x 4K` + `10% <tool_call>`) strictly on `--data/train` (or sub10)
            t_tok0 = time.perf_counter()
            tok_err = None
            if rank == 0:
                try:
                    os.makedirs(args.out, exist_ok=True)
                    tok_out_tmp = os.path.join(args.out, "custom_tok.json")
                    ctok = fit_copy_tokenizer(
                        src_toks, src_offs_work, src_dec,
                        target_vocab=args.target_vocab,
                        fit_docs=args.tok_fit_docs,
                        seed=args.seed,
                        exclude_src_set=pre_hold_src,
                        slice_toks=args.tok_fit_slice_toks,
                        max_mb=args.tok_fit_max_mb,
                        tc_frac=args.tok_fit_tc_frac,
                        use_system_macros=bool(args.use_system_macros),
                    )
                    ctok.save(tok_out_tmp)
                except BaseException as exc:
                    traceback.print_exc()
                    tok_err = f"{type(exc).__name__}: {exc}"
            if use_ddp:
                tok_sig = [tok_err] if rank == 0 else [None]
                dist.broadcast_object_list(tok_sig, src=0)
                tok_err = tok_sig[0]
            if tok_err is not None:
                raise RuntimeError(f"rank-0 tokenizer fit failed: {tok_err}")
            if rank != 0:
                ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
            t_tok_fit = time.perf_counter() - t_tok0

            # 3. Multi-rank parallel corpus re-tokenization + 9-category transducer-canonicalized pre-tagging
            forced_dir = prep_dir if (args.prep_only and prep_dir) else ""
            toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
                src_toks, src_offs_work, src_dec, ctok, args, rank, world, use_ddp, forced_tmp_dir=forced_dir
            )
            if src_map is not None:
                doc_indices = src_map[doc_indices]
            tagger = ToolArgsTokenTagger(ctok, mask_empty_args=bool(args.mask_empty_args))
            cats_mmap, pretag_s = pretag_corpus_parallel(
                toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
            )
            probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

            if args.prep_only:
                if rank == 0:
                    if not raw_meta_joined:
                        raw_meta_p, meta_s_p, meta_err_p = meta_scanner.join()
                    else:
                        raw_meta_p, meta_s_p, meta_err_p = raw_meta, meta_s, meta_err
                    out_prep = prep_dir if prep_dir else retok_tmp_dir
                    os.makedirs(out_prep, exist_ok=True)
                    ctok.save(os.path.join(out_prep, "custom_tok.json"))
                    np.save(os.path.join(out_prep, "offs.npy"), offs)
                    np.save(os.path.join(out_prep, "doc_indices.npy"), doc_indices)
                    if raw_meta_p is not None:
                        np.save(os.path.join(out_prep, "meta_res.npy"), raw_meta_p[0])
                        with open(os.path.join(out_prep, "meta_str.json"), "w", encoding="utf-8") as f_ms:
                            json.dump({"repos": raw_meta_p[1], "insts": raw_meta_p[2]}, f_ms)
                    with open(os.path.join(out_prep, "prep_manifest.json"), "w", encoding="utf-8") as f_pm:
                        json.dump({
                            "total_toks": int(len(toks)),
                            "sub10": bool(args.sub10),
                            "use_system_macros": bool(args.use_system_macros),
                            "mask_empty_args": bool(args.mask_empty_args),
                            "t_tok_fit": round(t_tok_fit, 2),
                            "pretag_s": float(pretag_s),
                            "meta_s": round(meta_s_p, 2),
                            "meta_err": meta_err_p,
                            "retok_stats": retok_stats,
                        }, f_pm, indent=2)
                    print(
                        f"[prep_only] saved shared prep to {out_prep} sub10={bool(args.sub10)} docs={len(offs)} toks={len(toks)/1e9:.3f}B "
                        f"tok_fit={t_tok_fit:.1f}s retok={retok_stats.get('retok_s', 0):.1f}s pretag={pretag_s:.1f}s "
                        f"meta={meta_s_p:.1f}s wall={time.perf_counter()-t_wall0:.1f}s",
                        flush=True,
                    )
                if use_ddp:
                    dist.barrier()
                retok_tmp_dir = None  # preserve prep_dir for sibling screen arms; launcher cleans up before exit
                _run_ok = True
                return

        # Rank-symmetric multi-pass full-window coverage check (`r_pass_full > 1.15` -> `eff_one_win = False`)
        raw_prim_toks = max(1.0, float(len(toks)) * max(0.05, float(args.data_subset_frac)))
        if int(args.max_steps) > 0:
            est_mp_toks = float(args.max_steps) * float(max(1, int(args.batch)) * max(1, int(args.seq_len)))
        elif float(args.target_train_wall) > 0.0:
            n_ens_est = max(1, int(args.ensemble))
            est_mp_toks = (max(30.0, float(args.target_train_wall) - 35.0) / n_ens_est) * 1.42e6
        else:
            est_mp_toks = raw_prim_toks
        r_pass_full = est_mp_toks / raw_prim_toks
        if bool(args.multipass_full_win) and r_pass_full > 1.15:
            eff_one_win = False
            eff_tier_a = max(float(args.tier_a_frac), 0.92)
        else:
            eff_one_win = bool(args.one_win_per_sess)
            eff_tier_a = float(args.tier_a_frac)

        # 4. Join overlapped metadata scan + Within-Repo PPS (pure fraction) + Unseen Holdout Split
        plan_err = None
        if rank == 0:
            try:
                if (not use_shared_prep) and (not raw_meta_joined):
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
                smoke_mode = 0 < args.max_steps <= 16
                has_pema = bool(str(args.pema_gammas).strip())
                need_holdout = bool(
                    args.swa_k > 0
                    or has_pema
                    or args.ensemble > 1
                    or args.cal_temp
                    or args.log_seen_gap
                )
                if need_holdout:
                    k_hold = int(args.holdout_docs)
                    if smoke_mode:
                        k_hold = min(10, max(4, len(offs) // 12))
                else:
                    k_hold = 0
                holdout_docs = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len)
                holdout_set = set(holdout_docs)
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, meta, prompt_hashes, holdout_set,
                    T=args.seq_len,
                    one_win_per_sess=eff_one_win,
                    tier_a_frac=eff_tier_a,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    data_subset_frac=float(args.data_subset_frac),
                    subset_seed=int(args.seed) + 4242,
                )
                sel_stats["r_pass_full"] = round(r_pass_full, 3)
                sel_stats["eff_one_win"] = bool(eff_one_win)
                p_inc_cd = None
                if float(args.cd_res0_rel) >= 0.0 and abs(float(args.cd_res0_rel) - float(args.res0_rel)) > 1e-6:
                    p_inc_cd, _, _ = compute_selection_plan(
                        offs, meta, prompt_hashes, holdout_set,
                        T=args.seq_len,
                        one_win_per_sess=eff_one_win,
                        tier_a_frac=eff_tier_a,
                        repo_alpha=args.repo_alpha,
                        res0_rel=float(args.cd_res0_rel),
                        dup_rel=args.dup_rel,
                        data_subset_frac=float(args.data_subset_frac),
                        subset_seed=int(args.seed) + 4242,
                    )
                # Pure-static: use ALL unseen holdout_docs as val_doc_ids for minimum paired-SE variance.
                val_doc_ids = sorted(int(x) for x in holdout_docs)
                fit_doc_ids = list(val_doc_ids)
                train_doc_ids = [i for i in range(len(offs)) if (i not in holdout_set and p_inc[i] > 0.0)]
                # Select matched `seen_probe_docs` (resolved=1 active training docs with p_inc >= 0.5) for memorization-gap logging
                res_arr_meta = meta[0] if meta is not None else None
                seen_cand = [
                    i for i in train_doc_ids
                    if p_inc[i] >= 0.5 and (res_arr_meta is None or int(res_arr_meta[i]) == 1)
                ]
                if len(seen_cand) < 16:
                    seen_cand = [i for i in train_doc_ids if p_inc[i] > 0.0]
                rng_sp = np.random.default_rng((args.seed, 55109))
                rng_sp.shuffle(seen_cand)
                seen_probe_docs = sorted(int(x) for x in seen_cand[:max(64, int(args.val_probe_docs))])
                def _canon_rk(s: str) -> str:
                    s = str(s or "").strip().lower()
                    if not s:
                        return ""
                    s = re.sub(r"__\d+(?:\.\d+)*$", "", s)
                    s = s.replace("/", "_")
                    while "__" in s:
                        s = s.replace("__", "_")
                    return s

                hold_repo_keys = []
                if holdout_docs:
                    hr_set = set()
                    if meta is not None and len(meta) >= 2 and meta[1] is not None:
                        repos_list = meta[1]
                        for d_i in holdout_docs:
                            if 0 <= int(d_i) < len(repos_list):
                                rk_s = _canon_rk(repos_list[int(d_i)])
                                if rk_s:
                                    hr_set.add(rk_s)
                    if not hr_set:
                        for d_i in holdout_docs:
                            src_i = int(doc_indices[int(d_i)])
                            rk_s = _canon_rk(_extract_exact_repo_key_marin(src_toks, src_offs, src_dec, src_i))
                            if rk_s:
                                hr_set.add(rk_s)
                    hold_repo_keys = sorted(hr_set)

                r2_repo_keys = []
                if bool(args.extra_r01_gate) and float(args.extra_r2_keep) < 1.0:
                    rk_counts = collections.Counter()
                    if meta is not None and len(meta) >= 2 and meta[1] is not None:
                        repos_list = meta[1]
                        for d_i in range(len(offs)):
                            if d_i in holdout_set:
                                continue
                            # Count only resolved=1 primary docs so R0 (unseen) AND R1 (pure-res0 unsolved primary repos) keep 100%!
                            if res_arr_meta is not None and int(res_arr_meta[d_i]) == 0:
                                continue
                            rk_s = _canon_rk(repos_list[d_i])
                            if rk_s:
                                rk_counts[rk_s] += 1
                    elif src_toks is not None:
                        for d_i in range(len(offs)):
                            if d_i in holdout_set:
                                continue
                            if res_arr_meta is not None and int(res_arr_meta[d_i]) == 0:
                                continue
                            src_i = int(doc_indices[d_i])
                            rk_s = _canon_rk(_extract_exact_repo_key_marin(src_toks, src_offs, src_dec, src_i))
                            if rk_s:
                                rk_counts[rk_s] += 1
                    min_r2 = 1 if res_arr_meta is not None else 2
                    r2_repo_keys = sorted(rk for rk, c in rk_counts.items() if c >= min_r2)

                plan_pkg = (
                    sess_hashes, shard_of, n_prompts, eff_shards,
                    holdout_docs, fit_doc_ids, val_doc_ids, train_doc_ids, seen_probe_docs,
                    p_inc, p_inc_cd, repo_ids, sel_stats, meta_s, meta_err, hold_repo_keys, r2_repo_keys,
                )
            except BaseException as exc:
                traceback.print_exc()
                plan_pkg = None
                plan_err = f"{type(exc).__name__}: {exc}"
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg, plan_err]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg, plan_err = obj_list[0], obj_list[1]
        if plan_err is not None:
            raise RuntimeError(f"rank-0 selection plan failed: {plan_err}")
        (
            sess_hashes, shard_of, n_prompts, eff_shards,
            holdout_docs, fit_doc_ids, val_doc_ids, train_doc_ids, seen_probe_docs,
            p_inc, p_inc_cd, repo_ids, sel_stats, meta_s, meta_err, hold_repo_keys, r2_repo_keys,
        ) = plan_pkg
        holdout_set = set(holdout_docs)
        smoke_mode = 0 < args.max_steps <= 16

        resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)

        # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            if T_final <= 32768:
                # Native 32K speedrun stages: 16K x 16 (262K) -> 32K x 8 (262K) -> 32K x {16 or 8} (HBM-safe for L>=16!)
                T1 = max(128, T_final // 2)
                B1 = B_final * 2
                T2 = T_final
                B2 = B_final
                T3 = T_final
                max_L_ens = max(int(args.layers), int(args.m1_layers) if int(args.ensemble) > 1 else 0)
                max_mlp_ens = max(int(args.mlp_dim), int(args.m1_mlp_dim) if int(args.ensemble) > 1 else 0)
                if int(args.stage3_double_batch) > 0:
                    B3 = B_final * 2
                elif int(args.stage3_double_batch) == 0:
                    B3 = B_final
                else:
                    B3 = (B_final * 2) if (max_L_ens <= 12 and int(args.hidden) <= 1024 and max_mlp_ens <= 2048) else B_final
            else:
                T1 = max(128, T_final // 4)
                B1 = B_final * 2
                T2 = max(256, T_final // 2)
                B2 = B_final
                T3 = T_final
                B3 = B_final
            if (T2, B2) == (T3, B3) and float(args.cd_res0_rel) < 0.0:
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
        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()

        # Shared 10-Category LUTs (`0:tool_dead, 1:sys, 2:user, 3:think_dead, 4:reply, 5:tc_shell, 6:args_synth, 7:args_copy, 8:copy_src, 9:empty_args_mask`)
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
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        _conj_args = not bool(args.ctx_homo_conj)
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, _conj_args, _conj_args, True, False],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

        bpe_drop_cfg_base = None
        if float(args.bpe_drop_p) > 0.0:
            left_lut, right_lut, n_split_tok = build_bpe_split_lut(ctok)
            safe_cat_lut = np.zeros(16, dtype=bool)
            if args.bpe_drop_mode == "ctx_only":
                safe_cat_lut[[0, 2, 3, 4]] = True
            else:
                # Copy-safe non-copy categories: tool_dead(0), user(2), think_dead(3), reply(4), args_synth(6)
                # NEVER split sys(1), tc_shell(5), args_copy(7), copy_src(8)
                safe_cat_lut[[0, 2, 3, 4, 6]] = True
            bpe_drop_cfg_base = {
                "left_lut": left_lut,
                "right_lut": right_lut,
                "safe_cat_lut": safe_cat_lut,
                "n_split_tok": int(n_split_tok),
                "mode": str(args.bpe_drop_mode),
            }
            if rank == 0:
                print(
                    f"[bpe_drop] p={args.bpe_drop_p:.3f} end={args.bpe_drop_end:.2f} mode={args.bpe_drop_mode} "
                    f"splittable={n_split_tok}/{ctok.vocab_size}",
                    flush=True,
                )

        tok_save_err = None
        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
                ctok.save(os.path.join(args.out, "custom_tok.json"))
            except BaseException as exc:
                traceback.print_exc()
                tok_save_err = f"{type(exc).__name__}: {exc}"
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            ts_obj = [tok_save_err]
            dist.broadcast_object_list(ts_obj, src=0)
            tok_save_err = ts_obj[0]
        if tok_save_err is not None:
            raise RuntimeError(f"rank-0 custom_tok.json save failed: {tok_save_err}")

        # Launch zero-GPU-idle async `/data/train/extra/` background streamer (rank 0 subprocess, read-only mmaps on all ranks)
        if str(args.extra_mode) != "off":
            extra_err = None
            if rank == 0:
                try:
                    est_b = int(round(max(1.0, float(args.extra_max_gb)) * (1 << 30)))
                    extra_dir = _pick_retok_dir(est_b, args.out)
                    os.makedirs(extra_dir, exist_ok=True)
                    extra_stop_file = os.path.join(extra_dir, ".stop")
                    hold_repos_file = ""
                    if hold_repo_keys:
                        hold_repos_file = os.path.join(extra_dir, "hold_repos.txt")
                        with open(hold_repos_file, "w", encoding="utf-8") as fh:
                            fh.write("\n".join(hold_repo_keys) + "\n")
                        print(f"[extra_worker] hold_repos isolation enabled: {len(hold_repo_keys)} unseen holdout repos blocked", flush=True)
                    r2_repos_file = ""
                    if bool(args.extra_r01_gate) and float(args.extra_r2_keep) < 1.0 and r2_repo_keys:
                        r2_repos_file = os.path.join(extra_dir, "r2_repos.txt")
                        with open(r2_repos_file, "w", encoding="utf-8") as fr2:
                            fr2.write("\n".join(r2_repo_keys) + "\n")
                        print(
                            f"[extra_worker] R0/R1 novelty gate enabled: {len(r2_repo_keys)} primary R>=2 repos downsampled to keep={args.extra_r2_keep:.3f}",
                            flush=True,
                        )
                    tok_saved = os.path.join(args.out, "custom_tok.json")
                    extra_proc = start_extra_worker(
                        args, tok_saved, extra_dir, extra_stop_file,
                        train_dir=train_dir, hold_repos_file=hold_repos_file,
                        r2_repos_file=r2_repos_file,
                    )
                except BaseException as exc:
                    traceback.print_exc()
                    extra_dir = ""
                    extra_proc = None
                    extra_err = f"{type(exc).__name__}: {exc}"
            if use_ddp:
                e_obj = [extra_dir, extra_err] if rank == 0 else ["", None]
                dist.broadcast_object_list(e_obj, src=0)
                extra_dir, extra_err = str(e_obj[0]), e_obj[1]
            if extra_err is not None and rank == 0:
                print(f"[extra_worker] disabled due to launch error: {extra_err}", flush=True)
            if extra_dir:
                extra_pool = ExtraShardPool(
                    mode=str(args.extra_mode),
                    rank=rank,
                    world=world,
                    seed=int(args.seed) + 31337,
                    body_p=float(args.extra_body_p),
                    t0_share=float(args.extra_t0_share),
                    anneal_start=float(args.extra_anneal_start),
                    zero_frac=float(args.extra_zero_frac),
                    cd_t0_start=float(args.extra_cd_t0_start),
                    cd_t0_end=float(args.extra_cd_t0_end),
                    cd_t1_end=float(args.extra_cd_t1_end),
                    ctx_warmup=int(args.extra_ctx_warmup),
                )

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        reserve_s = 0.0 if smoke_mode else float(args.post_reserve_s)
        if args.target_train_wall > 0.0:
            wall_so_far = time.perf_counter() - t_wall0
            tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(tw_t, src=0)
            wall_so_far = float(tw_t.item())
            total_train_budget_s = min(
                max(30.0, raw_budget_s - reserve_s),
                max(30.0, float(args.target_train_wall) - wall_so_far - reserve_s),
            )
        else:
            total_train_budget_s = max(30.0, raw_budget_s - reserve_s)
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"reserve={reserve_s:.1f}s train_budget={total_train_budget_s:.1f}s "
                f"holdout=(fit={len(fit_doc_ids)},val={len(val_doc_ids)},train={len(train_doc_ids)}) "
                f"ensemble={args.ensemble}",
                flush=True,
            )

        # Build member specifications (`1` for single model, `2` for shared-tokenizer diverse ensemble)
        n_ens = max(1, min(2, int(args.ensemble)))
        m0_win_sched = [int(x.strip()) for x in args.window_schedule.split(",") if x.strip()] if args.window_schedule else None
        member_specs = [
            {
                "idx": 0,
                "layers": int(args.layers),
                "hidden": int(args.hidden),
                "mlp_dim": int(args.mlp_dim),
                "heads": int(args.heads),
                "kv_heads": int(args.kv_heads),
                "head_dim": int(args.head_dim),
                "window_schedule": m0_win_sched,
                "seed": int(args.seed),
                "lr_mult": float(args.lr_mult),
                "completep_alpha": float(args.completep_alpha),
                "budget_s": total_train_budget_s * (1.0 - float(args.m1_frac)) if n_ens == 2 else total_train_budget_s,
                "max_steps": int(args.max_steps),
            }
        ]
        if n_ens == 2:
            m1_ws = [int(x.strip()) for x in args.m1_window_schedule.split(",") if x.strip()] if args.m1_window_schedule else m0_win_sched
            m1_cp_a = float(args.m1_completep_alpha) if float(args.m1_completep_alpha) >= 0.0 else float(args.completep_alpha)
            member_specs.append(
                {
                    "idx": 1,
                    "layers": int(args.m1_layers),
                    "hidden": int(args.m1_hidden) if int(args.m1_hidden) > 0 else int(args.hidden),
                    "mlp_dim": int(args.m1_mlp_dim),
                    "heads": int(args.m1_heads) if int(args.m1_heads) > 0 else int(args.heads),
                    "kv_heads": int(args.m1_kv_heads) if int(args.m1_kv_heads) > 0 else int(args.kv_heads),
                    "head_dim": int(args.m1_head_dim) if int(args.m1_head_dim) > 0 else int(args.head_dim),
                    "window_schedule": m1_ws,
                    "seed": int(args.seed) + int(args.m1_seed_delta),
                    "lr_mult": float(args.m1_lr_mult) if float(args.m1_lr_mult) > 0.0 else float(args.lr_mult),
                    "completep_alpha": m1_cp_a,
                    "budget_s": total_train_budget_s * float(args.m1_frac),
                    "max_steps": int(args.max_steps),
                }
            )

        @torch.no_grad()
        def _eval_static_split_bpb(mdl, rope_cos, rope_sin, doc_ids_eval, collect_per_doc: bool = False):
            if not doc_ids_eval:
                out_empty = {"bpb": 0.0, "synth_bpb": 0.0, "copy_bpb": 0.0, "n_bytes": 0, "synth_bytes": 0, "copy_bytes": 0}
                if collect_per_doc:
                    out_empty["per_doc"] = []
                return out_empty
            pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int64)
            T_w = int(mdl.c["seq_len"])
            stride = max(1, T_w // 2)
            doc_list = [int(d) for d in doc_ids_eval]
            n_d = len(doc_list)
            max_w = 1 if smoke_mode else 2
            all_wins = []
            for di, d in enumerate(doc_list):
                lo, hi = int(offs[d, 0]), int(offs[d, 1])
                nw = 0
                for w_lo, w_hi, sc_start in EU._iter_doc_windows(lo, hi, T_w, stride):
                    if nw >= max_w:
                        break
                    if w_hi - w_lo >= 2:
                        all_wins.append((di, d, w_lo, w_hi, sc_start))
                    nw += 1
            my_wins = all_wins[rank::world]

            def _run_st(ids_1d):
                with torch.no_grad():
                    cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=ctok.eos_id)
                    cos = rope_cos.index_select(0, pos_ids)
                    sin = rope_sin.index_select(0, pos_ids)
                    lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                    sloc = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
                    h = mdl.hidden(ids_1d, cos, sin, dk, cu, max(1, int(ids_1d.numel())), log_pos=lp, sink_local=sloc)
                    W_raw = mdl.lm_head.weight
                    if getattr(mdl, "head_surface_rows", None) is not None and mdl.head_surface_rows.numel() > 0:
                        W_raw = M.compose_surface_vocab(W_raw, mdl.head_surface_rows)
                    W = W_raw.to(h.dtype)
                    out = torch.empty((int(ids_1d.numel()), W.shape[0]), dtype=torch.float32, device=device)
                    for i in range(0, int(ids_1d.numel()), 4096):
                        out[i : i + 4096] = (h[i : i + 4096] @ W.t()).float()
                    return out, h

            tot_nll = synth_nll = copy_nll = 0.0
            tot_b = synth_b = copy_b = 0
            doc_acc = torch.zeros((n_d, 2), dtype=torch.float64, device=device) if collect_per_doc else None
            for di, d, w_lo, w_hi, sc_start in my_wins:
                ids_1d = torch.from_numpy(np.asarray(toks[w_lo:w_hi], dtype=np.int64)).to(device)
                cats_w = np.asarray(cats_mmap[w_lo:w_hi], dtype=np.uint8)
                logits_w, _ = _run_st(ids_1d)
                T_cur = int(ids_1d.numel())
                if T_cur < 2:
                    continue
                tgt_cats = cats_w[1:T_cur]
                mask_np = (tgt_cats == 6) | (tgt_cats == 7)
                if sc_start > 0:
                    mask_np[: max(0, sc_start - 1)] = False
                if bool(mask_np.any()):
                    idx_np = np.flatnonzero(mask_np)
                    pos = torch.from_numpy(idx_np).to(device=device, dtype=torch.long)
                    tgt = ids_1d[pos + 1]
                    lp = F.log_softmax(logits_w.index_select(0, pos), dim=-1)
                    per_nll = (-lp.gather(1, tgt.unsqueeze(1)).squeeze(1)).detach().cpu().numpy().astype(np.float64)
                    per_b = pb_lens[tgt.detach().cpu().numpy()].astype(np.int64)
                    cats_sel = tgt_cats[idx_np]
                    is_s = cats_sel == 6
                    is_c = cats_sel == 7
                    dn = float(per_nll.sum())
                    db = int(per_b.sum())
                    tot_nll += dn
                    tot_b += db
                    if bool(is_s.any()):
                        synth_nll += float(per_nll[is_s].sum())
                        synth_b += int(per_b[is_s].sum())
                    if bool(is_c.any()):
                        copy_nll += float(per_nll[is_c].sum())
                        copy_b += int(per_b[is_c].sum())
                    if doc_acc is not None and db > 0:
                        doc_acc[di, 0] += dn
                        doc_acc[di, 1] += float(db)

            t_vec = torch.tensor(
                [tot_nll, float(tot_b), synth_nll, float(synth_b), copy_nll, float(copy_b)],
                dtype=torch.float64, device=device,
            )
            if use_ddp and world > 1:
                dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
                if doc_acc is not None:
                    dist.all_reduce(doc_acc, op=dist.ReduceOp.SUM)
            ln2 = math.log(2.0)
            b_all = float(t_vec[1].item())
            sb_all = float(t_vec[3].item())
            cb_all = float(t_vec[5].item())
            res = {
                "bpb": float(t_vec[0].item()) / (b_all * ln2) if b_all > 0 else 99.0,
                "synth_bpb": float(t_vec[2].item()) / (sb_all * ln2) if sb_all > 0 else 99.0,
                "copy_bpb": float(t_vec[4].item()) / (cb_all * ln2) if cb_all > 0 else 99.0,
                "n_bytes": int(round(b_all)),
                "synth_bytes": int(round(sb_all)),
                "copy_bytes": int(round(cb_all)),
            }
            if collect_per_doc and doc_acc is not None:
                acc_np = doc_acc.detach().cpu().numpy()
                all_pd = sorted(
                    (
                        [doc_list[di], round(float(acc_np[di, 0]), 6), int(round(float(acc_np[di, 1])))]
                        for di in range(n_d)
                        if acc_np[di, 1] > 0.5
                    ),
                    key=lambda r: r[0],
                )
                res["per_doc"] = all_pd
            return res

        @torch.no_grad()
        def _eval_static_val_bpb(mdl, rope_cos, rope_sin, doc_ids_eval):
            return _eval_static_split_bpb(mdl, rope_cos, rope_sin, doc_ids_eval)["bpb"]

        def train_one_member(spec: dict):
            nonlocal loader
            m_idx = spec["idx"]
            m_layers = spec["layers"]
            m_hidden = spec["hidden"]
            m_mlp_dim = spec["mlp_dim"]
            m_heads = spec["heads"]
            m_kv_heads = spec["kv_heads"]
            m_head_dim = spec["head_dim"]
            m_win_sched = spec["window_schedule"]
            m_seed = spec["seed"]
            m_lr_mult = spec["lr_mult"]
            m_budget_s = spec["budget_s"]
            m_max_steps = spec["max_steps"]

            m_layer_windows = []
            for l_i in range(m_layers):
                if m_win_sched:
                    w_raw = int(m_win_sched[l_i % len(m_win_sched)])
                    m_layer_windows.append(-1 if (w_raw < 0 or l_i == m_layers - 1) else w_raw)
                else:
                    pat = args.window_pattern.upper()
                    is_long = (pat[l_i % len(pat)] == "L") or (l_i == m_layers - 1)
                    m_layer_windows.append(-1 if is_long else int(args.short_window))

            m_resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=m_seed + 777)
            m_cd_resampler = (
                GoldenEpochResampler(p_inc_cd, repo_ids, holdout_set, seed=m_seed + 777)
                if p_inc_cd is not None
                else None
            )
            active_resampler = [m_resampler]

            def pack_fn(T_stage: int, ep: int):
                cw = min(int(args.ctx_warmup), T_stage // 4)
                return pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, active_resampler[0], sess_hashes,
                    one_win_per_sess=eff_one_win,
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=m_layer_windows,
                    golden_part_tile=bool(args.golden_part_tile),
                )

            epoch_cache = {}
            for (T_s, _, _) in stages:
                if (T_s, 0) not in epoch_cache:
                    epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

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
                head_dim=m_head_dim,
                rope_dim=args.rope_dim,
                seq_len=T_final,
                short_window=args.short_window,
                window_pattern=args.window_pattern,
                window_schedule=m_win_sched,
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
                emb_drop=float(args.emb_drop),
                completep_alpha=float(spec["completep_alpha"]),
                completep_base_layers=float(args.completep_base_layers),
            )
            model = M.MHGAU(mcfg).to(device)
            model.reset_parameters(m_seed)
            if bool(args.use_surface_emb) or bool(args.use_surf_head):
                s_rows = M.build_surface_rows(
                    ctok.pb, tagger.canon_lut, (*ctok.special_tokens.values(), ctok.bos_id, ctok.eos_id)
                ).to(device)
                if bool(args.use_surface_emb):
                    model.surface_rows = s_rows.clone()
                    M.zero_non_owner_(model.embed.weight.data, model.surface_rows)
                if bool(args.use_surf_head):
                    model.head_surface_rows = s_rows.clone()
                    M.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)
                if rank == 0:
                    cards = [int(torch.unique(s_rows[:, j]).numel()) for j in range(3)]
                    print(
                        f"[dual_surface m{m_idx}] in={int(bool(args.use_surface_emb))} head={int(bool(args.use_surf_head))} "
                        f"row_eq={float(args.head_row_eq):.3f} cards=(norm={cards[0]}, pre3={cards[1]}, suf3={cards[2]}) / V={ctok.vocab_size}",
                        flush=True,
                    )
            _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])
            smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, m_hidden, device) if args.smem_ce else False

            opt = OZ.ShardedSplitMuonH(
                model, rank=rank, world=world,
                horizon_b2=bool(args.horizon_b2),
                mom_warm_steps=200,
                emb_wd=float(args.emb_wd),
                aurora_iters=int(args.aurora_iters),
                aurora_min_aspect=float(args.aurora_min_aspect),
                muon_geom=str(args.muon_geom),
                muon_wd=float(args.muon_wd),
                head_wd=float(args.head_wd),
                radial_brake_alpha=float(args.radial_brake_alpha),
                completep_alpha=float(spec["completep_alpha"]),
                completep_base_layers=float(args.completep_base_layers),
                head_row_eq=float(args.head_row_eq),
            )
            if args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()
            rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, args.rope_theta, device)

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
                surf_rows=(model.head_surface_rows if bool(args.use_surf_head) else None),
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
                t_frac_cur: float = 0.0, batch_mult: float = 1.0, lr_ratio_cur: float = 1.0, prof_tag=None,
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
                a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * vf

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
                        if bool(args.unbiased_mtp):
                            _, idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand), k=k2, largest=True, sorted=False)
                            w2_sel = w2_cand.index_select(0, idx2)
                        else:
                            w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                        w2_sum = w2_sel.sum()
                    if lam3_cur > 0.0 and N_loc >= 3:
                        valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                        w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                        k3 = min(mtp_cap, N_loc - 2)
                        if bool(args.unbiased_mtp):
                            _, idx3 = torch.topk(w3_cand + 1e-4 * torch.rand_like(w3_cand), k=k3, largest=True, sorted=False)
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

                if use_direct_leaf:
                    h = model.hidden(
                        ids, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local,
                        bf16_layer_views=opt.bf16_layer_views,
                        w_ve_all_leaf=opt.w_ve_all_leaf,
                    )
                else:
                    h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)
                if args.head_drop > 0.0 and model.training:
                    h = F.dropout(h, p=float(args.head_drop), training=True)
                if do_prof:
                    ev1.record()

                beta_conf_cur = (
                    float(args.conf_beta) * max(0.0, 1.0 - float(t_frac_cur) / max(1e-6, float(args.conf_beta_end)))
                    if float(args.conf_beta) > 0.0 and float(t_frac_cur) < float(args.conf_beta_end)
                    else 0.0
                )
                conf_mask = (
                    (cat_idx != 7).to(torch.uint8)
                    if (beta_conf_cur > 0.0 and bool(args.conf_copy_safe))
                    else None
                )
                loss_main = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True, beta_conf_cur, conf_mask,
                )

                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
                    emb_det = model.embed.weight.detach()
                    if getattr(model, "surface_rows", None) is not None and model.surface_rows.numel() > 0:
                        emb_det = M.compose_surface_vocab(emb_det, model.surface_rows)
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

                fball_cur = (
                    wsd_fball_scale(t_frac_cur, args.fball_final_scale, args.wsd_decay, args.min_lr_frac)
                    if args.muon_geom == "fball_lri"
                    else 1.0
                )
                head_fball_cur = (
                    wsd_fball_scale(t_frac_cur, args.head_fball_scale, args.wsd_decay, args.min_lr_frac)
                    if args.muon_geom == "fball_lri"
                    else 1.0
                )
                emb_wd_scale_cur = (
                    max(0.0, 1.0 - float(t_frac_cur) / max(1e-6, float(args.swa_start)))
                    if bool(args.emb_wd_swa_anneal)
                    else 1.0
                )
                st = opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, lr_ratio=lr_ratio_cur,
                    fball_scale=fball_cur, head_fball_scale=head_fball_cur, emb_wd_scale=emb_wd_scale_cur,
                )

                if mtp_active:
                    if mtp_work is not None:
                        mtp_work.wait()
                    if lr_cur > 0.0:
                        mtp_norm = mtp_flat_buf.norm()
                        mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                        mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                        use_mtp_adamc = bool(args.mtp_adamc) or bool(args.adamc)
                        for grp in mtp_opt.param_groups:
                            grp["lr"] = mtp_lr
                            if use_mtp_adamc:
                                grp["weight_decay"] = mtp_opt.defaults["weight_decay"] * (mtp_lr / max(1e-12, peak_mtp_lr))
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

            # Unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes (CPU init_sd saves ~1.75 GiB HBM)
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
                )
                for _ in range(n_warm):
                    b_warm = warm_loader.next(device)
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                warm_loader.stop()

            model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            del init_sd
            if use_mtp and init_mtp_sd is not None:
                mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
                del init_mtp_sd
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()

            bpe_drop_cfg = None
            if bpe_drop_cfg_base is not None:
                bpe_drop_cfg = dict(bpe_drop_cfg_base)
                bpe_drop_cfg["p_state"] = [float(args.bpe_drop_p)]

            cur_stage_idx = 0
            cur_T, cur_B, cur_end_frac = stages[0]
            base_bt = float(max(1, cur_T * cur_B))
            cur_batch_mult = 1.0
            loader = StageLoader(
                toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=0, start_frac=0.0, bpe_drop_cfg=bpe_drop_cfg, extra_pool=extra_pool,
            )
            if extra_pool is not None:
                poll_extra_shards_ddp(extra_dir, extra_seen_files, extra_pool, rank, use_ddp)
            first_batch = loader.next(device)

            if rank == 0:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                print(
                    f"[setup m{m_idx}] wall={time.perf_counter()-t_wall0:.1f}s "
                    f"L={m_layers} D={m_hidden} mlp={m_mlp_dim} H={m_heads}/{m_kv_heads} "
                    f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"drop=(emb={args.emb_drop},head={args.head_drop}) emb_wd={args.emb_wd}(swa_ann={int(bool(args.emb_wd_swa_anneal))}) swa_k={args.swa_k} "
                    f"geom={args.muon_geom}(mwd={args.muon_wd},hwd={args.head_wd},brk={args.radial_brake_alpha},fb={args.fball_final_scale},hfb={args.head_fball_scale}) "
                    f"aurora={args.aurora_iters} cp_a={spec['completep_alpha']} conf={args.conf_beta}/{args.conf_beta_end}(cs={int(bool(args.conf_copy_safe))}) "
                    f"bpedrop={args.bpe_drop_p}/{args.bpe_drop_end}({args.bpe_drop_mode}) surf=({int(bool(args.use_surface_emb))},{int(bool(args.use_surf_head))},req={args.head_row_eq}) "
                    f"sub10={int(bool(args.sub10))} sub={args.data_subset_frac:.2f} "
                    f"budget={m_budget_s:.1f}s FA3=(glob={fa3_glob},win={fa3_win}) "
                    f"triton_trunk={M.TK._HAS_TRITON} smem_ce={smem_ok} stages={[(t, b, e) for (t, b, e) in stages]}",
                    flush=True,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
            if rank == 0:
                ctrl_t[0] = float(clock.total())
            if use_ddp:
                dist.broadcast(ctrl_t, src=0)
            member_clock0 = float(ctrl_t.item())

            step = 0
            stage_steps = 0
            stage_start_s = 0.0
            total_tokens = 0
            stage_log = []
            elapsed_s = 0.0
            avg_dt = 0.08
            last_sync_step = 0
            last_sync_tot = 0.0

            # Cooldown SWA milestones (triggered strictly inside `if near_boundary:` for bit-identical DDP sync!)
            swa_k = max(0, int(args.swa_k))
            swa_milestones = (
                [float(args.swa_start) + (0.985 - float(args.swa_start)) * (i / max(1, swa_k - 1)) for i in range(swa_k)]
                if swa_k >= 2
                else ([float(args.swa_start)] if swa_k == 1 else [])
            )
            swa_next_i = 0
            swa_acc = None
            swa_n = 0
            # Optional EDM2 continuous-time CPU Power-EMA (Karras et al. 2024; zero GPU VRAM, exact telescoping)
            pema_gammas = [
                float(x.strip()) for x in str(args.pema_gammas).split(",")
                if x.strip() and float(x.strip()) > 0.0
            ]
            pema_n_sched = max(0, int(args.pema_n)) if pema_gammas else 0
            pema_start = max(0.02, min(0.95, float(args.pema_start)))
            pema_origin = (
                float(args.pema_origin)
                if float(args.pema_origin) >= 0.0
                else (max(0.0, pema_start - 0.01) if pema_start >= 0.50 else 0.0)
            )
            pema_milestones = (
                [pema_start + (0.985 - pema_start) * (i / max(1, pema_n_sched - 1)) for i in range(pema_n_sched)]
                if pema_n_sched >= 2
                else ([pema_start] if pema_n_sched == 1 else [])
            )
            pema_next_i = 0
            pema_accs = {}
            pema_t_prev = 0.0
            pema_snaps = 0
            extra_stopped_cd = False
            curve_milestones = (
                [0.25, 0.50, 0.75]
                if (not smoke_mode and bool(val_doc_ids) and bool(args.log_seen_gap))
                else []
            )
            curve_next_i = 0
            val_curve = []
            token_milestones_b = (
                sorted(float(x.strip()) for x in str(args.probe_tokens_b).split(",") if x.strip() and float(x.strip()) > 0.0)
                if (not smoke_mode and bool(val_doc_ids) and args.log_seen_gap)
                else []
            )
            tok_next_i = 0
            token_curve = []
            n_probe_docs = 4 if smoke_mode else int(args.val_probe_docs)
            val_curve_docs = (
                EU._filter_docs_with_args(
                    val_doc_ids, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2), max_windows=1 if smoke_mode else 2,
                )[:n_probe_docs]
                if bool(val_doc_ids) else []
            )
            seen_curve_docs = (
                EU._filter_docs_with_args(
                    seen_probe_docs, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2), max_windows=1 if smoke_mode else 2,
                )[:n_probe_docs]
                if (args.log_seen_gap and bool(seen_probe_docs)) else []
            )
            exp_kept_tokens = max(1e6, float(sel_stats.get("exp_kept_B", 0.35)) * 1e9)

            def _eval_gap_snapshot(tag: str, frac_val: float):
                opt.sync_fp32_to_model()
                model.mark_weights_dirty()
                model.eval()
                u = _eval_static_split_bpb(model, rope_cos, rope_sin, val_curve_docs)
                s = _eval_static_split_bpb(model, rope_cos, rope_sin, seen_curve_docs) if seen_curve_docs else None
                model.train()
                pt = {
                    "tag": tag,
                    "frac": round(float(frac_val), 3),
                    "step": int(step),
                    "tokens_b": round(total_tokens / 1e9, 4),
                    "epochs_est": round(total_tokens / exp_kept_tokens, 3),
                    "clock_s": round(elapsed_s, 1),
                    "val_bpb": round(u["bpb"], 6),
                    "val_synth": round(u["synth_bpb"], 6),
                    "val_copy": round(u["copy_bpb"], 6),
                }
                if s is not None:
                    pt.update({
                        "seen_bpb": round(s["bpb"], 6),
                        "seen_synth": round(s["synth_bpb"], 6),
                        "seen_copy": round(s["copy_bpb"], 6),
                        "mem_gap": round(u["bpb"] - s["bpb"], 6),
                        "synth_gap": round(u["synth_bpb"] - s["synth_bpb"], 6),
                        "copy_gap": round(u["copy_bpb"] - s["copy_bpb"], 6),
                    })
                return pt

            while True:
                step += 1
                stage_steps += 1
                total_tokens += cur_B * cur_T
                batch_cur = first_batch if step == 1 else loader.next(device)
                if step == 1:
                    first_batch = None

                clock.start()

                if m_max_steps > 0:
                    t_frac_sched = (step - 0.5) / float(max(1, m_max_steps))
                else:
                    est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                    t_frac_sched = min(1.0, est_tot / max(1.0, m_budget_s))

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
                    lr_decay_shape=str(args.lr_decay_shape),
                )
                ratio = lr_cur / max(1e-12, peak_lr)
                adam_lr_cur = peak_adam_lr * ratio
                if bpe_drop_cfg is not None:
                    bpe_p_cur = float(args.bpe_drop_p) * max(
                        0.0, 1.0 - t_frac_sched / max(1e-6, float(args.bpe_drop_end))
                    )
                    bpe_drop_cfg["p_state"][0] = bpe_p_cur
                if extra_pool is not None:
                    extra_pool.set_t_frac(t_frac_sched)

                prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
                loss, st = run_step(
                    batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, lr_ratio_cur=ratio, prof_tag=prof_tag,
                )

                go = clock.stop()

                next_swa_frac = swa_milestones[swa_next_i] if swa_next_i < len(swa_milestones) else 2.0
                next_pema_frac = pema_milestones[pema_next_i] if pema_next_i < len(pema_milestones) else 2.0
                hit_tok_ms = (
                    tok_next_i < len(token_milestones_b)
                    and (total_tokens / 1e9) >= token_milestones_b[tok_next_i]
                )
                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (not go)
                    or hit_tok_ms
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (swa_next_i < len(swa_milestones) and t_frac_sched >= next_swa_frac - 0.015)
                    or (pema_next_i < len(pema_milestones) and t_frac_sched >= next_pema_frac - 0.015)
                    or (m_max_steps == 0 and elapsed_s >= max(0.0, m_budget_s - 24.0))
                )
                if near_boundary:
                    if rank == 0:
                        ctrl_t[0] = float(clock.total()) - member_clock0
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_tot = float(ctrl_t.item())
                    if step > last_sync_step:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot

                    # DDP-synchronized Cooldown SWA & optional EDM2 Power-EMA snapshot accumulation on CPU FP32
                    t_sync_frac = (step / float(max(1, m_max_steps))) if m_max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
                    if (
                        extra_pool is not None
                        and not extra_stopped_cd
                        and m_idx == len(member_specs) - 1
                        and float(args.extra_cd_t0_end) <= 1e-6
                        and float(args.extra_cd_t1_end) <= 1e-6
                        and t_sync_frac >= float(args.extra_zero_frac)
                    ):
                        extra_stopped_cd = True
                        if rank == 0 and extra_stop_file:
                            try:
                                open(extra_stop_file, "w").close()
                            except Exception:
                                pass
                    if extra_pool is not None and not extra_stopped_cd:
                        poll_extra_shards_ddp(extra_dir, extra_seen_files, extra_pool, rank, use_ddp)
                    do_swa_snap = swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]
                    do_pema_snap = pema_next_i < len(pema_milestones) and t_sync_frac >= pema_milestones[pema_next_i]
                    if do_swa_snap or do_pema_snap:
                        opt.sync_fp32_to_model()
                        cur_cpu_sd = (
                            {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
                            if rank == 0 else None
                        )
                        if do_swa_snap:
                            if rank == 0:
                                if swa_acc is None:
                                    swa_acc = {k: v.clone() for k, v in cur_cpu_sd.items()}
                                else:
                                    for k, v in cur_cpu_sd.items():
                                        swa_acc[k].add_(v)
                            swa_n += 1
                            while swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]:
                                swa_next_i += 1
                        if do_pema_snap:
                            t_cur = max(1e-4, float(t_sync_frac) - pema_origin)
                            if rank == 0:
                                if not pema_accs:
                                    for g in pema_gammas:
                                        pema_accs[g] = {k: v.clone() for k, v in cur_cpu_sd.items()}
                                else:
                                    ratio = max(1e-6, min(1.0, pema_t_prev / max(t_cur, pema_t_prev + 1e-6)))
                                    for g in pema_gammas:
                                        beta_k = float(ratio ** (g + 1.0))
                                        one_m_b = 1.0 - beta_k
                                        acc_g = pema_accs[g]
                                        for k, v in cur_cpu_sd.items():
                                            acc_g[k].mul_(beta_k).add_(v, alpha=one_m_b)
                            pema_t_prev = max(pema_t_prev, t_cur)
                            pema_snaps += 1
                            while pema_next_i < len(pema_milestones) and t_sync_frac >= pema_milestones[pema_next_i]:
                                pema_next_i += 1
                        del cur_cpu_sd
                    did_curve_here = False
                    cur_gap_pt = None
                    if curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i] and val_curve_docs:
                        cur_gap_pt = _eval_gap_snapshot("wall", t_sync_frac)
                        val_curve.append(cur_gap_pt)
                        did_curve_here = True
                        if rank == 0:
                            print(f"[curve m{m_idx}] {cur_gap_pt}", flush=True)
                        while curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i]:
                            curve_next_i += 1
                    if hit_tok_ms and val_curve_docs:
                        pt_tok = (
                            dict(cur_gap_pt, tag=f"tok_{token_milestones_b[tok_next_i]:.2f}B")
                            if did_curve_here and cur_gap_pt is not None
                            else _eval_gap_snapshot(f"tok_{token_milestones_b[tok_next_i]:.2f}B", t_sync_frac)
                        )
                        token_curve.append(pt_tok)
                        if rank == 0:
                            print(f"[tok_curve m{m_idx}] {pt_tok}", flush=True)
                        while tok_next_i < len(token_milestones_b) and (total_tokens / 1e9) >= token_milestones_b[tok_next_i]:
                            tok_next_i += 1
                else:
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

                if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0 = max(0.0, float(clock.total()) - member_clock0)
                    stg_dt = max(1e-6, tot_r0 - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    nr_mean, dead_frac = opt.norm_ratio_summary()
                    hnr = float(torch.linalg.vector_norm(opt.head_act.float()).item()) / max(1e-12, float(opt.head_init_norm))
                    bpe_str = f" bped={bpe_drop_cfg['p_state'][0]:.3f}" if bpe_drop_cfg is not None else ""
                    ext_str = ""
                    if extra_pool is not None:
                        ep0, ep1 = extra_pool.current_probs()
                        esum = extra_pool.summary()
                        ext_str = f" ext=({ep0:.2f},{ep1:.2f}|r:{esum['t0_ready_M']:.0f}/{esum['t1_ready_M']:.0f}M)"
                    print(
                        f"m{m_idx} step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                        f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f}) "
                        f"nr={nr_mean:.3f} hnr={hnr:.3f} dead={dead_frac:.3f}{bpe_str}{ext_str}",
                        flush=True,
                    )

                stop_wall = (m_max_steps == 0 and elapsed_s >= m_budget_s)
                if not go or stop_wall or (m_max_steps > 0 and step >= m_max_steps):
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

                t_frac_next = (step / float(max(1, m_max_steps))) if m_max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
                if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                    if m_max_steps == 0 and not near_boundary:
                        if rank == 0:
                            ctrl_t[0] = float(clock.total()) - member_clock0
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t.item())
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        t_frac_next = elapsed_s / max(1.0, m_budget_s)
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
                        cur_stage_idx += 1
                        cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                        if cur_stage_idx == len(stages) - 1 and m_cd_resampler is not None:
                            active_resampler[0] = m_cd_resampler
                            epoch_cache.pop((cur_T, ep_next), None)
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_start_s = elapsed_s
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next, bpe_drop_cfg=bpe_drop_cfg, extra_pool=extra_pool,
                        )
                        if rank == 0:
                            print(
                                f"[m{m_idx} stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                                flush=True,
                            )

            loader.stop()
            loader = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train_done = max(0.0, float(clock.total()) - member_clock0) if rank == 0 else elapsed_s

            del ce_ws
            if mtp_ws is not None:
                del mtp_ws
            if device.type == "cuda":
                torch.cuda.empty_cache()

            model.eval()
            opt.sync_fp32_to_model()
            final_nr, final_dead = opt.norm_ratio_summary()
            model.mark_weights_dirty()

            # Free ZeRO-1 optimizer buffers before post-training calibration to maximize HBM headroom
            del opt
            if mtp_mod is not None:
                del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Compute final seen-vs-unseen decomposed gap (and reuse unseen BPB for SWA gate!)
            final_gap = None
            swa_gap = None
            final_per_doc = []
            swa_per_doc = []
            if bool(val_doc_ids) and not smoke_mode:
                val_sub = EU._filter_docs_with_args(
                    val_doc_ids, cats_mmap, offs,
                    int(model.c["seq_len"]), max(1, int(model.c["seq_len"]) // 2), max_windows=2,
                )[:max(int(args.val_probe_docs), len(val_doc_ids))]
            else:
                val_sub = list(val_curve_docs)
            if not val_sub and val_doc_ids:
                val_sub = val_doc_ids[: (4 if smoke_mode else int(args.val_probe_docs))]
            if bool(args.temp_cal) and len(val_sub) >= 8:
                val_sel = val_sub[0::2]
                val_tau = val_sub[1::2]
            else:
                val_sel = list(val_sub)
                val_tau = list(val_sub)
            if val_sel:
                u_fin = _eval_static_split_bpb(model, rope_cos, rope_sin, val_sel, collect_per_doc=True)
                final_per_doc = u_fin.get("per_doc", [])
                s_fin = (
                    _eval_static_split_bpb(model, rope_cos, rope_sin, seen_curve_docs)
                    if (seen_curve_docs and bool(args.log_seen_gap))
                    else None
                )
                final_gap = {
                    "tag": "final",
                    "step": int(step),
                    "tokens_b": round(total_tokens / 1e9, 4),
                    "epochs_est": round(total_tokens / exp_kept_tokens, 3),
                    "clock_s": round(t_train_done, 1),
                    "n_val_docs": len(final_per_doc),
                    "val_bpb": round(u_fin["bpb"], 6),
                    "val_synth": round(u_fin["synth_bpb"], 6),
                    "val_copy": round(u_fin["copy_bpb"], 6),
                    "norm_ratio": round(float(final_nr), 4),
                    "dead_frac": round(float(final_dead), 4),
                }
                if s_fin is not None:
                    final_gap.update({
                        "seen_bpb": round(s_fin["bpb"], 6),
                        "seen_synth": round(s_fin["synth_bpb"], 6),
                        "seen_copy": round(s_fin["copy_bpb"], 6),
                        "mem_gap": round(u_fin["bpb"] - s_fin["bpb"], 6),
                        "synth_gap": round(u_fin["synth_bpb"] - s_fin["synth_bpb"], 6),
                        "copy_gap": round(u_fin["copy_bpb"] - s_fin["copy_bpb"], 6),
                    })
                if rank == 0:
                    print(f"[final_gap m{m_idx}] {final_gap}", flush=True)

            # Auto-gated Cooldown Checkpoint Selector: final vs swa vs blend50 vs swa_sph07 vs swa_sph (+ optional EDM2 pema)
            swa_info = {"enabled": False, "n_snaps": int(swa_n), "pema_snaps": int(pema_snaps), "choice": "final"}
            if (swa_n >= 1 or pema_snaps >= 1) and val_sel:
                def _retract_frob_sphere(sd_avg: dict, sd_ref: dict, alpha: float = 1.0) -> dict:
                    out_sd = {}
                    a = float(alpha)
                    for k, v_fin in sd_ref.items():
                        w_avg = sd_avg[k]
                        if w_avg.ndim == 2 and w_avg.numel() > 0 and k != "embed.weight":
                            fn_fin = float(torch.linalg.matrix_norm(v_fin.float()).item())
                            fn_avg = float(torch.linalg.matrix_norm(w_avg.float()).item())
                            if fn_fin > 1e-8 and fn_avg > 1e-8:
                                w_avg = w_avg * ((fn_fin / fn_avg) ** a)
                        out_sd[k] = w_avg
                    return out_sd

                def _load_and_bcast(sd_cpu_obj):
                    if rank == 0:
                        cur_sd = model.state_dict()
                        model.load_state_dict({k: v.to(device=device, dtype=cur_sd[k].dtype) for k, v in sd_cpu_obj.items()})
                    if use_ddp and world > 1:
                        for p in model.parameters():
                            dist.broadcast(p.data, src=0)
                    model.mark_weights_dirty()

                bpb_final = float(final_gap["val_bpb"])
                final_sd_backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if rank == 0 else None
                cand_sds = {"final": final_sd_backup}
                cands = []
                cand_bpbs = {"bpb_final": round(bpb_final, 6)}

                if swa_n >= 1:
                    if rank == 0 and swa_acc is not None:
                        for k, v in final_sd_backup.items():
                            swa_acc[k].add_(v.float())
                        swa_n_tot = swa_n + 1
                        swa_sd_cpu = {k: (v / float(swa_n_tot)) for k, v in swa_acc.items()}
                        blend_sd_cpu = {
                            k: (0.5 * final_sd_backup[k].float() + 0.5 * swa_sd_cpu[k].float())
                            for k in final_sd_backup
                        }
                        sph05_sd_cpu = _retract_frob_sphere(swa_sd_cpu, final_sd_backup, alpha=0.5)
                        sph07_sd_cpu = _retract_frob_sphere(swa_sd_cpu, final_sd_backup, alpha=0.7)
                        sph_sd_cpu = _retract_frob_sphere(swa_sd_cpu, final_sd_backup, alpha=1.0)
                    else:
                        swa_sd_cpu = blend_sd_cpu = sph05_sd_cpu = sph07_sd_cpu = sph_sd_cpu = None
                    for cname, csd in (
                        ("swa", swa_sd_cpu),
                        ("blend50", blend_sd_cpu),
                        ("swa_sph05", sph05_sd_cpu),
                        ("swa_sph07", sph07_sd_cpu),
                        ("swa_sph", sph_sd_cpu),
                    ):
                        _load_and_bcast(csd)
                        u_c = _eval_static_split_bpb(model, rope_cos, rope_sin, val_sel, collect_per_doc=True)
                        b_c = float(u_c["bpb"])
                        cands.append((cname, b_c, u_c))
                        cand_sds[cname] = csd
                        cand_bpbs[f"bpb_{cname}"] = round(b_c, 6)

                if pema_snaps >= 1 and pema_gammas:
                    t_fin = max(1.0 - pema_origin, pema_t_prev + 1e-4)
                    ratio_fin = max(1e-6, min(1.0, pema_t_prev / t_fin))
                    for g in pema_gammas:
                        gtag = f"{g:g}".replace(".", "p")
                        if rank == 0 and g in pema_accs:
                            beta_fin = float(ratio_fin ** (g + 1.0))
                            one_m_b = 1.0 - beta_fin
                            acc_g = pema_accs[g]
                            for k, v_fin in final_sd_backup.items():
                                acc_g[k].mul_(beta_fin).add_(v_fin.float(), alpha=one_m_b)
                            pema_sd_cpu = acc_g
                            sph05_pema_sd_cpu = _retract_frob_sphere(pema_sd_cpu, final_sd_backup, alpha=0.5)
                            sph07_pema_sd_cpu = _retract_frob_sphere(pema_sd_cpu, final_sd_backup, alpha=0.7)
                            sph_pema_sd_cpu = _retract_frob_sphere(pema_sd_cpu, final_sd_backup, alpha=1.0)
                        else:
                            pema_sd_cpu = sph05_pema_sd_cpu = sph07_pema_sd_cpu = sph_pema_sd_cpu = None
                        for cname, csd in (
                            (f"pema_{gtag}", pema_sd_cpu),
                            (f"sph05_pema_{gtag}", sph05_pema_sd_cpu),
                            (f"sph07_pema_{gtag}", sph07_pema_sd_cpu),
                            (f"sph_pema_{gtag}", sph_pema_sd_cpu),
                        ):
                            _load_and_bcast(csd)
                            u_c = _eval_static_split_bpb(model, rope_cos, rope_sin, val_sel, collect_per_doc=True)
                            b_c = float(u_c["bpb"])
                            cands.append((cname, b_c, u_c))
                            cand_sds[cname] = csd
                            cand_bpbs[f"bpb_{cname}"] = round(b_c, 6)

                best_choice = "final"
                best_bpb = bpb_final
                best_u = None
                if cands:
                    cand_name, cand_bpb, cand_u = min(cands, key=lambda x: x[1])
                    if cand_bpb < bpb_final - 1e-4:
                        best_choice = cand_name
                        best_bpb = cand_bpb
                        best_u = cand_u

                use_swa = best_choice != "final"
                last_eval_name = cands[-1][0] if cands else "final"
                if best_choice != last_eval_name:
                    _load_and_bcast(cand_sds[best_choice])

                if use_swa:
                    swa_per_doc = best_u.get("per_doc", [])
                    s_swa = (
                        _eval_static_split_bpb(model, rope_cos, rope_sin, seen_curve_docs)
                        if (seen_curve_docs and bool(args.log_seen_gap))
                        else None
                    )
                    swa_gap = {
                        "tag": best_choice,
                        "val_bpb": round(best_u["bpb"], 6),
                        "val_synth": round(best_u["synth_bpb"], 6),
                        "val_copy": round(best_u["copy_bpb"], 6),
                    }
                    if s_swa is not None:
                        swa_gap.update({
                            "seen_bpb": round(s_swa["bpb"], 6),
                            "seen_synth": round(s_swa["synth_bpb"], 6),
                            "seen_copy": round(s_swa["copy_bpb"], 6),
                            "mem_gap": round(best_u["bpb"] - s_swa["bpb"], 6),
                            "synth_gap": round(best_u["synth_bpb"] - s_swa["synth_bpb"], 6),
                            "copy_gap": round(best_u["copy_bpb"] - s_swa["copy_bpb"], 6),
                        })
                    if rank == 0:
                        print(f"[swa_gap m{m_idx}] {swa_gap}", flush=True)
                swa_info = {
                    "enabled": bool(use_swa),
                    "choice": best_choice,
                    "n_snaps": int(swa_n + (1 if swa_n >= 1 else 0)),
                    "pema_snaps": int(pema_snaps + (1 if pema_snaps >= 1 else 0)),
                    "n_val_sel": len(val_sel),
                    **cand_bpbs,
                    "gain": round(bpb_final - best_bpb, 6),
                }
                if rank == 0:
                    cand_str = " ".join(f"{k.replace('bpb_', '')}={v:.5f}" for k, v in cand_bpbs.items())
                    print(
                        f"[swa m{m_idx}] {cand_str} choice={best_choice} gain={bpb_final - best_bpb:+.5f}",
                        flush=True,
                    )
                del swa_acc, pema_accs, cand_sds, final_sd_backup

            # Compile away SurfaceEmbeddings / SurfHead into standard weights (zero inference overhead)
            model.fold_surface_rows()

            # Optional pure-static folded `1/tau*` output-head temperature calibration on disjoint `val_tau` (0.000s eval overhead)
            temp_cal_info = {"enabled": False, "tau": 1.0, "gain": 0.0}
            if bool(args.temp_cal) and val_tau:
                taus = [round(0.88 + 0.01 * i, 4) for i in range(33)]  # [0.88 .. 1.20], includes 1.00 at idx 12
                tau1_idx = taus.index(1.0)
                n_tau = len(taus)
                pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int64)
                T_w = int(model.c["seq_len"])
                stride = max(1, T_w // 2)
                max_w = 1 if smoke_mode else 2
                all_wins = []
                for d in val_tau:
                    lo, hi = int(offs[int(d), 0]), int(offs[int(d), 1])
                    nw = 0
                    for w_lo, w_hi, sc_start in EU._iter_doc_windows(lo, hi, T_w, stride):
                        if nw >= max_w:
                            break
                        if w_hi - w_lo >= 2:
                            all_wins.append((w_lo, w_hi, sc_start))
                        nw += 1
                my_wins = all_wins[rank::world]
                nll_tau = torch.zeros(n_tau + 1, dtype=torch.float64, device=device)
                W_cal = model.lm_head.weight.detach()
                with torch.no_grad():
                    for w_lo, w_hi, sc_start in my_wins:
                        ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
                        cats_np = np.asarray(cats_mmap[w_lo:w_hi], dtype=np.uint8)
                        tgt_cats = cats_np[1:]
                        mask_np = (tgt_cats == 6) | (tgt_cats == 7)
                        if sc_start > 0:
                            mask_np[: max(0, sc_start - 1)] = False
                        sel = np.flatnonzero(mask_np)
                        if sel.size > 0:
                            ids_t = torch.from_numpy(ids_np).to(device)
                            cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_t.unsqueeze(0), eos_id=ctok.eos_id)
                            cos = rope_cos.index_select(0, pos_ids)
                            sin = rope_sin.index_select(0, pos_ids)
                            lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                            sloc = (~dk) | (ids_t == eot_id) if eot_id >= 0 else (~dk)
                            h = model.hidden(ids_t, cos, sin, dk, cu, max(1, int(ids_t.numel())), log_pos=lp, sink_local=sloc)
                            sel_t = torch.from_numpy(sel.astype(np.int64)).to(device)
                            h_sel = h.index_select(0, sel_t)
                            tgt_sel = ids_t.index_select(0, sel_t + 1)
                            lg_sel = (h_sel @ W_cal.to(h_sel.dtype).t()).float()
                            for ti, tau_v in enumerate(taus):
                                nll_tau[ti] += F.cross_entropy(lg_sel * (1.0 / tau_v), tgt_sel, reduction="sum").double()
                            nll_tau[n_tau] += float(pb_lens[ids_np[sel + 1]].sum())
                if use_ddp and world > 1:
                    dist.all_reduce(nll_tau, op=dist.ReduceOp.SUM)
                tot_b = float(nll_tau[n_tau].item())
                if tot_b > 0:
                    ln2 = math.log(2.0)
                    bpbs = [float(nll_tau[i].item()) / (tot_b * ln2) for i in range(n_tau)]
                    bpb_1 = bpbs[tau1_idx]  # tau == 1.00
                    bi = int(min(range(n_tau), key=lambda i: bpbs[i]))
                    best_tau = float(taus[bi])
                    gain_tau = bpb_1 - bpbs[bi]
                    if gain_tau > 1e-4 and abs(best_tau - 1.0) > 1e-6:
                        model.lm_head.weight.data.mul_(1.0 / best_tau)
                        model.mark_weights_dirty()
                        temp_cal_info = {
                            "enabled": True,
                            "tau": round(best_tau, 4),
                            "n_val_tau": len(val_tau),
                            "bpb_1": round(bpb_1, 6),
                            "bpb_cal": round(bpbs[bi], 6),
                            "gain": round(gain_tau, 6),
                        }
                    else:
                        temp_cal_info = {
                            "enabled": False,
                            "tau": 1.0,
                            "n_val_tau": len(val_tau),
                            "bpb_1": round(bpb_1, 6),
                            "best_tau_raw": round(best_tau, 4),
                            "gain": round(gain_tau, 6),
                        }
                    if rank == 0:
                        print(f"[temp_cal m{m_idx}] {temp_cal_info}", flush=True)

            # Save pure-static member weights cleanly on rank 0
            w_file = "model.pt" if n_ens == 1 else f"model_{m_idx}.pt"
            if rank == 0:
                torch.save(model.state_dict(), os.path.join(args.out, w_file))

            del model, rope_cos, rope_sin
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if use_ddp:
                dist.barrier()

            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            return {
                "idx": m_idx,
                "model": mcfg,
                "weights_file": w_file,
                "summary": {
                    "steps": int(step),
                    "total_tokens": int(total_tokens),
                    "clock_s": round(t_train_done, 3),
                    "mean_step_s": round(mean_step_s, 5),
                    "tokens_per_s": int(round(overall_tok_s)),
                    "stages": stage_log,
                    "smem_ce": bool(smem_ok),
                    "ce_chunk": int(ce_chunk_eff),
                    "swa": swa_info,
                    "temp_cal": temp_cal_info,
                    "val_curve": val_curve,
                    "token_curve": token_curve,
                    "final_gap": final_gap,
                    "swa_gap": swa_gap,
                    "final_per_doc": final_per_doc,
                    "swa_per_doc": swa_per_doc,
                    "groupb_cfg": {
                        "sub10": bool(args.sub10),
                        "data_subset_frac": float(args.data_subset_frac),
                        "completep_alpha": float(spec["completep_alpha"]),
                        "completep_base_layers": float(args.completep_base_layers),
                        "aurora_iters": int(args.aurora_iters),
                        "aurora_min_aspect": float(args.aurora_min_aspect),
                        "muon_geom": str(args.muon_geom),
                        "muon_wd": float(args.muon_wd),
                        "head_wd": float(args.head_wd),
                        "radial_brake_alpha": float(args.radial_brake_alpha),
                        "fball_final_scale": float(args.fball_final_scale),
                        "head_fball_scale": float(args.head_fball_scale),
                        "emb_wd_swa_anneal": bool(args.emb_wd_swa_anneal),
                        "conf_beta": float(args.conf_beta),
                        "conf_beta_end": float(args.conf_beta_end),
                        "conf_copy_safe": bool(args.conf_copy_safe),
                        "use_surface_emb": bool(args.use_surface_emb),
                        "use_surf_head": bool(args.use_surf_head),
                        "head_row_eq": float(args.head_row_eq),
                        "cal_temp": bool(args.cal_temp),
                        "bpe_drop_p": float(args.bpe_drop_p),
                        "bpe_drop_end": float(args.bpe_drop_end),
                        "bpe_drop_mode": str(args.bpe_drop_mode),
                        "extra_mode": str(args.extra_mode),
                        "extra_norm_v3": bool(args.extra_norm_v3),
                        "extra_r01_gate": bool(args.extra_r01_gate),
                        "extra_r2_keep": float(args.extra_r2_keep),
                        "use_system_macros": bool(args.use_system_macros),
                        "golden_part_tile": bool(args.golden_part_tile),
                        "multipass_full_win": bool(args.multipass_full_win),
                        "eff_one_win": bool(eff_one_win),
                        "ctx_homo_conj": bool(args.ctx_homo_conj),
                        "unbiased_mtp": bool(args.unbiased_mtp),
                        "mtp_adamc": bool(bool(args.mtp_adamc) or bool(args.adamc)),
                        "lr_decay_shape": str(args.lr_decay_shape),
                        "cd_res0_rel": float(args.cd_res0_rel),
                        "adamc": bool(args.adamc),
                        "temp_cal": bool(args.temp_cal),
                    },
                },
            }

        # Train 1 or 2 shared-tokenizer members sequentially
        member_results = []
        for spec in member_specs:
            member_results.append(train_one_member(spec))

        # Pure-static temperature & ensemble weight calibration on unseen-repo holdout docs
        ens_weights = [1.0 / n_ens] * n_ens
        ens_temps = [1.0] * n_ens
        ens_info = {"enabled": False}

        need_runner = (n_ens >= 2 or bool(args.cal_temp)) and bool(val_doc_ids)
        if need_runner:
            if rank == 0:
                print(f"[post] loading static runner for ens={n_ens} cal_temp={bool(args.cal_temp)} (wall={time.perf_counter()-t_wall0:.1f}s)...", flush=True)
            models_inf = []
            for mr in member_results:
                m_i = M.MHGAU(mr["model"]).to(device)
                m_i.load_state_dict(torch.load(os.path.join(args.out, mr["weights_file"]), map_location=device))
                m_i.eval()
                models_inf.append(m_i)

            runner = M._M(
                models_inf[0], ctok, device, T_final,
                extra_models=models_inf[1:] if len(models_inf) > 1 else None,
                ens_weights=ens_weights,
                ens_temps=ens_temps,
            )

            ens_weights, ens_temps, ens_info = EU.calibrate_ensemble_weights(
                runner, ctok, toks, cats_mmap, offs, val_doc_ids,
                rank=rank, world=world, smoke_mode=smoke_mode,
                cal_temp=bool(args.cal_temp),
            )
            runner.ens_weights = list(ens_weights)
            runner.ens_temps = list(ens_temps)

            del runner, models_inf
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if rank == 0:
            m0 = member_results[0]
            cfg_out = {
                "model": m0["model"],
                "tokenizer_path": tok_src_path,
                "train_summary": {
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "tok_fit_s": round(t_tok_fit, 2),
                    "retok_s": round(retok_stats["retok_s"], 2),
                    "pretag_s": round(pretag_s, 2),
                    "meta_s": round(meta_s, 2),
                    "triton_trunk": bool(M.TK._HAS_TRITON),
                    "conj_stats": conj_stats,
                    "selection": sel_stats,
                    "extra": extra_pool.summary() if extra_pool is not None else {"mode": "off"},
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                    "members": [mr["summary"] for mr in member_results],
                    "ensemble_cal": ens_info,
                },
            }
            if n_ens >= 2:
                cfg_out["ensemble"] = {
                    "weights": [float(w) for w in ens_weights],
                    "temps": [float(t) for t in ens_temps],
                    "members": [
                        {
                            "model": mr["model"],
                            "weights_file": mr["weights_file"],
                        }
                        for mr in member_results
                    ],
                }
            elif len(ens_temps) >= 1 and float(ens_temps[0]) != 1.0:
                cfg_out["temp"] = float(ens_temps[0])
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            tot_steps = sum(mr["summary"]["steps"] for mr in member_results)
            tot_toks = sum(mr["summary"]["total_tokens"] for mr in member_results)
            print(
                f"[done] ensemble={n_ens} total_steps={tot_steps} total_toks={tot_toks/1e9:.3f}B "
                f"wall={time.perf_counter()-t_wall0:.1f}s ens={ens_info}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if rank == 0 and extra_stop_file:
            try:
                with open(extra_stop_file, "w", encoding="utf-8") as f_st:
                    f_st.write("stop\n")
            except Exception:
                pass
        if rank == 0 and extra_proc is not None:
            try:
                extra_proc.wait(timeout=10.0)
            except Exception:
                try:
                    extra_proc.terminate()
                    extra_proc.wait(timeout=5.0)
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
        _cleanup_retok_dir(retok_tmp_dir, rank)
        _cleanup_retok_dir(extra_dir, rank)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()
