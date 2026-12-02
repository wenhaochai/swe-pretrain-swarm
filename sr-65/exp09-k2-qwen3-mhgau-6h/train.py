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
try:
    import extra_stream as ES
except ImportError:
    ES = None
try:
    import inkling_model as IM
except ImportError:
    IM = None
import model as M
import optim_muonh as OMH
import optim_zero1 as OZ
import qwen3_model as QM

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
    ap.add_argument("--arch", type=str, default="qwen3_kvsconv_ve_softcap", choices=["qwen3_kvsconv_ve_softcap", "inkling2", "mhgau"])
    ap.add_argument("--lr_mult", type=float, default=0.85)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--full_attn_every", type=int, default=4)
    ap.add_argument("--num_ve_tables", type=int, default=5)
    ap.add_argument("--use_sconv", type=int, default=1)
    ap.add_argument("--logit_softcap", type=int, default=1)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,8192,2048,-1")
    ap.add_argument("--rope_theta", type=float, default=500000.0)
    ap.add_argument("--layers", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=64)
    # Inkling 2 Mini looped K/V short-conv + RelLagBias + Block AttnRes hyperparameters
    ap.add_argument("--ink_loop_start", type=int, default=3)
    ap.add_argument("--ink_loop_end", type=int, default=9)
    ap.add_argument("--ink_n_loops", type=int, default=3)
    ap.add_argument("--ink_sliding_window", type=int, default=1024)
    ap.add_argument("--ink_rel_extent", type=int, default=1024)
    ap.add_argument("--ink_d_rel", type=int, default=16)
    ap.add_argument("--ink_attn_res_block", type=int, default=3)
    ap.add_argument("--ink_message_gate_dim", type=int, default=24)
    ap.add_argument("--ink_sconv", type=int, default=4)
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
    ap.add_argument("--stage1_end", type=float, default=0.25)
    ap.add_argument("--stage2_end", type=float, default=0.72)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.75)
    ap.add_argument("--min_lr_frac", type=float, default=0.01)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # TM-SARS (Target-Matched Stratified Anti-Repetition Sampling, cf. sr-43 #0c937d7) + Jittered Multi-Window Tiling
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=0)
    ap.add_argument("--ctx_warmup", type=int, default=4096)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.92)
    ap.add_argument("--repo_alpha", type=float, default=0.25)
    ap.add_argument("--res0_rel", type=float, default=0.75)
    ap.add_argument("--dup_rel", type=float, default=0.35)
    ap.add_argument("--meta_timeout_s", type=float, default=280.0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--use_sys_macro", type=int, default=1)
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
    ap.add_argument("--anneal_min", type=float, default=0.40)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Speedrun Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--dyn_eval", type=int, default=0)
    ap.add_argument("--dyn_holdout_docs", type=int, default=48)
    ap.add_argument("--train_probe_docs", type=int, default=32)
    ap.add_argument("--dyn_chunk", type=int, default=128)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    # Per Owner 14:00 UTC Rule 1: copy/pointer/TTT modules OFF by default (zero inference overhead)
    ap.add_argument("--use_pointer", type=int, default=0)
    ap.add_argument("--pointer_iters", type=int, default=128)
    ap.add_argument("--pointer_holdout_docs", type=int, default=160)
    ap.add_argument("--use_rendercopy", type=int, default=0)
    ap.add_argument("--rc_fit_docs", type=int, default=48)
    ap.add_argument("--use_post_temp", type=int, default=0)
    ap.add_argument("--use_deep_ttt", type=int, default=0)
    ap.add_argument("--use_sph_dyn", type=int, default=0)
    ap.add_argument("--ttt_max_score_s", type=float, default=620.0)
    ap.add_argument("--wd_emb", type=float, default=0.006)
    ap.add_argument("--head_dropout", type=float, default=0.0)
    ap.add_argument("--emb_dropout", type=float, default=0.0)
    ap.add_argument("--neftune_eta", type=float, default=0.06)
    ap.add_argument("--drop_anneal_start", type=float, default=0.65)
    ap.add_argument("--extra_mix", type=float, default=0.60)
    ap.add_argument("--extra_subsets", type=str, default="b4,b3,c8,a,c12,c11")
    ap.add_argument("--extra_resolved_only", type=int, default=1)
    ap.add_argument("--extra_anneal_start", type=float, default=0.55)
    ap.add_argument("--extra_anneal_end", type=float, default=0.80)
    ap.add_argument("--extra_role_gate", type=int, default=1)
    ap.add_argument("--stage3_b_mult", type=int, default=1)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_wide_start_frac", type=float, default=0.80)
    ap.add_argument("--swa_start_frac", type=float, default=0.90)
    ap.add_argument("--swa_every", type=int, default=4)
    ap.add_argument("--synth_prior", type=int, default=0)
    ap.add_argument(
        "--ensemble_specs",
        type=str,
        default=json.dumps([
            {
                "name": "m0_qwen3_deep24",
                "weight_time": 0.50,
                "seed_offset": 0,
                "arch": "qwen3_kvsconv_ve_softcap",
                "layers": 24,
                "hidden": 1024,
                "mlp_dim": 3072,
                "heads": 16,
                "kv_heads": 4,
                "head_dim": 64,
                "rope_dim": 64,
                "num_ve_tables": 5,
                "lr_mult": 0.85,
                "extra_mix": 0.60,
                "extra_anneal_start": 0.55,
                "extra_anneal_end": 0.80,
                "neftune_eta": 0.06,
                "wd_emb": 0.006,
                "use_surface_emb": 1,
                "use_surf_head": 1,
                "use_swa": 1,
            },
            {
                "name": "m1_mhgau_deep24",
                "weight_time": 0.50,
                "seed_offset": 101,
                "arch": "mhgau",
                "layers": 24,
                "hidden": 1024,
                "mlp_dim": 2048,
                "heads": 16,
                "kv_heads": 16,
                "gate_groups": 2,
                "head_dim": 64,
                "rope_dim": 32,
                "window_schedule": "1024,2048,4096,8192,2048,-1",
                "lr_mult": 1.0,
                "extra_mix": 0.60,
                "extra_anneal_start": 0.55,
                "extra_anneal_end": 0.80,
                "neftune_eta": 0.06,
                "wd_emb": 0.006,
                "use_surface_emb": 1,
                "use_surf_head": 1,
                "use_swa": 1,
            },
        ]),
    )
    ap.add_argument("--target_train_wall", type=float, default=20700.0)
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
re_lang = re.compile(rb'"language"\s*:\s*"([^"]*)"')
re_src = re.compile(rb'"task_source"\s*:\s*"([^"]*)"')

def iter_chunks(file_path):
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
    ml = re_lang.search(hdr)
    ms = re_src.search(hdr)
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    lk = ml.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if ml else ""
    sk = ms.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if ms else ""
    rows.append(f"{rv}\t{rk}\t{ik}\t{lk}\t{sk}\n")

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
                lk = str(d.get("language") or "").replace("\t", " ").replace("\n", " ")
                sk = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ")
                rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\t{sk}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        lk = str(d.get("language") or "").replace("\t", " ").replace("\n", " ")
        sk = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ")
        rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\t{sk}\n")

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
                        if len(parts) >= 4:
                            langs[n_read] = parts[3]
                        if len(parts) >= 5:
                            srcs[n_read] = parts[4]
                    n_read += 1
            if n_read != self.expected_n:
                self.error = f"count_mismatch:{n_read}!={self.expected_n}"
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts, langs, srcs)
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
        self.bos_id = spec_s.get("<|begin_of_text|>", M.BOS_ID)
        self.eos_id = spec_s.get("<|end_of_text|>", M.EOS_ID)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]
        # Group D packed-byte Arrow gather (sr-54/source-decode, 3.72x faster bit-exact decode)
        self._pa_table = None
        self._pa = None
        self._pc = None
        self._pa_refs = None
        try:
            from itertools import accumulate
            import pyarrow as _pa
            import pyarrow.compute as _pc
            _offs = np.fromiter(accumulate(map(len, pb), initial=0), dtype=np.int64)
            _blob = b"".join(pb)
            self._pa_refs = (_offs, _blob)
            self._pa_table = _pa.Array.from_buffers(
                _pa.large_binary(), len(pb), [None, _pa.py_buffer(_offs), _pa.py_buffer(_blob)]
            )
            self._pa = _pa
            self._pc = _pc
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
            _pa = self._pa
            idx = np.ascontiguousarray(toks[lo:hi], dtype=np.uint32)
            keys = _pa.Array.from_buffers(_pa.uint32(), len(idx), [None, _pa.py_buffer(idx)])
            values = self._pc.take(self._pa_table, keys, boundscheck=True)
            _, offsets, data = values.buffers()
            end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
            if end == 0 or data is None:
                return "", has_bos, has_eos
            return str(memoryview(data)[:end], "utf-8", "replace"), has_bos, has_eos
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

    # Train-only lossless recurring system-prompt macro discovery (sr-53/system-body-token@d0609844)
    bodies = []
    scan_idxs = cand_idxs[:min(128, len(cand_idxs))]
    if use_sys_macro and src_dec.eot_id is not None and scan_idxs:
        sys_counts = collections.Counter()
        for idx in scan_idxs:
            lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[lo:min(hi, lo + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, lo, lo + int(ends[0]))
                if pref.startswith(M.SYSTEM_HEADER):
                    body = pref[len(M.SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        sys_counts[body] += 1
        bodies = [body for body, n in sys_counts.most_common(4) if n >= 4]

    chunks = []
    for s in texts:
        sc = s
        for b_sys in bodies:
            if b_sys in sc:
                sc = sc.replace(b_sys, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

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

    system_bodies_map = {}
    for body in bodies:
        system_bodies_map[body] = nxt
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
        system_bodies=system_bodies_map,
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
    )

    verify_texts = list(texts[:min(8, len(texts))])
    if bodies:
        verify_texts.append("<|begin_of_text|>" + M.SYSTEM_HEADER + bodies[0] + "<|eot_id|>hello")
    for s in verify_texts:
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


def _encode_one_native(ctok: M.CopyTikTok, text: str):
    """Bit-exact native uint32 array encoding via tiktoken.encode_to_numpy preserving system-body macros."""
    prefix, rest = ctok._split_system(text)
    enc_np = getattr(ctok._enc, "encode_to_numpy", None)
    if enc_np is not None:
        try:
            tail = enc_np(rest, allowed_special="all")
            if prefix:
                return np.concatenate((np.asarray(prefix, dtype=tail.dtype), tail))
            return tail
        except UnicodeEncodeError:
            pass
    return ctok.encode(text)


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
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))
    enc_fn = partial(_encode_one_native, ctok)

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
                with ThreadPoolExecutor(max_workers=threads_per_rank) as cal_pool:
                    list(cal_pool.map(enc_fn, cal_texts))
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
        except Exception as _e:
            import traceback
            traceback.print_exc()
            meta = [None, 0, 0.0, repr(_e)]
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

    with open(shard_path, "wb") as f_sh, ThreadPoolExecutor(max_workers=threads_per_rank) as enc_pool:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = my_docs[i0:i0 + bs_enc]
            texts = []
            flags = []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                texts.append(s)
                flags.append((hb, he))
            enc_list = list(enc_pool.map(enc_fn, texts))
            parts = []
            for ids, (hb, he) in zip(enc_list, flags):
                n_ids = len(ids)
                n_i = n_ids + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if n_ids:
                    arr[pos:pos + n_ids] = ids
                    pos += n_ids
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
        # sr-56/span-role-tagger@7614aa5: token-ID <think> prefix skip + searchsorted span slicing (bitwise-exact)
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.lf_id = tok.token_to_id("\n")
        self._slow_lt = np.array([(not p) or (b"<" in p) for p in tok.pb], dtype=bool)

    def _think_prefix(self, body: np.ndarray) -> int:
        if self.think_open is None or self.think_close is None or len(body) == 0:
            return 0
        i = int(body[0] == self.lf_id) if self.lf_id is not None else 0
        if len(body) <= i or body[i] != self.think_open:
            return 0
        close = np.flatnonzero(body[i + 1:] == self.think_close)
        end = i + 1 + int(close[0]) if len(close) else len(body)
        if self._slow_lt[body[i + 1:end]].any():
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
                    skip = self._think_prefix(body_ids)
                    if skip:
                        loc_cat[:skip] = 3
                        body_ids = body_ids[skip:]
                    b_raw = b"".join(map(pb.__getitem__, body_ids.tolist()))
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
                            i, j = ends.searchsorted((a, b), side="right")
                            body_cat[i:j] = cat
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
    """Picks up to `k_holdout` singleton-repo (`resolved=1` & `(lang, src)`-stratified to match dev/heldout) sessions strictly from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < max(96, k_holdout * 8):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))

    rng = np.random.default_rng((seed, 271828))
    if meta is not None:
        res_arr, repos = meta[0], meta[1]
        langs = meta[3] if len(meta) >= 4 else [""] * n
        srcs = meta[4] if len(meta) >= 5 else [""] * n
        rc = collections.Counter(r for r in repos if r)
        valid_r = res_arr >= 0
        p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
        prefer_res1 = (int(valid_r.sum()) >= int(0.5 * max(1, n))) and (0.05 < p_res1 < 0.95)
        if prefer_res1:
            cand_res1 = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and res_arr[i] == 1 and min_l <= lens[i] <= max_l]
            # Stratify singleton `res=1` holdout docs to match `/data/train` `res=1` `(lang, src)` shares
            strat_w = collections.Counter()
            for i in range(n):
                if res_arr[i] == 1:
                    sk = f"{langs[i]}|{srcs[i]}"
                    if sk != "|":
                        strat_w[sk] += int(lens[i])
            tot_sw = sum(strat_w.values())
            singletons = []
            if tot_sw > 0 and len(strat_w) >= 2 and cand_res1:
                by_sk = collections.defaultdict(list)
                for i in cand_res1:
                    by_sk[f"{langs[i]}|{srcs[i]}"].append(i)
                for sk in by_sk:
                    rng.shuffle(by_sk[sk])
                for sk, w_sk in sorted(strat_w.items(), key=lambda kv: -kv[1]):
                    want = int(round(k_holdout * (w_sk / tot_sw)))
                    if want > 0 and by_sk.get(sk):
                        singletons.extend(by_sk[sk][:want])
                if len(singletons) > k_holdout:
                    singletons = singletons[:k_holdout]
                seen = set(singletons)
                rem_res1 = [i for i in cand_res1 if i not in seen]
                rng.shuffle(rem_res1)
                singletons.extend(rem_res1)
            else:
                singletons = list(cand_res1)
                rng.shuffle(singletons)
            if len(singletons) < k_holdout:
                seen = set(singletons)
                extra_s = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l and i not in seen]
                rng.shuffle(extra_s)
                singletons.extend(extra_s)
        else:
            singletons = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l]
            rng.shuffle(singletons)
    else:
        singletons = []

    if len(singletons) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        seen = set(singletons)
        extra = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in seen]
        rng.shuffle(extra)
        singletons.extend(extra)
    if len(singletons) < k_holdout:
        seen = set(singletons)
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in seen]
        rng.shuffle(extra2)
        singletons.extend(extra2)
    if not singletons:
        return []

    return [int(x) for x in singletons[:k_holdout]]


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
    """TM-SARS: Target-Matched Stratified Anti-Repetition PPS (fixes sr-37 within-repo `res0` cancellation bug, cf. sr-43 #0c937d7)."""
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = np.minimum(lens, T).astype(np.float64) if one_win_per_sess else lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)

    if meta is not None:
        res_arr, repos, insts = meta[0], meta[1], meta[2]
        langs = meta[3] if len(meta) >= 4 else [""] * N
        srcs = meta[4] if len(meta) >= 5 else [""] * N
        n_tr = max(1, N - len(holdout_set))
        non_empty_r = [r for i, r in enumerate(repos) if r and not is_hold[i]]
        use_repo = (len(non_empty_r) >= int(0.5 * n_tr)) and (len(set(non_empty_r)) >= 4)
        valid_r = (res_arr >= 0) & (~is_hold)
        p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
        use_res = (int(valid_r.sum()) >= int(0.5 * n_tr)) and (0.05 < p_res1 < 0.95)
        non_empty_i = [x for i, x in enumerate(insts) if x and not is_hold[i]]
        use_inst = (len(non_empty_i) >= int(0.5 * n_tr)) and (len(set(non_empty_i)) < len(non_empty_i))
        strat_keys = [f"{langs[i]}|{srcs[i]}" for i in range(N)]
        non_empty_s = [k for i, k in enumerate(strat_keys) if k != "|" and not is_hold[i]]
        use_strat = use_res and (len(non_empty_s) >= int(0.5 * n_tr)) and (len(set(non_empty_s)) >= 2)
    else:
        res_arr = np.full(N, -1, dtype=np.int8)
        repos = [""] * N
        insts = [""] * N
        strat_keys = ["|"] * N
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

    repo_toks = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
    if use_repo:
        pos_rt = repo_toks[repo_toks > 0]
        med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
        repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-repo_alpha), 0.25, 2.5)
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

    # Preserves `q_raw` globally across repos (never dividing by `mean_q[repo]`, which cancelled `res0_rel` on res0-only repos)
    score = repo_w[repo_ids] * q_raw
    score[is_hold] = 0.0

    tot_eff = float(eff_L_train.sum())
    if (not use_repo) and (not use_res) and (not use_inst):
        p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
    elif use_strat:
        # Dynamically estimate `(language, task_source)` target token shares strictly from `/data/train` `resolved==1`
        by_strat = collections.defaultdict(list)
        for i in range(N):
            if not is_hold[i]:
                by_strat[strat_keys[i]].append(i)
        strat_cap = {}
        strat_res1 = {}
        for sk, idxs in by_strat.items():
            idx_a = np.asarray(idxs, dtype=np.int64)
            strat_cap[sk] = float(eff_L_train[idx_a].sum())
            strat_res1[sk] = float(eff_L_train[idx_a[res_arr[idx_a] == 1]].sum())
        tot_res1 = sum(strat_res1.values())
        if tot_res1 <= 0.0:
            use_strat = False
        else:
            p_target = {sk: strat_res1[sk] / tot_res1 for sk in by_strat}
            # Largest total epoch size that matches all major (`>=2%`) target strata without exceeding p_inc=1.0
            major_caps = [strat_cap[sk] / p_target[sk] for sk in by_strat if p_target[sk] >= 0.02 and strat_cap[sk] > 0.0]
            s_max = min(major_caps) if major_caps else tot_eff
            s_tot = min(float(tier_a_frac) * tot_eff, s_max)
            p_inc = np.zeros(N, dtype=np.float32)
            for sk, idxs in by_strat.items():
                idx_a = np.asarray(idxs, dtype=np.int64)
                cap_g = strat_cap[sk]
                tgt_g = min(cap_g, s_tot * p_target[sk])
                if tgt_g <= 0.0 or cap_g <= 0.0:
                    continue
                if tgt_g >= 0.995 * cap_g:
                    p_inc[idx_a] = 1.0
                else:
                    sc_g = score[idx_a]
                    el_g = eff_L_train[idx_a]
                    # Within-stratum gentle repo balancing anchored to stratum median repo size
                    if use_repo:
                        r_g = repo_ids[idx_a]
                        rt_g = repo_toks[r_g]
                        med_g = float(np.median(rt_g)) if len(rt_g) else 1.0
                        rw_g = np.clip((np.maximum(rt_g, 1.0) / max(1.0, med_g)) ** (-repo_alpha), 0.25, 2.5)
                        sc_g = rw_g * q_raw[idx_a]
                    lo, hi = 0.0, 200.0
                    for _ in range(45):
                        mid = 0.5 * (lo + hi)
                        if float(np.sum(np.minimum(1.0, mid * sc_g) * el_g)) < tgt_g:
                            lo = mid
                        else:
                            hi = mid
                    p_inc[idx_a] = np.minimum(1.0, 0.5 * (lo + hi) * sc_g).astype(np.float32)
            p_inc[is_hold] = 0.0
    if not use_strat and ((use_repo) or (use_res) or (use_inst)):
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
        "use_strat": bool(use_strat),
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
            # Only force into every epoch if its inclusion probability is ~1.0 (e.g., resolved=1).
            # Unresolved singleton repos (p_inc == res0_rel ~ 0.16) stay in the PPS pool so they
            # are not oversampled 6.25x (cf. sr-15 #f21224e).
            u0 = float(rng.random())
            if float(p_inc[grp[0]]) >= 0.999:
                always_list.append(grp[0])
                rem_grp = grp[1:]
            else:
                rem_grp = grp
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
            # Interleaved even-then-odd visit permutation (cf. sr-53 #08cdeb8): zero 50% overlap on consecutive epochs
            slot = (int(epoch) + hv) % n_win
            n_even = (n_win + 1) // 2
            w = (2 * slot) if slot < n_even else (2 * (slot - n_even) + 1)
            if w == 0:
                full_bins.append([(s_idx, slo, slo + T, 0)])
            elif w == n_win - 1:
                full_bins.append([(s_idx, shi - T, shi, warm)])
            else:
                lo = w * S
                full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
        else:
            # Adaptive Multi-Window Tiling + Golden-Ratio Cross-Epoch Offset Jitter (>=87.5% active tokens, 100% coverage)
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            if int(epoch) > 0 and warm > 256:
                frac = ((int(epoch) * 0.6180339887498949) + (hv % 10007) / 10007.0) % 1.0
                warm_ep = max(256, int(warm - frac * (warm * 0.75)))
            else:
                warm_ep = warm
            lo, prev = 0, 0
            while True:
                hi = min(n, lo + T)
                seg_len = hi - lo
                sf = max(0, prev - lo)
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + lo, slo + hi, sf))
                if hi >= n:
                    break
                prev = hi
                lo = max(lo + 1, prev - warm_ep)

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


def assemble_and_tag_bin_fast(toks: np.ndarray, cats_mmap: np.ndarray, segs, T: int, bos_id: int, eos_id: int):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` (`100%` bit-exact to `assemble_and_tag_bin`)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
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
        extra_stream=None,
        extra_prob_ref=None,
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
        self.extra_stream = extra_stream
        self.extra_prob_ref = extra_prob_ref
        self._extra_rng = np.random.RandomState((int(data_seed) + 7919 * (int(rank) + 1)) & 0x7FFFFFFF)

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
        thr = self._thr
        if thr is not None:
            for _ in range(50):
                while True:
                    try:
                        self.q.get_nowait()
                    except queue.Empty:
                        break
                thr.join(timeout=0.2)
                if not thr.is_alive():
                    break
            self._thr = None

    def _run(self):
        ep = self._cur_ep
        pos = self.ep_step
        sub = 0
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
                p_ex = float(self.extra_prob_ref[0]) if (self.extra_stream is not None and self.extra_prob_ref is not None) else 0.0
                for j in range(self.bl):
                    if p_ex > 0.0 and self._extra_rng.random() < p_ex:
                        ex = self.extra_stream.try_pop(T)
                        if ex is not None:
                            ids_2d[j], cats_2d[j], elig_2d[j] = ex
                            continue
                    if pos >= self.n_ep_steps:
                        ep += 1
                        pos = 0
                        sub = 0
                        self._load_epoch(ep)
                    b_idx = int(self._perm[pos * self.B + self.lo + sub])
                    sub += 1
                    if sub >= self.bl:
                        sub = 0
                        pos += 1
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


def verify_ttt_causality(
    model,
    ctok: M.CopyTikTok,
    device: torch.device,
    seq_len: int,
    ttt_cfg: dict,
    ttt_precond,
    pointer,
    dyn_cfg=None,
    head_fisher=None,
) -> float:
    """Strict prefix-perturbation causality check matching judge `causal_check`, including `<tool_call>`
    and `<eos>` boundaries with DeepTurnTTT / SphDyn and SessionPointer active.
    """
    T_chk = min(int(seq_len), 1024)
    if T_chk < 32:
        return 0.0
    w_wrap = M._M(
        model, ctok, device, seq_len,
        dyn_cfg=dyn_cfg, head_fisher=head_fisher,
        ttt_cfg=ttt_cfg, ttt_precond=ttt_precond, pointer=pointer,
    )
    g = torch.Generator().manual_seed(4242)
    V = int(model.c["vocab"])
    x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    if T_chk > 128:
        x[0, T_chk // 4] = int(model.c["eos_id"])
        if w_wrap.tc_open_id >= 0:
            x[0, T_chk // 3] = int(w_wrap.tc_open_id)
            x[0, T_chk // 2 - 10] = int(w_wrap.tc_open_id)
        if w_wrap.tc_close_id >= 0:
            x[0, T_chk // 3 + 35] = int(w_wrap.tc_close_id)
    y = x.clone()
    cut = T_chk // 2 + 17
    y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx_full = w_wrap.logits(x)
    lx = lx_full[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    diff_pert = float((lx - ly).abs().max().item())
    # Prefix-truncation checks (including short_cut < chunk) + statelessness check
    short_cut = min(96, cut)
    diff_short = float((lx_full[:, :short_cut] - w_wrap.logits(x[:, :short_cut])).abs().max().item())
    diff_mid = float((lx - w_wrap.logits(x[:, :cut])).abs().max().item())
    diff_stat = float((lx - w_wrap.logits(x)[:, :cut]).abs().max().item())
    return max(diff_pert, diff_short, diff_mid, diff_stat)


def prepare_balanced_holdout_windows(
    ctok: M.CopyTikTok,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    max_wins_per_doc: int = 2,
    smoke_mode: bool = False,
):
    """Build deterministic flattened 32K holdout windows across all docs and shard evenly (`all_wins[rank::world]`)
    to prevent multi-window rank imbalance during calibration/SWA/ensemble weight fitting.
    """
    n_docs = len(holdout_texts)
    all_wins = []
    doc_bytes = np.zeros((n_docs,), dtype=np.float64)
    S = max(1, seq_len // 2)
    pb_lens = ctok.pb_lens
    for d_idx, text in enumerate(holdout_texts):
        if not text:
            continue
        if smoke_mode and len(text) > max(seq_len * 16, 48000):
            text = text[:max(seq_len * 16, 48000)]
        ids_list = ctok.encode(text)
        if len(ids_list) < 64:
            continue
        offs_list = ctok.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        if not a_spans or not offs_list:
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        lo, prev = 0, 0
        n_tok = len(ids_list)
        doc_w = []
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids_list = ids_list[lo:hi]
            win_mask_np = a_mask[lo:hi]
            if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                sel_np = win_mask_np[sf:len(win_ids_list)]
                tgt_np = np.asarray(win_ids_list[sf:len(win_ids_list)], dtype=np.int64)
                w_bytes = float(pb_lens[tgt_np[sel_np]].sum())
                if w_bytes > 0.0:
                    doc_w.append((d_idx, sf, win_ids_list, sel_np, w_bytes))
            if hi == n_tok:
                break
            prev = hi
            lo += S
        if max_wins_per_doc > 0 and len(doc_w) > max_wins_per_doc:
            # Evenly subsample windows within very long docs so every rank stays tightly balanced
            sel_i = np.linspace(0, len(doc_w) - 1, max_wins_per_doc, dtype=np.int64)
            doc_w = [doc_w[int(k)] for k in sel_i]
        for tup in doc_w:
            doc_bytes[d_idx] += tup[4]
            all_wins.append(tup)

    # Longest-first window ordering before strided rank sharding eliminates tail skew across 8 GPUs
    all_wins.sort(key=lambda t: len(t[2]), reverse=True)
    local_wins = []
    for w_i in range(rank, len(all_wins), world):
        d_idx, sf, win_ids_list, sel_np, w_bytes = all_wins[w_i]
        ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
        sel_mask = torch.from_numpy(sel_np).to(device=device, dtype=torch.bool)
        local_wins.append((w_i, d_idx, sf, ids_2d, win_ids_list, sel_mask))
    return local_wins, doc_bytes, len(all_wins)


@torch.no_grad()
def eval_static_windows_bpb(
    model,
    ctok: M.CopyTikTok,
    local_wins: list,
    doc_bytes_np: np.ndarray,
    seq_len: int,
    device: torch.device,
    use_ddp: bool,
) -> float:
    total_bytes = float(doc_bytes_np.sum())
    if total_bytes <= 0.0:
        return float("nan")
    ln2 = math.log(2.0)
    w_wrap = M._M(model, ctok, device, seq_len, ttt_cfg={"enabled": False, "use_pointer": False})
    model.eval()
    bits = torch.zeros((), dtype=torch.float64, device=device)
    for (_, _, sf, ids_2d, _, sel_mask) in local_wins:
        logits = w_wrap.logits(ids_2d)[0]
        T_w = ids_2d.shape[1]
        nll_bits = F.cross_entropy(logits[sf - 1 : T_w - 1], ids_2d[0, sf:T_w], reduction="none") / ln2
        bits += nll_bits[sel_mask].double().sum()
    if use_ddp:
        dist.all_reduce(bits, op=dist.ReduceOp.SUM)
    return float(bits.item() / total_bytes)


@torch.no_grad()
def calibrate_static_inv_temp(
    model,
    ctok: M.CopyTikTok,
    local_wins: list,
    doc_bytes_np: np.ndarray,
    seq_len: int,
    device: torch.device,
    use_ddp: bool,
    mcfg: dict,
    taus=(0.82, 0.86, 0.90, 0.93, 0.95, 0.97, 0.985, 1.0, 1.015, 1.03, 1.05, 1.08, 1.12, 1.16, 1.20, 1.26, 1.32, 1.40, 1.50),
    min_gain: float = 1e-4,
) -> dict:
    """Zero-FLOP pure-static scalar temperature calibration on unseen-repo `holdout_docs` (`sr-19 nanotb/241`).
    Single forward pass over `local_wins`, folds `1/tau*` into `logit_inv_temp` (softcap) or `lm_head.weight` (linear).
    """
    total_bytes = float(doc_bytes_np.sum())
    if total_bytes <= 0.0:
        return {"status": "skipped"}
    t0 = time.perf_counter()
    ln2 = math.log(2.0)
    tau_list = [float(t) for t in taus]
    inv_taus = [1.0 / t for t in tau_list]
    bits_vec = torch.zeros((len(tau_list),), dtype=torch.float64, device=device)
    w_wrap = M._M(model, ctok, device, seq_len, ttt_cfg={"enabled": False, "use_pointer": False})
    model.eval()
    for (_, _, sf, ids_2d, _, sel_mask) in local_wins:
        logits = w_wrap.logits(ids_2d)[0]
        T_w = ids_2d.shape[1]
        lo = logits[sf - 1 : T_w - 1][sel_mask].float()
        tg = ids_2d[0, sf:T_w][sel_mask]
        if lo.shape[0] == 0:
            continue
        for ti, inv_t in enumerate(inv_taus):
            bits_vec[ti] += F.cross_entropy(lo * inv_t, tg, reduction="sum").double() / ln2
    if use_ddp:
        dist.all_reduce(bits_vec, op=dist.ReduceOp.SUM)
    bpbs = [float(v / total_bytes) for v in bits_vec.tolist()]
    idx1 = tau_list.index(1.0)
    bpb_raw = bpbs[idx1]
    best_i = int(min(range(len(bpbs)), key=lambda i: bpbs[i]))
    best_tau = tau_list[best_i]
    bpb_best = bpbs[best_i]
    applied = False
    if best_tau != 1.0 and (bpb_raw - bpb_best) >= float(min_gain):
        inv_t = 1.0 / best_tau
        if bool(getattr(model, "logit_softcap", False)):
            model.logit_inv_temp = float(inv_t)
            mcfg["logit_inv_temp"] = float(inv_t)
        else:
            model.lm_head.weight.data.mul_(float(inv_t))
        applied = True
    else:
        best_tau = 1.0
        bpb_best = bpb_raw
    return {
        "status": "folded" if applied else "kept_1.0",
        "tau": round(best_tau, 4),
        "inv_temp": round(1.0 / best_tau, 6),
        "bpb_raw": round(bpb_raw, 6),
        "bpb_best": round(bpb_best, 6),
        "delta": round(bpb_best - bpb_raw, 6),
        "eval_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def select_swa_alpha(
    model,
    opt,
    ctok: M.CopyTikTok,
    local_wins: list,
    doc_bytes_np: np.ndarray,
    seq_len: int,
    device: torch.device,
    use_ddp: bool,
    alphas=(0.5, 0.8, 1.0),
):
    """Holdout-gated Dual-Window FP32 Hyperball Cooldown SWA selector:
    evaluates static unseen-repo holdout `tool_args` BPB across `final`, `wide` (`slot=0`, `[0.80..1.00]`),
    and `tight` (`slot=1`, `[0.90..1.00]`) blends with exact Frobenius-sphere norm reprojection,
    and commits the strictly best `(slot, alpha)` to `model`.
    """
    total_bytes = float(doc_bytes_np.sum())
    c_wide = opt.swa_count(0)
    c_tight = opt.swa_count(1)
    if total_bytes <= 0.0 or (c_wide <= 0 and c_tight <= 0):
        row_nu = opt.sync_fp32_to_model()
        return 0.0, row_nu, {"status": "skipped", "swa_wide_count": c_wide, "swa_tight_count": c_tight}

    t0 = time.perf_counter()
    opt.swa_save_final()
    ln2 = math.log(2.0)
    w_wrap = M._M(model, ctok, device, seq_len, ttt_cfg={"enabled": False, "use_pointer": False})
    candidates = [("final", 0, 0.0)]
    if c_wide > 0:
        for a in alphas:
            candidates.append((f"wide:{a}", 0, float(a)))
    if c_tight > 0:
        for a in alphas:
            candidates.append((f"tight:{a}", 1, float(a)))

    scores = {}
    best_name = "final"
    best_slot = 0
    best_a = 0.0
    best_bpb = float("inf")
    for cname, slot, a in candidates:
        opt.swa_apply_blend(a, slot=slot)
        w_wrap._W_head_bf16 = None
        model.eval()
        bits = torch.zeros((), dtype=torch.float64, device=device)
        for (_, _, sf, ids_2d, _, sel_mask) in local_wins:
            logits = w_wrap.logits(ids_2d)[0]
            T_w = ids_2d.shape[1]
            nll_bits = F.cross_entropy(logits[sf - 1 : T_w - 1], ids_2d[0, sf:T_w], reduction="none") / ln2
            bits += nll_bits[sel_mask].double().sum()
        if use_ddp:
            dist.all_reduce(bits, op=dist.ReduceOp.SUM)
        bpb = float(bits.item() / total_bytes)
        scores[cname] = round(bpb, 6)
        if bpb < best_bpb:
            best_bpb = bpb
            best_name = cname
            best_slot = int(slot)
            best_a = float(a)

    row_nu_best = opt.swa_apply_blend(best_a, slot=best_slot)
    opt.swa_free()
    base_bpb = scores.get("final", best_bpb)
    return best_a, row_nu_best, {
        "status": "selected",
        "swa_wide_count": c_wide,
        "swa_tight_count": c_tight,
        "best_arm": best_name,
        "best_alpha": best_a,
        "bpb_final": base_bpb,
        "bpb_best": round(best_bpb, 6),
        "gain": round(base_bpb - best_bpb, 6),
        "scores": scores,
        "sel_s": round(time.perf_counter() - t0, 2),
    }


def calibrate_deep_ttt(
    model,
    ctok: M.CopyTikTok,
    head_fisher,
    ttt_precond: dict,
    pointer,
    local_wins: list,
    doc_bytes_np: np.ndarray,
    n_tot_wins: int,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    max_score_s: float = 145.0,
    use_sph_dyn: bool = True,
    smoke_mode: bool = False,
):
    """8-GPU balanced window-sharded, prefix-cached unified calibration of:
      - Static & Static+Pointer controls
      - Fast 2TS Spherical Head DynEval (`sph_2ts_128`, `sph_2ts_256`) + Pointer
      - Turn-Aligned 1TS & 2TS DeepTurnTTT (`head_only`, `last_swiglu`, `top4_synth`, `top4_full`, `half6_synth`) + Pointer
    Returns `(chosen_ttt_cfg, chosen_dyn_cfg, info)` with strict causality (`<= 1e-3`) & score-time cap.
    """
    import ttt as TTT

    t0 = time.perf_counter()
    L = len(model.layers)
    has_ptr = bool(pointer is not None)
    static_ptr_ttt = {"name": "static_ptr", "enabled": False, "use_pointer": has_ptr}
    static_dyn = {"enabled": False, "lr_head": 0.0, "use_pointer": has_ptr}
    n_docs = len(doc_bytes_np)
    total_bytes = float(doc_bytes_np.sum())
    if n_docs == 0 or total_bytes <= 0.0 or n_tot_wins == 0:
        return static_ptr_ttt, static_dyn, {"status": "no_holdout_docs", "cal_s": 0.0}

    base_kw = {
        "kind": "ttt",
        "enabled": True,
        "use_pointer": has_ptr,
        "turn_aligned": True,
        "max_chunk": 768,
        "in_call_max_chunk": 512,
        "decay_slow": 0.010,
        "decay_fast": 0.14,
        "fast_ratio": 0.0,
        "max_tot_rel": 0.05,
        "w_args": 2.0,
        "w_think": 0.65,
        "w_tool_ident": 0.70,
        "w_tool_other": 0.35,
        "floor_alpha": 0.25,
    }
    l_top4 = max(0, L - 4)
    l_half = max(0, L // 2)

    candidates = [
        {"name": "static_noptr", "kind": "static", "enabled": False, "use_pointer": False},
        {"name": "static_ptr", "kind": "static", "enabled": False, "use_pointer": has_ptr},
    ]
    if use_sph_dyn:
        candidates.extend([
            # Clean 2TS Per-Row Spherical Head TTT (gamma_conj=0, eta_ultra=0; proven #39508ad & #fa557ca)
            {
                "name": "sph_2ts_512_xlow_ptr", "kind": "sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 0.0,
                "eta_ultra": 0.0, "eta_fast": 0.20, "eta_slow": 0.06,
                "dec_fast": 0.14, "dec_slow": 0.012, "gamma_conj": 0.0,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
            {
                "name": "sph_2ts_512_mid_ptr", "kind": "sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 0.0,
                "eta_ultra": 0.0, "eta_fast": 0.30, "eta_slow": 0.10,
                "dec_fast": 0.12, "dec_slow": 0.010, "gamma_conj": 0.0,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
            {
                "name": "sph_2ts_512_noconj_ptr", "kind": "sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 0.0,
                "eta_ultra": 0.0, "eta_fast": 0.38, "eta_slow": 0.14,
                "dec_fast": 0.10, "dec_slow": 0.008, "gamma_conj": 0.0,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
            {
                "name": "sph_2ts_256_noconj_ptr", "kind": "sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 256, "lr_mlp": 0.0,
                "eta_ultra": 0.0, "eta_fast": 0.34, "eta_slow": 0.12,
                "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.0,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
            # 3TS Conjugate Spherical Head TTT
            {
                "name": "sph_3ts_512_conj_ptr", "kind": "sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 0.0,
                "eta_ultra": 0.34, "eta_fast": 0.28, "eta_slow": 0.12,
                "dec_ultra": 0.45, "dec_fast": 0.12, "dec_slow": 0.010, "gamma_conj": 0.16,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
            {
                "name": "sph_3ts_256_conj_ptr", "kind": "sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 256, "lr_mlp": 0.0,
                "eta_ultra": 0.30, "eta_fast": 0.26, "eta_slow": 0.10,
                "dec_ultra": 0.40, "dec_fast": 0.10, "dec_slow": 0.008, "gamma_conj": 0.16,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
            # Joint Zero-KV-Staleness Final-Layer SwiGLU (xlow LR sweep calibrated from H100 job1 telemetry) + Clean 2TS/3TS Head TTT
            {
                "name": "mlp_2ts_512_lr02_ptr", "kind": "mlp_sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 2.0e-4, "dec_mlp": 0.018, "max_rel_mlp": 0.04,
                "eta_ultra": 0.0, "eta_fast": 0.24, "eta_slow": 0.08,
                "dec_fast": 0.13, "dec_slow": 0.011, "gamma_conj": 0.0,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
            {
                "name": "mlp_2ts_512_xlow_ptr", "kind": "mlp_sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 4.0e-4, "dec_mlp": 0.018, "max_rel_mlp": 0.04,
                "eta_ultra": 0.0, "eta_fast": 0.20, "eta_slow": 0.06,
                "dec_fast": 0.14, "dec_slow": 0.012, "gamma_conj": 0.0,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
            {
                "name": "mlp_2ts_512_lr05_ptr", "kind": "mlp_sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 5.0e-4, "dec_mlp": 0.015, "max_rel_mlp": 0.04,
                "eta_ultra": 0.0, "eta_fast": 0.30, "eta_slow": 0.10,
                "dec_fast": 0.12, "dec_slow": 0.010, "gamma_conj": 0.0,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
            {
                "name": "mlp_2ts_512_lr08_ptr", "kind": "mlp_sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 8.0e-4, "dec_mlp": 0.015, "max_rel_mlp": 0.04,
                "eta_ultra": 0.0, "eta_fast": 0.38, "eta_slow": 0.14,
                "dec_fast": 0.10, "dec_slow": 0.008, "gamma_conj": 0.0,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
            {
                "name": "mlp_2ts_256_lr04_ptr", "kind": "mlp_sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 256, "lr_mlp": 4.0e-4, "dec_mlp": 0.014, "max_rel_mlp": 0.04,
                "eta_ultra": 0.0, "eta_fast": 0.30, "eta_slow": 0.10,
                "dec_fast": 0.09, "dec_slow": 0.007, "gamma_conj": 0.0,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
            # Joint Zero-KV-Staleness Final-Layer SwiGLU + 3TS Conjugate Head TTT (chunk=512 per #3e2e8ae)
            {
                "name": "mlp_3ts_512_lr06_conj_ptr", "kind": "mlp_sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 6.0e-4, "dec_mlp": 0.015, "max_rel_mlp": 0.04,
                "eta_ultra": 0.34, "eta_fast": 0.28, "eta_slow": 0.12,
                "dec_ultra": 0.45, "dec_fast": 0.12, "dec_slow": 0.010, "gamma_conj": 0.16,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
            {
                "name": "mlp_only_512_lr05_ptr", "kind": "mlp_sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 5.0e-4, "dec_mlp": 0.015, "max_rel_mlp": 0.04,
                "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0,
                "dec_ultra": 0.45, "dec_fast": 0.12, "dec_slow": 0.010, "gamma_conj": 0.0,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
        ])
    if smoke_mode:
        # Use chunk=128 in smoke mode so T_smoke=256 triggers real SwiGLU + Spherical updates!
        candidates = [c for c in candidates if c["name"] in ("static_noptr", "static_ptr")] + [
            {
                "name": "sph_2ts_128_noconj_ptr", "kind": "sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 128, "lr_mlp": 0.0,
                "eta_ultra": 0.0, "eta_fast": 0.34, "eta_slow": 0.12,
                "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.0,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
            {
                "name": "mlp_2ts_128_lr30_ptr", "kind": "mlp_sph", "enabled": True, "use_pointer": has_ptr,
                "head_mode": "sph_multits", "chunk": 128, "lr_mlp": 3.0e-3, "dec_mlp": 0.015, "max_rel_mlp": 0.04,
                "eta_ultra": 0.0, "eta_fast": 0.34, "eta_slow": 0.12,
                "dec_fast": 0.085, "dec_slow": 0.006, "gamma_conj": 0.0,
                "gamma_neg": 1.0, "r0_pow": 1.0, "max_rel_tan": 0.28, "step_clip_rel": 0.35,
            },
        ]

    n_cand = len(candidates)
    w_helper = M._M(
        model, ctok, device, seq_len,
        dyn_cfg=static_dyn, head_fisher=head_fisher,
        ttt_cfg=static_ptr_ttt, ttt_precond=ttt_precond, pointer=pointer,
    )
    ln2 = math.log(2.0)

    # Precompute & time each unique prefix ONCE across local windows using the fast Triton/FA3 trunk!
    pfx_keys_needed = set()
    for c in candidates:
        if c["kind"] in ("static", "sph"):
            pfx_keys_needed.add(("head_only", L - 1))
        elif c["kind"] == "mlp_sph":
            pfx_keys_needed.add(("last_mlp", L - 1))
        else:
            if c.get("head_only", False):
                pfx_keys_needed.add(("head_only", L - 1))
            elif c.get("last_swiglu_only", False):
                pfx_keys_needed.add(("last_swiglu", L - 1))
            else:
                pfx_keys_needed.add(("layer", int(c["L_start"])))

    pfx_cache = {}
    pfx_time = {}
    for pkey in sorted(pfx_keys_needed):
        if device.type == "cuda":
            torch.cuda.synchronize()
        tp0 = time.perf_counter()
        pmode, pl = pkey
        with torch.no_grad():
            for (w_i, d_idx, sf, ids_2d, ids_list, sel_mask) in local_wins:
                ids_1d = ids_2d[0]
                cu, max_len, pos_ids, dk_flat = M.doc_boundaries_and_pos(ids_2d, eos_id=w_helper.eos_id)
                cos = w_helper._rope[0].index_select(0, pos_ids)
                sin = w_helper._rope[1].index_select(0, pos_ids)
                lp_flat = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
                sink_global = ~dk_flat
                sink_local = (sink_global | (ids_1d == w_helper.eot_id)) if w_helper.eot_id >= 0 else sink_global
                if pmode == "head_only":
                    h_all, h_mid = model.hidden(
                        ids_1d, cos, sin, dk_flat, cu, max(1, max_len),
                        log_pos=lp_flat, sink_local=sink_local, return_last_mlp=False, return_mid=True,
                    )
                    pfx_cache[(w_i, pkey)] = {"h_all": h_all, "h_mid": h_mid}
                elif pmode == "last_mlp":
                    xm, hm = model.hidden(
                        ids_1d, cos, sin, dk_flat, cu, max(1, max_len),
                        log_pos=lp_flat, sink_local=sink_local, return_last_mlp=True,
                    )
                    pfx_cache[(w_i, pkey)] = {"x_mid_last": xm, "h_mlp_last": hm}
                else:
                    pfx_cache[(w_i, pkey)] = TTT.forward_prefix(
                        model, ids_1d, cos, sin, dk_flat, lp_flat, sink_global, sink_local,
                        cu, max(1, max_len), pl,
                        last_swiglu_only=(pmode == "last_swiglu"),
                        head_only=False,
                    )
        if device.type == "cuda":
            torch.cuda.synchronize()
        pfx_time[pkey] = time.perf_counter() - tp0

    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    cand_time = torch.zeros((n_cand,), dtype=torch.float64, device=device)
    Wh0_f32 = model.lm_head.weight.detach().float()

    for c_idx, c_cfg in enumerate(candidates):
        kind = c_cfg["kind"]
        use_ptr_c = bool(c_cfg.get("use_pointer", False))
        w_helper.use_pointer = use_ptr_c
        if kind in ("static", "sph"):
            pkey = ("head_only", L - 1)
        elif kind == "mlp_sph":
            pkey = ("last_mlp", L - 1)
        elif c_cfg.get("head_only", False):
            pkey = ("head_only", L - 1)
        elif c_cfg.get("last_swiglu_only", False):
            pkey = ("last_swiglu", L - 1)
        else:
            pkey = ("layer", int(c_cfg["L_start"]))

        if device.type == "cuda":
            torch.cuda.synchronize()
        tc0 = time.perf_counter()
        with torch.no_grad():
            for (w_i, d_idx, sf, ids_2d, ids_list, sel_mask) in local_wins:
                ids_1d = ids_2d[0]
                T_w = ids_1d.shape[0]
                pfx = pfx_cache[(w_i, pkey)]
                if kind == "static":
                    h_r = pfx["h_all"]
                    h_mid_r = pfx.get("h_mid")
                    W_dt = model.lm_head.weight.to(h_r.dtype)
                    out_r = torch.empty((T_w, W_dt.shape[0]), dtype=torch.float32, device=device)
                    for k0 in range(0, T_w, 4096):
                        out_r[k0:k0 + 4096] = (h_r[k0:k0 + 4096] @ W_dt.t()).float()
                    out_r = w_helper._apply_pointer_inplace(ids_1d, h_r, out_r, h_mid_r=h_mid_r)
                elif kind == "sph":
                    h_r = pfx["h_all"]
                    h_mid_r = pfx.get("h_mid")
                    w_np, reset_np = M.compute_causal_role_and_reset(ids_list, w_helper._role_tbl, w_think_ident=0.12)
                    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                    out_r = M.dyn_logits_from_h_static(
                        Wh0_f32, h_r, ids_1d, w_tgt, w_np, reset_np,
                        w_helper.head_fisher, c_cfg, bij_lut=w_helper._bij_lut,
                    )
                    out_r = w_helper._apply_pointer_inplace(ids_1d, h_r, out_r, h_mid_r=h_mid_r)
                elif kind == "mlp_sph":
                    w_np, reset_np = M.compute_causal_role_and_reset(ids_list, w_helper._role_tbl, w_think_ident=0.12)
                    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                    lctx = (pfx["x_mid_last"], pfx["h_mlp_last"], model.layers[-1], model.norm, model.c["eps"])
                    out_r = M.dyn_logits_from_h_static(
                        Wh0_f32, None, ids_1d, w_tgt, w_np, reset_np,
                        w_helper.head_fisher, c_cfg, bij_lut=w_helper._bij_lut,
                        last_mlp_ctx=lctx, return_h=False,
                    )
                    # Feed unperturbed static trunk (h_final, h_mid) to MultiScaleSessionPointer
                    hp_entry = pfx_cache[(w_i, ("head_only", L - 1))]
                    out_r = w_helper._apply_pointer_inplace(ids_1d, hp_entry["h_all"], out_r, h_mid_r=hp_entry.get("h_mid"))
                else:
                    out_r, h_r = TTT.run_deep_turn_ttt(
                        model, ids_1d, ids_list, w_helper._rope,
                        w_helper.eos_id, w_helper.eot_id, w_helper.tc_open_id, w_helper.tc_close_id,
                        w_helper._role_tbl, c_cfg, precond_dict=ttt_precond, precomputed_pfx=pfx,
                    )
                    hp_entry = pfx_cache.get((w_i, ("head_only", L - 1)), {})
                    out_r = w_helper._apply_pointer_inplace(ids_1d, h_r, out_r, h_mid_r=hp_entry.get("h_mid"))
                nll_bits = F.cross_entropy(out_r[sf - 1 : T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                doc_bits[c_idx, d_idx] += float(nll_bits[sel_mask].double().sum().item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        cand_time[c_idx] = (time.perf_counter() - tc0) + pfx_time[pkey]

    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(cand_time, op=dist.ReduceOp.SUM)

    doc_bytes_t = torch.from_numpy(doc_bytes_np).to(device=device, dtype=torch.float64)
    valid_d = doc_bytes_t > 0
    n_valid = int(valid_d.sum().item())
    cand_bpb = [float(doc_bits[i, valid_d].sum().item() / total_bytes) for i in range(n_cand)]
    sec_per_win = [float(cand_time[i].item()) / float(max(1, n_tot_wins)) for i in range(n_cand)]
    t_base_w = max(1e-4, sec_per_win[1])
    est_score_s = [25.0 + 65.0 * (spw / t_base_w) for spw in sec_per_win]

    base_bpb = cand_bpb[1]  # static + pointer
    static_noptr_bpb = cand_bpb[0]
    best_i = 1
    best_bpb = base_bpb
    for i in range(2, n_cand):
        if est_score_s[i] <= float(max_score_s) and cand_bpb[i] < best_bpb:
            best_bpb = cand_bpb[i]
            best_i = i

    base_doc_bpb = (doc_bits[1, valid_d] / doc_bytes_t[valid_d]).detach().cpu().numpy()
    best_doc_bpb = (doc_bits[best_i, valid_d] / doc_bytes_t[valid_d]).detach().cpu().numpy()
    best_gain = base_bpb - best_bpb
    best_win_rate = float(np.mean(best_doc_bpb < base_doc_bpb)) if best_i != 1 else 0.0

    # Measure winning TTA WITHOUT pointer (exact 2x2 diagnostic)
    best_ttt_noptr_bpb = static_noptr_bpb
    if best_i >= 2:
        c_win = candidates[best_i]
        kind_w = c_win["kind"]
        if kind_w == "sph":
            pkey_w = ("head_only", L - 1)
        elif kind_w == "mlp_sph":
            pkey_w = ("last_mlp", L - 1)
        elif c_win.get("head_only", False):
            pkey_w = ("head_only", L - 1)
        elif c_win.get("last_swiglu_only", False):
            pkey_w = ("last_swiglu", L - 1)
        else:
            pkey_w = ("layer", int(c_win["L_start"]))
        noptr_bits = torch.zeros((n_docs,), dtype=torch.float64, device=device)
        with torch.no_grad():
            for (w_i, d_idx, sf, ids_2d, ids_list, sel_mask) in local_wins:
                ids_1d = ids_2d[0]
                T_w = ids_1d.shape[0]
                pfx = pfx_cache[(w_i, pkey_w)]
                if kind_w == "sph":
                    w_np, reset_np = M.compute_causal_role_and_reset(ids_list, w_helper._role_tbl, w_think_ident=0.12)
                    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                    out_r = M.dyn_logits_from_h_static(
                        Wh0_f32, pfx["h_all"], ids_1d, w_tgt, w_np, reset_np,
                        w_helper.head_fisher, c_win, bij_lut=w_helper._bij_lut,
                    )
                elif kind_w == "mlp_sph":
                    w_np, reset_np = M.compute_causal_role_and_reset(ids_list, w_helper._role_tbl, w_think_ident=0.12)
                    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                    lctx = (pfx["x_mid_last"], pfx["h_mlp_last"], model.layers[-1], model.norm, model.c["eps"])
                    out_r = M.dyn_logits_from_h_static(
                        Wh0_f32, None, ids_1d, w_tgt, w_np, reset_np,
                        w_helper.head_fisher, c_win, bij_lut=w_helper._bij_lut,
                        last_mlp_ctx=lctx, return_h=False,
                    )
                else:
                    out_r, _ = TTT.run_deep_turn_ttt(
                        model, ids_1d, ids_list, w_helper._rope,
                        w_helper.eos_id, w_helper.eot_id, w_helper.tc_open_id, w_helper.tc_close_id,
                        w_helper._role_tbl, c_win, precond_dict=ttt_precond, precomputed_pfx=pfx,
                    )
                nll_bits = F.cross_entropy(out_r[sf - 1 : T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                noptr_bits[d_idx] += float(nll_bits[sel_mask].double().sum().item())
        if use_ddp:
            dist.all_reduce(noptr_bits, op=dist.ReduceOp.SUM)
        best_ttt_noptr_bpb = float(noptr_bits[valid_d].sum().item() / total_bytes)

    chosen_ttt = static_ptr_ttt
    chosen_dyn = static_dyn
    cau_diff = 0.0
    status = "static_ptr_best"
    chosen_name = "static_ptr"
    if best_i >= 2 and best_gain > 0.0003 and (smoke_mode or best_win_rate >= 0.55):
        # Try winning candidate; if mlp_sph ever drifts > 5e-4 on causal check, gracefully fall back to best pure sph.
        try_idxs = [best_i]
        if candidates[best_i].get("kind") != "sph":
            sph_idxs = [
                j for j in range(2, len(candidates))
                if candidates[j].get("kind") == "sph"
                and (base_bpb - cand_bpb[j]) > 0.0003
                and est_score_s[j] <= max_score_s
            ]
            if sph_idxs:
                best_sph = min(sph_idxs, key=lambda j: cand_bpb[j])
                try_idxs.append(best_sph)
        for ci in try_idxs:
            cand_chosen = {k: v for k, v in candidates[ci].items() if k != "kind"}
            if candidates[ci]["kind"] in ("sph", "mlp_sph"):
                cand_ttt = static_ptr_ttt
                cand_dyn = cand_chosen
            else:
                cand_ttt = cand_chosen
                cand_dyn = static_dyn
            cd_val = 0.0
            if rank == 0:
                cd_val = verify_ttt_causality(
                    model, ctok, device, seq_len, cand_ttt, ttt_precond, pointer,
                    dyn_cfg=cand_dyn, head_fisher=head_fisher,
                )
            if use_ddp:
                cd_t = torch.tensor([cd_val], dtype=torch.float32, device=device)
                dist.broadcast(cd_t, src=0)
                cd_val = float(cd_t.item())
            cau_diff = cd_val
            if cd_val <= 5e-4:
                chosen_ttt = cand_ttt
                chosen_dyn = cand_dyn
                chosen_name = str(candidates[ci].get("name", "static_ptr"))
                status = f"{candidates[ci]['kind']}_selected" if ci == best_i else f"{candidates[ci]['kind']}_fallback_selected"
                break
            else:
                status = f"ttt_causal_fail({cd_val:.2e})"
    elif best_i >= 2:
        status = f"ttt_rejected(gain={best_gain:.6f},wr={best_win_rate:.2f})"
    if status in ("static_ptr_best",) or status.startswith("ttt_rejected") or status.startswith("ttt_causal_fail"):
        if has_ptr and (static_noptr_bpb < base_bpb - 1e-4):
            chosen_ttt = {"name": "static_noptr", "enabled": False, "use_pointer": False}
            chosen_dyn = {"enabled": False, "lr_head": 0.0, "use_pointer": False}
            status = f"{status}_ptr_disabled"

    info = {
        "status": status,
        "chosen": chosen_name if status.endswith("_selected") else "static_ptr",
        "n_docs": n_valid,
        "n_wins": int(n_tot_wins),
        "total_bytes": int(round(total_bytes)),
        "bpb_static": round(static_noptr_bpb, 6),
        "bpb_static_ptr": round(base_bpb, 6),
        "bpb_best_ttt_noptr": round(best_ttt_noptr_bpb, 6),
        "bpb_best_ttt_ptr": round(best_bpb, 6),
        "gain_ptr_vs_static": round(static_noptr_bpb - base_bpb, 6),
        "gain_ttt_vs_static_ptr": round(best_gain, 6),
        "best_win_rate": round(best_win_rate, 3),
        "causal_max_diff": float(cau_diff),
        "cand_scores": {
            str(c.get("name", i)): {
                "bpb": round(cand_bpb[i], 6),
                "est_score_s": round(est_score_s[i], 1),
            }
            for i, c in enumerate(candidates)
        },
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return chosen_ttt, chosen_dyn, info


@torch.no_grad()
def calibrate_ensemble_weights(
    member_dirs: list,
    ctok: M.CopyTikTok,
    local_wins: list,
    doc_bytes_np: np.ndarray,
    device: torch.device,
    rank: int,
    use_ddp: bool,
):
    """Jointly optimize per-member logit temperatures `tau_k in [0.85, 1.15]` and convex mixture weights
    `sum(w_k) = 1` over `K` saved members on balanced unseen holdout windows using exact target log-probs
    (`L_grid: [N_scored, K, G]`), with strict fallback to unit temperatures `temps=[1.0]*K` unless strictly
    better by `> 1e-5` BPB on holdout.
    """
    t0 = time.perf_counter()
    K = len(member_dirs)
    total_bytes = float(doc_bytes_np.sum())
    if K <= 1 or total_bytes <= 0.0:
        return [1.0 / max(1, K)] * K, [1.0] * max(1, K), {"status": "trivial", "cal_s": 0.0}

    ln2 = math.log(2.0)
    tau_grid = (0.85, 0.875, 0.90, 0.925, 0.95, 0.975, 1.0, 1.025, 1.05, 1.075, 1.10, 1.125, 1.15)
    unit_ti = tau_grid.index(1.0)
    G = len(tau_grid)

    mem_grids = []
    for mdir in member_dirs:
        m = M._load_single(mdir, device, shared_tok=ctok)
        parts = []
        for (_, _, sf, ids_2d, _, sel_mask) in local_wins:
            logits = m.logits(ids_2d)[0]
            T_w = ids_2d.shape[1]
            lg_sel = logits[sf - 1 : T_w - 1][sel_mask].float()
            tgt_sel = ids_2d[0, sf:T_w][sel_mask]
            if lg_sel.shape[0] == 0:
                continue
            cols = []
            for tau in tau_grid:
                lg_t = lg_sel if tau == 1.0 else (lg_sel * (1.0 / tau))
                lp_t = F.log_softmax(lg_t, dim=-1).gather(1, tgt_sel[:, None]).squeeze(1)
                cols.append(lp_t.double())
            parts.append(torch.stack(cols, dim=1))
        mem_grids.append(
            torch.cat(parts, dim=0) if parts else torch.zeros((0, G), dtype=torch.float64, device=device)
        )
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    L_grid = (
        torch.stack(mem_grids, dim=1)
        if mem_grids[0].shape[0] > 0
        else torch.zeros((0, K, G), dtype=torch.float64, device=device)
    )

    def _eval_wt(w_list, ti_list):
        w_t = torch.tensor(w_list, dtype=torch.float64, device=device)
        log_w = torch.log(w_t.clamp(min=1e-12))
        if L_grid.shape[0] > 0:
            L_sel = torch.stack([L_grid[:, k, ti_list[k]] for k in range(K)], dim=1)
            mix_lp = torch.logsumexp(L_sel + log_w[None, :], dim=1)
            bits = (-mix_lp / ln2).sum()
        else:
            bits = torch.zeros((), dtype=torch.float64, device=device)
        if use_ddp:
            dist.all_reduce(bits, op=dist.ReduceOp.SUM)
        return float(bits.item() / total_bytes)

    def _opt_weights(ti_list, init_w):
        bw = list(init_w)
        bb = _eval_wt(bw, ti_list)
        wgrid = [i / 20.0 for i in range(21)]
        if K == 2:
            for w0 in wgrid:
                cand = [w0, 1.0 - w0]
                b = _eval_wt(cand, ti_list)
                if b < bb:
                    bb = b
                    bw = cand
        else:
            for _ in range(3):
                for k in range(K):
                    for wk in wgrid:
                        rem = 1.0 - wk
                        other_s = sum(bw[j] for j in range(K) if j != k)
                        cand = list(bw)
                        cand[k] = wk
                        for j in range(K):
                            if j != k:
                                cand[j] = rem * (bw[j] / other_s) if other_s > 1e-9 else (rem / (K - 1))
                        b = _eval_wt(cand, ti_list)
                        if b < bb:
                            bb = b
                            bw = cand
        return bw, bb

    unit_tis = [unit_ti] * K
    member_bpbs = [_eval_wt([1.0 if j == k else 0.0 for j in range(K)], unit_tis) for k in range(K)]
    best_w_unit, bpb_unit = _opt_weights(unit_tis, [1.0 / K] * K)

    # Joint alternating optimization of per-member temperatures `tau_k` and simplex weights `w_k`
    cur_tis = list(unit_tis)
    cur_w = list(best_w_unit)
    cur_bpb = bpb_unit
    for _ in range(3):
        changed = False
        for k in range(K):
            best_tk = cur_tis[k]
            for ti in range(G):
                if ti == cur_tis[k]:
                    continue
                cand_tis = list(cur_tis)
                cand_tis[k] = ti
                b = _eval_wt(cur_w, cand_tis)
                if b < cur_bpb - 1e-9:
                    cur_bpb = b
                    best_tk = ti
                    changed = True
            cur_tis[k] = best_tk
        new_w, new_bpb = _opt_weights(cur_tis, cur_w)
        if new_bpb < cur_bpb - 1e-9:
            cur_w, cur_bpb = new_w, new_bpb
            changed = True
        if not changed:
            break

    # Strict holdout guard: keep calibrated temperatures only if strictly better than unit temps by > 1e-5 BPB
    if cur_bpb < bpb_unit - 1e-5:
        best_w = cur_w
        best_temps = [float(tau_grid[ti]) for ti in cur_tis]
        best_bpb = cur_bpb
        temp_status = "joint_temp_selected"
    else:
        best_w = best_w_unit
        best_temps = [1.0] * K
        best_bpb = bpb_unit
        temp_status = "unit_temp_kept"

    info = {
        "status": temp_status,
        "K": K,
        "weights": [round(x, 4) for x in best_w],
        "temps": [round(x, 4) for x in best_temps],
        "member_bpbs": [round(x, 6) for x in member_bpbs],
        "ensemble_bpb_unit": round(bpb_unit, 6),
        "ensemble_bpb": round(best_bpb, 6),
        "temp_gain": round(bpb_unit - best_bpb, 6),
        "gain_vs_best_member": round(min(member_bpbs) - best_bpb, 6),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return best_w, best_temps, info


def fit_rendercopy_bonus(
    out_dir: str,
    ctok: M.CopyTikTok,
    fit_wins: list,
    val_wins: list,
    val_bytes_total: float,
    device: torch.device,
    rank: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Out-of-sample 8-GPU parallel fitting & strict unseen-holdout gating of `<eos>`-safe
    Multi-Transducer RFC-8259 `rendercopy.Bonus` on top of the final (single or K-member) model.
    """
    import rendercopy as RC

    t0 = time.perf_counter()
    wrap = M.load(out_dir, device)

    def _collect(wins_list):
        rows = []
        nll_sum = 0.0
        with torch.no_grad():
            for (_, _, sf, ids_2d, ids_list, sel_mask) in wins_list:
                logits = wrap.logits(ids_2d)[0]
                T_w = ids_2d.shape[1]
                ids_1d = ids_2d[0]
                sel_pos = torch.nonzero(sel_mask, as_tuple=False).flatten() + (sf - 1)
                sel_pos = sel_pos[sel_pos < (T_w - 1)]
                if sel_pos.numel() == 0:
                    del logits
                    continue
                for i0 in range(0, sel_pos.numel(), 512):
                    z = sel_pos[i0 : i0 + 512]
                    lg = logits.index_select(0, z)
                    nll_sum += float(F.cross_entropy(lg, ids_1d[z + 1], reduction="sum").item())
                p, c, f = RC.candidates(ids_list, ctok)
                if len(p) > 0:
                    sel_np = sel_pos.cpu().numpy()
                    keep = np.isin(p, sel_np)
                    p, c, f = p[keep], c[keep], f[keep]
                    for i0 in range(0, len(p), 512):
                        z = torch.as_tensor(p[i0 : i0 + 512], device=device)
                        ck = torch.as_tensor(c[i0 : i0 + 512], device=device)
                        fk = torch.as_tensor(f[i0 : i0 + 512], device=device)
                        lg = logits.index_select(0, z)
                        g, lse, _ = RC.enrich(lg, ck, fk)
                        tgt = ids_1d[z + 1, None]
                        ll = lg.gather(1, tgt) - lse
                        hit = (ck == tgt) & (fk[:, :, 0] != 0)
                        rows.append((g.cpu(), ll.cpu(), hit.cpu()))
                del logits
        if not rows:
            return None, nll_sum
        return tuple(torch.cat(v, dim=0) for v in zip(*rows)), nll_sum

    fit_loc, fit_nll_loc = _collect(fit_wins)
    val_loc, val_nll_loc = _collect(val_wins)

    if use_ddp:
        all_parts = [None] * dist.get_world_size()
        dist.all_gather_object(all_parts, (fit_loc, val_loc, val_nll_loc))
    else:
        all_parts = [(fit_loc, val_loc, val_nll_loc)]

    rc_sd = None
    info = {"status": "skipped", "fit_s": round(time.perf_counter() - t0, 2)}
    if rank == 0:
        f_list = [p[0] for p in all_parts if p[0] is not None]
        v_list = [p[1] for p in all_parts if p[1] is not None]
        val_nll_tot = float(sum(p[2] for p in all_parts))
        if f_list and v_list and val_bytes_total > 0.0:
            tr_data = tuple(torch.cat(v, dim=0).to(device) for v in zip(*f_list))
            va_data = tuple(torch.cat(v, dim=0).to(device) for v in zip(*v_list))
            net = RC.Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=1e-3)

            def _cost(feats, ll, hit):
                b = net(feats)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1))

            n_tr = tr_data[0].shape[0]
            n_iters = 120 if smoke_mode else 500
            bs = min(512, n_tr)
            with torch.enable_grad():
                for _ in range(n_iters):
                    ind = torch.randint(n_tr, (bs,), device=device)
                    loss = _cost(*(v[ind] for v in tr_data)).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()

            net.eval()
            with torch.no_grad():
                gain_nats = -sum(
                    float(_cost(*(v[i : i + 1024] for v in va_data)).sum().item())
                    for i in range(0, va_data[0].shape[0], 1024)
                )
            ln2 = math.log(2.0)
            base_bpb = (val_nll_tot / val_bytes_total) / ln2
            gain_bpb = (gain_nats / val_bytes_total) / ln2
            min_gain = 0.0 if smoke_mode else 1e-4

            # Verify strict causality with rc_bonus active
            cau_diff = 0.0
            if gain_bpb > min_gain:
                wrap.rc_bonus = net
                T_chk = min(int(wrap.context), 256)
                g_rng = torch.Generator().manual_seed(7777)
                V_c = int(ctok.vocab_size)
                x = torch.randint(0, max(2, V_c - 12), (1, T_chk), generator=g_rng, dtype=torch.long)
                tc_id = int(ctok.special_tokens.get("<tool_call>", 0))
                tr_id = int(ctok.special_tokens.get("<tool_response>", 0))
                etr_id = int(ctok.special_tokens.get("</tool_response>", 0))
                if T_chk > 96 and tc_id > 0 and tr_id > 0 and etr_id > 0:
                    x[0, 10] = tr_id
                    x[0, 40] = etr_id
                    x[0, 50] = tc_id
                    x[0, T_chk // 3] = int(ctok.eos_id)
                y = x.clone()
                cut = T_chk // 2 + 13
                y[:, cut:] = torch.randint(0, max(2, V_c - 12), (1, T_chk - cut), generator=g_rng, dtype=torch.long)
                cau_diff = float((wrap.logits(x)[:, :cut] - wrap.logits(y)[:, :cut]).abs().max().item())
                if cau_diff <= 1e-3:
                    rc_sd = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
                    status = "selected"
                else:
                    status = f"causal_fail({cau_diff:.2e})"
            else:
                status = "rejected_no_gain"
            info = {
                "status": status,
                "val_base_bpb": round(base_bpb, 6),
                "val_gain_bpb": round(gain_bpb, 6),
                "fit_positions": int(n_tr),
                "val_positions": int(va_data[0].shape[0]),
                "causal_max_diff": round(cau_diff, 8),
                "fit_s": round(time.perf_counter() - t0, 2),
            }
        else:
            info = {"status": "insufficient_candidates", "fit_s": round(time.perf_counter() - t0, 2)}

    del wrap
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rc_sd, info


@torch.no_grad()
def calibrate_post_stack_temp(
    out_dir: str,
    ctok: M.CopyTikTok,
    local_wins: list,
    doc_bytes_np: np.ndarray,
    device: torch.device,
    rank: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Stage-4 strictly-causal, `<eos>`-isolated Bayesian Fixed-Share online temperature calibration
    (Herbster & Warmuth 1998; Guo et al. 2017; `sr-45` `#0632df6`, `sr-38` `6e02f47`) on top of the
    final post-RenderCopy ensemble/single model, zero 4 GiB clones, strictly unseen-repo gated.
    """
    from pointer import apply_causal_temp_mix, call_positions

    t0 = time.perf_counter()
    total_bytes = float(doc_bytes_np.sum())
    n_docs = int(len(doc_bytes_np))
    if total_bytes <= 0.0 or n_docs <= 0:
        return None, {"status": "skipped_empty"}

    wrap = M.load(out_dir, device)
    wrap.temp_cfg = None
    enter_id = int(getattr(wrap, "tc_open_id", -1))
    leave_id = int(getattr(wrap, "tc_close_id", -1))
    eot_id = int(getattr(wrap, "eot_id", -1))
    eos_id = int(getattr(wrap, "eos_id", int(ctok.eos_id)))
    if enter_id < 0:
        del wrap
        return None, {"status": "skipped_no_tc_token"}

    arms = [
        ("none", {"mode": "none"}),
        ("fixed_0.94", {"mode": "fixed", "beta": 0.94}),
        ("fixed_0.97", {"mode": "fixed", "beta": 0.97}),
        ("fixed_1.03", {"mode": "fixed", "beta": 1.03}),
        ("fixed_1.06", {"mode": "fixed", "beta": 1.06}),
        ("fs_90_100_112", {"mode": "fixed_share", "betas": [0.90, 1.00, 1.12], "prior": [0.20, 0.60, 0.20], "alpha_fs": 0.015}),
        ("fs_86_100_115", {"mode": "fixed_share", "betas": [0.86, 1.00, 1.15], "prior": [0.20, 0.60, 0.20], "alpha_fs": 0.015}),
        ("fs_92_100_108", {"mode": "fixed_share", "betas": [0.92, 1.00, 1.08], "prior": [0.20, 0.60, 0.20], "alpha_fs": 0.025}),
    ]
    if smoke_mode:
        arms = [arms[0], arms[3], arms[5]]

    n_arms = len(arms)
    doc_bits = torch.zeros((n_arms, n_docs), dtype=torch.float64, device=device)
    ln2 = math.log(2.0)

    for (_, d_idx, sf, ids_2d, _, sel_mask) in local_wins:
        ids_1d = ids_2d[0]
        T_w = int(ids_1d.shape[0])
        logits = wrap.logits(ids_2d)[0]
        tgt = ids_1d[sf:T_w]
        pos = call_positions(ids_1d, enter_id, leave_id, eot_id, eos=eos_id)
        orig_pos = logits.index_select(0, pos).clone() if int(pos.numel()) > 0 else None

        # Arm 0: baseline (identity)
        nll0 = F.cross_entropy(logits[sf - 1 : T_w - 1], tgt, reduction="none") / ln2
        doc_bits[0, d_idx] += nll0[sel_mask].double().sum()

        # Candidate arms: apply strictly in-place on `<tool_call>` rows, score, restore
        for ai in range(1, n_arms):
            if orig_pos is not None:
                apply_causal_temp_mix(
                    ids_1d, logits, enter_id, leave_id, eot_id, eos_id, arms[ai][1], inplace=True
                )
            nll_a = F.cross_entropy(logits[sf - 1 : T_w - 1], tgt, reduction="none") / ln2
            doc_bits[ai, d_idx] += nll_a[sel_mask].double().sum()
            if orig_pos is not None:
                logits[pos] = orig_pos

    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)

    doc_bits_np = doc_bits.cpu().numpy()
    active_docs = doc_bytes_np > 0.0
    n_active = int(active_docs.sum())
    base_bpb = float(doc_bits_np[0].sum() / total_bytes)
    scores = {}
    best_i = 0
    best_bpb = base_bpb
    best_wr = 0.0
    for ai, (aname, _) in enumerate(arms):
        bpb_a = float(doc_bits_np[ai].sum() / total_bytes)
        wr_a = float((doc_bits_np[ai, active_docs] < doc_bits_np[0, active_docs] - 1e-9).mean()) if (ai > 0 and n_active > 0) else 0.0
        scores[aname] = {"bpb": round(bpb_a, 6), "gain": round(base_bpb - bpb_a, 6), "win_rate": round(wr_a, 3)}
        if ai > 0 and bpb_a < best_bpb:
            best_bpb = bpb_a
            best_i = ai
            best_wr = wr_a

    gain = base_bpb - best_bpb
    chosen_cfg = None
    cau_diff = 0.0
    min_gain = 1e-4
    min_wr = 0.60 if n_active >= 5 else 0.50
    if best_i > 0 and gain >= min_gain and best_wr >= min_wr:
        cand_cfg = arms[best_i][1]
        if rank == 0:
            wrap.temp_cfg = cand_cfg
            T_chk = min(256, int(wrap.context))
            g_rng = torch.Generator().manual_seed(8888)
            V_c = int(ctok.vocab_size)
            x = torch.randint(0, max(2, V_c - 12), (1, T_chk), generator=g_rng, dtype=torch.long)
            if T_chk > 64 and enter_id > 0:
                x[0, 12] = enter_id
                x[0, T_chk // 3] = eos_id
                x[0, T_chk // 3 + 5] = enter_id
            y = x.clone()
            cut = T_chk // 2 + 11
            y[:, cut:] = torch.randint(0, max(2, V_c - 12), (1, T_chk - cut), generator=g_rng, dtype=torch.long)
            x = x.to(device)
            y = y.to(device)
            cau_diff = float((wrap.logits(x)[:, :cut] - wrap.logits(y)[:, :cut]).abs().max().item())
            if cau_diff <= 1e-4:
                chosen_cfg = cand_cfg
                status = f"selected:{arms[best_i][0]}"
            else:
                status = f"causal_fail({cau_diff:.2e})"
        else:
            status = "worker_done"
    else:
        status = f"rejected(best={arms[best_i][0]},gain={gain:+.6f},wr={best_wr:.2f})"

    info = {
        "status": status,
        "base_bpb": round(base_bpb, 6),
        "best_bpb": round(best_bpb, 6),
        "gain_bpb": round(gain, 6),
        "win_rate": round(best_wr, 3),
        "n_active_docs": n_active,
        "causal_max_diff": round(cau_diff, 8),
        "scores": scores,
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    del wrap
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return chosen_cfg, info


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def _parse_ensemble_specs(args):
    """Parse `--ensemble_specs` JSON list into per-member `(name, weight_time, Namespace)` tuples.
    Returns a 1-element list pointing directly to `args.out` when `--ensemble_specs` is empty.
    """
    raw = str(getattr(args, "ensemble_specs", "") or "").strip()
    if not raw:
        return [("single", 1.0, argparse.Namespace(**vars(args)))]
    specs = json.loads(raw)
    if not isinstance(specs, list) or len(specs) == 0:
        raise ValueError("--ensemble_specs must be a non-empty JSON list of dicts")
    out = []
    base_d = vars(args)
    for k, sp in enumerate(specs):
        if not isinstance(sp, dict):
            raise ValueError(f"ensemble spec[{k}] must be a dict")
        d = dict(base_d)
        name = str(sp.get("name", f"member_{k}"))
        wt = float(sp.get("weight_time", 1.0))
        seed_off = int(sp.get("seed_offset", k * 101))
        d["seed"] = int(base_d["seed"]) + seed_off
        for key, val in sp.items():
            if key in ("name", "weight_time", "seed_offset"):
                continue
            if key in d:
                d[key] = val
            else:
                raise ValueError(f"Unknown ensemble spec override key: {key}")
        if len(specs) > 1:
            d["out"] = os.path.join(args.out, f"member_{k}")
        out.append((name, max(1e-3, wt), argparse.Namespace(**d)))
    return out


def _train_one_member(
    margs,
    member_name: str,
    member_idx: int,
    n_members: int,
    mem_budget_s: float,
    t_wall0: float,
    shared: dict,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Train, optionally SWA-select, fit SessionPointer, calibrate 2TS DeepTurnTTT/Spherical DynEval,
    and save a single model member into `margs.out`. Assumes `clock.init()` was already called once.
    """
    ctok = shared["ctok"]
    toks = shared["toks"]
    offs = shared["offs"]
    cats_mmap = shared["cats_mmap"]
    tagger = shared["tagger"]
    probe_counts = shared["probe_counts"]
    w_tc_shell = shared["w_tc_shell"]
    w_reply = shared["w_reply"]
    anneal_min = shared["anneal_min"]
    sess_hashes = shared["sess_hashes"]
    shard_of = shared["shard_of"]
    eff_shards = shared["eff_shards"]
    holdout_docs = shared["holdout_docs"]
    holdout_set = shared["holdout_set"]
    holdout_texts = shared["holdout_texts"]
    p_inc = shared["p_inc"]
    repo_ids = shared["repo_ids"]
    sel_stats = shared["sel_stats"]
    meta_s = shared["meta_s"]
    meta_err = shared["meta_err"]
    t_tok_fit = shared["t_tok_fit"]
    retok_stats = shared["retok_stats"]
    pretag_s = shared["pretag_s"]
    tok_src_path = shared["tok_src_path"]
    local_wins = shared["local_wins"]
    doc_bytes_np = shared["doc_bytes_np"]
    n_tot_wins = shared["n_tot_wins"]

    loader = None
    extra_stream = None
    extra_prob_ref = [0.0]
    try:
        torch.manual_seed(margs.seed)
        resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=margs.seed + 777)

        # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule
        T_final = int(margs.seq_len)
        B_final = max(world, (int(margs.batch) // world) * world)
        s3_mult = max(1, int(getattr(margs, "stage3_b_mult", 1)))
        if margs.prog_3stage and T_final >= 512 and (margs.max_steps == 0 or margs.max_steps >= 6):
            if T_final <= 32768:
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
                (T1, B1, float(margs.stage1_end)),
                (T2, B2, float(margs.stage2_end)),
                (T3, B3, 2.0),
            ]
        else:
            stages = [(T_final, B_final, 2.0)]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

        win_sched = [int(x.strip()) for x in margs.window_schedule.split(",") if x.strip()] if margs.window_schedule else None
        holo_gammas = tuple(float(x.strip()) for x in margs.holo_gammas.split(",") if x.strip())
        layer_windows = []
        if str(getattr(margs, "arch", "mhgau")) == "qwen3_kvsconv_ve_softcap":
            swa_every_w = int(getattr(margs, "full_attn_every", 4))
            swa_win_w = int(margs.short_window)
            for l_i in range(margs.layers):
                is_full_w = (swa_win_w <= 0) or ((l_i + 1) % swa_every_w == 0) or (l_i == margs.layers - 1)
                layer_windows.append(-1 if is_full_w else swa_win_w)
        else:
            for l_i in range(margs.layers):
                if win_sched:
                    w_raw = int(win_sched[l_i % len(win_sched)])
                    layer_windows.append(-1 if (w_raw < 0 or l_i == margs.layers - 1) else w_raw)
                else:
                    pat = margs.window_pattern.upper()
                    is_long = (pat[l_i % len(pat)] == "L") or (l_i == margs.layers - 1)
                    layer_windows.append(-1 if is_long else int(margs.short_window))

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(margs.ctx_warmup), T_stage // 4)
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(margs.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=layer_windows,
            )

        epoch_cache = {}
        for (T_s, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        # 6. Build model (`qwen3_kvsconv_ve_softcap`, `inkling2`, or `mhgau`)
        arch_name = str(getattr(margs, "arch", "mhgau"))
        is_qwen3 = (arch_name == "qwen3_kvsconv_ve_softcap")
        is_inkling = (arch_name == "inkling2")
        is_mhgau = (not is_qwen3) and (not is_inkling)
        use_softcap = bool(int(getattr(margs, "logit_softcap", 0))) and is_qwen3
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        if is_qwen3:
            mcfg = dict(
                arch="qwen3_kvsconv_ve_softcap",
                vocab=ctok.vocab_size,
                bos_id=ctok.bos_id,
                eos_id=ctok.eos_id,
                eot_id=eot_id,
                hidden=margs.hidden,
                inter=margs.mlp_dim,
                layers=margs.layers,
                heads=margs.heads,
                kv_heads=margs.kv_heads,
                head_dim=margs.head_dim,
                rope_dim=margs.head_dim,
                rope_theta=float(margs.rope_theta),
                seq_len=T_final,
                swa_window=int(margs.short_window),
                full_attn_every=int(getattr(margs, "full_attn_every", 4)),
                num_ve_tables=int(getattr(margs, "num_ve_tables", 5)),
                use_sconv=bool(int(getattr(margs, "use_sconv", 1))),
                logit_softcap=use_softcap,
                o_init_scale=0.5,
                eps=1e-5,
                emb_dropout=float(margs.emb_dropout),
            )
            model = QM.Qwen3KVsconvVESoftcap(mcfg).to(device)
            model.reset_parameters(margs.seed)
            _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])
        elif is_inkling:
            mcfg = dict(
                IM.DEFAULT_INKLING_CONFIG,
                arch="inkling2",
                vocab=ctok.vocab_size,
                bos_id=ctok.bos_id,
                eos_id=ctok.eos_id,
                eot_id=eot_id,
                hidden=margs.hidden,
                inter=margs.mlp_dim,
                layers=margs.layers,
                heads=margs.heads,
                kv_heads=margs.kv_heads,
                head_dim=margs.head_dim,
                seq_len=T_final,
                loop_start=int(margs.ink_loop_start),
                loop_end=int(margs.ink_loop_end),
                loop_num_passes=int(margs.ink_n_loops),
                loop_gate_rank=int(margs.ink_message_gate_dim),
                sliding_window_size=int(margs.ink_sliding_window),
                rel_extent=int(margs.ink_rel_extent),
                d_rel=int(margs.ink_d_rel),
                qk_l2_clip_threshold=float(2.0 * math.sqrt(float(margs.head_dim))),
                rel_l2_clip_threshold=float(2.0 * math.sqrt(float(margs.ink_d_rel))),
                n_layers_per_attn_res_block=int(margs.ink_attn_res_block),
                sconv_kernel_size=int(margs.ink_sconv),
                emb_dropout=float(margs.emb_dropout),
                surface_buckets=0,
            )
            model = IM.Inkling2Mini(mcfg).to(device)
            model.reset_parameters(margs.seed)
            fa3_glob = fa3_win = bool(IM._HAS_TRITON and device.type == "cuda")
        else:
            mcfg = dict(
                M.CONFIG,
                arch="mhgau",
                vocab=ctok.vocab_size,
                bos_id=ctok.bos_id,
                eos_id=ctok.eos_id,
                eot_id=eot_id,
                layers=margs.layers,
                hidden=margs.hidden,
                mlp_dim=margs.mlp_dim,
                heads=margs.heads,
                kv_heads=margs.kv_heads,
                gate_groups=margs.gate_groups,
                head_dim=margs.head_dim,
                rope_dim=margs.rope_dim,
                seq_len=T_final,
                short_window=margs.short_window,
                window_pattern=margs.window_pattern,
                window_schedule=win_sched,
                rope_theta=margs.rope_theta,
                unet_skips=bool(margs.unet_skips),
                global_shift_nope=bool(margs.global_shift_nope),
                diag_beta_low=margs.diag_beta_low,
                diag_beta_high=margs.diag_beta_high,
                use_ctw_isocopy=bool(margs.use_ctw_isocopy),
                use_holo=bool(margs.use_holo),
                use_lexmix_v=bool(margs.use_lexmix_v),
                emb_dropout=float(margs.emb_dropout),
                use_ssmax=bool(margs.use_ssmax),
                use_ptr_sink=bool(margs.use_ptr_sink),
                use_recency=bool(margs.use_recency),
                use_lexsym_init=bool(margs.use_lexsym_init),
                s_iso_init=float(margs.s_iso_init),
                ctw0_diag_init=float(margs.ctw0_diag_init),
                ctw0_bias_init=float(margs.ctw0_bias_init),
                holo_gammas=holo_gammas,
                atom_init=float(margs.atom_init),
            )
            model = M.MHGAU(mcfg).to(device)
            model.reset_parameters(margs.seed)
            _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

        if margs.use_surface_emb:
            import lexical as LEX
            _surf_spec = list(ctok.special_tokens.values()) + list(getattr(ctok, "system_bodies", {}).values())
            s_rows = LEX.surface_rows(ctok.pb, tagger.canon_lut, _surf_spec).to(device)
            model.surface_rows = s_rows
            LEX.zero_non_owner_(model.embed.weight, s_rows)
            if int(getattr(margs, "use_surf_head", 1)):
                model.head_surface_rows = s_rows
                LEX.zero_non_owner_(model.lm_head.weight, s_rows)
            if rank == 0:
                print(
                    f"[{member_name} lexical] DualSurface(in=1,head={int(getattr(model, 'head_surface_rows', None) is not None)}), "
                    f"unique_per_ch={[int(torch.unique(s_rows[:, j]).numel()) for j in range(3)]}",
                    flush=True,
                )

        if not margs.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size, 1 if use_softcap else 0)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, margs.hidden, device, logit_softcap=use_softcap) if margs.smem_ce else False

        if margs.compile and device.type == "cuda":
            if member_idx > 0:
                try:
                    torch._dynamo.reset()
                except Exception:
                    pass
            try:
                torch._dynamo.config.recompile_limit = max(64, int(torch._dynamo.config.recompile_limit))
                if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
                    torch._dynamo.config.accumulated_recompile_limit = max(
                        256, int(torch._dynamo.config.accumulated_recompile_limit)
                    )
            except Exception:
                pass
            if is_qwen3:
                QM.compile_qwen3_blocks()
                OMH.compile_muonh()
            elif is_inkling:
                if device.type == "cuda" and hasattr(IM, "autotune_inkling_attn"):
                    attn_tune = IM.autotune_inkling_attn(
                        device,
                        H=int(mcfg["heads"]), KV=int(mcfg["kv_heads"]), hd=int(mcfg["head_dim"]),
                        d_rel=int(mcfg["d_rel"]), rel_ext=int(mcfg["rel_extent"]),
                        window=int(mcfg["sliding_window_size"]),
                        use_ddp=use_ddp, rank=rank,
                    )
                    if rank == 0:
                        print(f"[{member_name} inkling_attn] {attn_tune} fused_attnres={IM._FUSED_ATTNRES_MOD is not None}", flush=True)
                IM.compile_inkling_blocks()
                OMH.compile_muonh()
            else:
                OZ.compile_optim_helpers()

        if is_qwen3:
            opt = OMH.MuonH(
                model, rank=rank, world=world,
                mom_warm_steps=200,
                wd_emb=float(margs.wd_emb),
            )
            rope_cos, rope_sin = M.rope_tables(T_final, int(mcfg["rope_dim"]), float(mcfg["rope_theta"]), device)
        elif is_inkling:
            opt = OMH.MuonH(
                model, rank=rank, world=world,
                mom_warm_steps=200,
                wd_emb=float(margs.wd_emb),
            )
            rope_cos = rope_sin = None
        else:
            opt = OZ.ShardedSplitMuonH(
                model, rank=rank, world=world,
                horizon_b2=bool(margs.horizon_b2),
                mom_warm_steps=200,
                wd_emb=float(margs.wd_emb),
            )
            if margs.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()
            rope_cos, rope_sin = M.rope_tables(T_final, margs.rope_dim, margs.rope_theta, device)

        # Training-only Detached-Head `<tool_call>` TF-MTP-{2,3}
        use_mtp = (margs.mtp2_weight > 0.0 or margs.mtp3_weight > 0.0) and int(margs.mtp_cap) > 0
        mtp_cap = min(int(margs.mtp_cap), max_local_toks)
        if use_mtp:
            mtp_mod = ToolCallMTPAdapter(margs.hidden, eps=mcfg["eps"]).to(device)
            mtp_mod.init_weights(margs.seed)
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
                chunk=mtp_cap, vocab=ctok.vocab_size, hidden=margs.hidden, device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
        else:
            mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
            mtp_params = []

        use_erg = bool(int(getattr(margs, "extra_role_gate", 1)))
        # ExtraRoleGate (sr-29 #b7d098f): cats 0..8 = /data/train; cats 9..17 = /data/train/extra/
        # Dampens off-policy extra/ system (0.0), think/reply/tc_shell (0.25x), tool/user (0.35x)
        # while keeping full execution-verified <tool_args> (1.20x) + hindsight copy_src (1.00x).
        eg_ctx = 0.35 if use_erg else 1.0
        eg_sys = 0.00 if use_erg else 1.0
        eg_pol = 0.25 if use_erg else 1.0
        eg_arg = 1.20 if use_erg else 1.0
        eg_src = 1.00 if use_erg else 1.0
        eg_mtp_sh = 0.20 if use_erg else 0.50

        w_dead_lut = torch.tensor(
            [
                margs.w_tool, 0.0, 0.0, margs.w_think, 0.0, 0.0, 0.0, 0.0, 0.0,
                eg_ctx * margs.w_tool, 0.0, 0.0, eg_pol * margs.w_think, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [
                0.0, margs.w_sys, margs.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0,
                0.0, eg_sys * margs.w_sys, eg_ctx * margs.w_user, 0.0, eg_pol * w_reply, eg_pol * w_tc_shell, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, margs.w_copy_src,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, eg_src * margs.w_copy_src,
            ],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, eg_arg, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, eg_arg, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, eg_mtp_sh, 1.00, 1.00, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [
                True, False, True, True, False, False, True, True, True,
                True, False, True, True, False, False, True, True, True,
            ],
            dtype=torch.bool, device=device,
        )
        use_synth_prior = bool(int(getattr(margs, "synth_prior", 1)))
        if use_synth_prior:
            from pointer import tables as _ptr_tables
            from suffix_prior import target_odds as _target_odds
            _can_cpu, _em_cpu, _, _ = _ptr_tables(ctok, tagger.canon_lut)
            can_gpu = _can_cpu.to(device=device, dtype=torch.long)
            esc_ex_gpu = _em_cpu[1].to(device=device, dtype=torch.long)
            esc_can_gpu = _em_cpu[2].to(device=device, dtype=torch.long)
            flp_gpu = _em_cpu[4].to(device=device, dtype=torch.long)
            del _can_cpu, _em_cpu
        else:
            _target_odds = None
            can_gpu = esc_ex_gpu = esc_can_gpu = flp_gpu = None
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (margs.beta_conj_max > 0.0)

        ce_chunk_eff = min(int(margs.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=margs.hidden, device=device, world=world,
            surf_rows=getattr(model, "head_surface_rows", None),
        )
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]

        base_scale = (512.0 / margs.hidden) ** 0.5 * margs.lr_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        head_works = []
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
        use_direct_leaf = is_mhgau and ((device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON))

        def compute_aux_schedules(t_frac: float, af_cur: float):
            if t_frac <= margs.anneal_start:
                af_dead = 1.0
                af_src = 1.0
            else:
                a_prog = min(1.0, max(0.0, (t_frac - margs.anneal_start) / max(1e-6, 1.0 - margs.anneal_start)))
                af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

            p_cal = min(1.0, max(0.0, (t_frac - margs.stage2_end) / 0.20))
            w6_cur = (1.0 - p_cal) * margs.w_args_synth + p_cal * margs.w_args
            w7_cur = (1.0 - p_cal) * margs.w_args_copy + p_cal * margs.w_args

            if t_frac >= margs.stage2_end:
                stg12_scale = 0.0
            elif t_frac <= margs.stage1_end:
                stg12_scale = 1.0
            else:
                stg12_scale = 1.0 - (t_frac - margs.stage1_end) / max(1e-6, margs.stage2_end - margs.stage1_end)

            beta_conj_cur = (margs.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
            lam2_cur = (margs.mtp2_weight * stg12_scale) if use_mtp else 0.0
            lam3_cur = (margs.mtp3_weight * stg12_scale) if use_mtp else 0.0
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

        def run_step(
            batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None,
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
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 15) | (cat_tgt == 16)).to(torch.float32) * vf

            odds = None
            if use_synth_prior and (t_frac_cur > 0.16 or (0 < margs.max_steps <= 16 and t_frac_cur > 0.30)):
                odds = _target_odds(ids, tgt, pos_ids, can_gpu, esc_ex_gpu, esc_can_gpu, flp_gpu)
                a_mask = a_mask * (1.0 + odds)

            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt)
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                if odds is not None:
                    use_conj = use_conj & ((a_mask <= 1.0) | (odds <= 0.0))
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
                    # Group D `sr-56/fasttag-mtp-shift`: bit-exact reuse of shifted w2_cand
                    if idx2 is not None:
                        w3_cand = w2_cand[1:] * valid[:-2].to(torch.float32)
                    else:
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

            opt.zero_grads()
            if mtp_flat_buf is not None:
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv
            head_works.clear()

            # Annealed multi-epoch regularization: linearly decay emb_dropout and head_dropout -> 0.0 during cooldown
            da_start = float(getattr(margs, "drop_anneal_start", 0.75))
            if t_frac_cur <= da_start:
                drop_scale = 1.0
            else:
                drop_scale = max(0.0, 1.0 - (t_frac_cur - da_start) / max(1e-6, 1.0 - da_start))
            model.emb_dropout = (
                float(getattr(margs, "emb_dropout", 0.0)) * drop_scale
                if (model.training and lr_cur > 0.0)
                else 0.0
            )
            if hasattr(model, "neftune_eta"):
                model.neftune_eta = (
                    float(getattr(margs, "neftune_eta", 0.0)) * drop_scale
                    if (model.training and lr_cur > 0.0)
                    else 0.0
                )
            if is_qwen3:
                cos = rope_cos.index_select(0, pos_ids)
                sin = rope_sin.index_select(0, pos_ids)
                h = model.hidden(ids, cos, sin, cu, mx)
            elif is_inkling:
                h = model.hidden(ids, cu, mx)
            else:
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
            if do_prof:
                ev1.record()

            head_drop = float(getattr(margs, "head_dropout", 0.0)) * drop_scale
            h_ce = F.dropout(h, p=head_drop, training=True) if (head_drop > 0.0 and model.training and lr_cur > 0.0) else h
            loss_main = CK.FusedDenseBF16CE.apply(
                h_ce, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True, use_softcap,
            )

            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    e1_2 = model.embed_tokens(tgt.index_select(0, idx2)).detach()
                    z2 = mtp_mod.head2(h2_in, e1_2)
                    tgt2 = tgt.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, use_softcap,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    h3_in = h.index_select(0, idx3)
                    e1_3 = model.embed_tokens(tgt.index_select(0, idx3)).detach()
                    e2_3 = model.embed_tokens(tgt.index_select(0, idx3 + 1)).detach()
                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                    tgt3 = tgt.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, use_softcap,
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

            if is_mhgau and (not use_direct_leaf):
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
                    f"[prof_cuda_events {member_name} {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                    f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                    f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                    flush=True,
                )
            if is_mhgau and (not use_direct_leaf):
                opt.sync_fp32_to_model()
            return loss_main, st

        # 7. Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes (weights undone after)
        # Overlap background `/data/train/extra/` streaming producer spawn with warmup (0.00s setup overhead!)
        extra_mix_cfg = float(getattr(margs, "extra_mix", 0.0))
        if extra_mix_cfg > 0.0 and ES is not None:
            ex_dir = os.path.join(margs.data, "train", "extra")
            if not os.path.isdir(ex_dir):
                ex_dir = os.path.join(margs.data, "extra")
            ex_subs = tuple(s.strip() for s in str(getattr(margs, "extra_subsets", "b3,c8,a,c12,c11,b4")).split(",") if s.strip())
            extra_stream = ES.ExtraStreamProducer(
                ctok,
                extra_dir=ex_dir,
                subsets=ex_subs,
                rank=rank,
                world=world,
                chunk_T=T_final,
                resolved_only=bool(getattr(margs, "extra_resolved_only", 1)),
                exclude_repos=shared.get("exclude_repos", None),
                train_res1_repos=shared.get("train_res1_repos", None),
                target_sys_prompt=shared.get("target_sys_prompt", ""),
            )
            extra_prob_ref[0] = extra_mix_cfg if extra_stream.active else 0.0
            if rank == 0:
                print(
                    f"[{member_name}] extra_stream active={extra_stream.active} dir={ex_dir} "
                    f"subsets={ex_subs} res_only={bool(getattr(margs, 'extra_resolved_only', 1))} "
                    f"ex_repos={len(shared.get('exclude_repos', ()))} r1_repos={len(shared.get('train_res1_repos', ()))} "
                    f"oh_sys={len(shared.get('target_sys_prompt', ''))}B "
                    f"p={extra_mix_cfg:.2f} anneal=[{getattr(margs, 'extra_anneal_start', 0.50):.2f}->{getattr(margs, 'extra_anneal_end', 0.78):.2f}]",
                    flush=True,
                )

        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        for s_i, (T_s, B_s, _) in enumerate(stages):
            if device.type != "cuda" and s_i > 0:
                break
            n_warm = 2 if (s_i == 0 and margs.compile and device.type == "cuda") else 1
            warm_tf = 0.05 if s_i < 2 else 0.80
            warm_loader = StageLoader(
                toks, cats_mmap, T_s, B_s, rank, world, margs.seed + 1000,
                ctok.bos_id, ctok.eos_id, margs.work_match_block, epoch_cache, pack_fn,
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
            toks, cats_mmap, cur_T, cur_B, rank, world, margs.seed + 1000,
            ctok.bos_id, ctok.eos_id, margs.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
            extra_stream=extra_stream, extra_prob_ref=extra_prob_ref,
        )
        first_batch = loader.next(device)

        if rank == 0:
            n_params = sum(p.numel() for p in model.parameters())
            n_mtp_p = sum(p.numel() for p in mtp_params)
            print(
                f"[setup member={member_name} ({member_idx+1}/{n_members})] wall={time.perf_counter()-t_wall0:.1f}s "
                f"tok_fit={t_tok_fit:.1f}s retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={conj_stats} "
                f"arch={mcfg.get('arch','mhgau')}(L={margs.layers},D={margs.hidden},M={margs.mlp_dim},H={margs.heads}/{margs.kv_heads},wd_emb={margs.wd_emb}) "
                f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) mem_budget={mem_budget_s:.1f}s "
                f"FA3=(glob={fa3_glob},win={fa3_win}) triton_trunk={M.TK._HAS_TRITON} "
                f"smem_ce={smem_ok}(chunk={ce_chunk_eff}) "
                f"stages={[(t, b, e) for (t, b, e) in stages]} sel={sel_stats}",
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
        mem_clock_start = float(ctrl_t.item())

        # 8. Clocked Training Loop + Cooldown FP32 SWA Collection
        step = 0
        stage_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        stage_log = []
        elapsed_s = 0.0
        avg_dt = 0.08
        last_sync_step = 0
        last_sync_tot = 0.0
        dyn_calibrated = False
        dyn_cfg = {"enabled": False, "lr_head": 0.0}
        dyn_info = {"status": "disabled" if not margs.dyn_eval else "pending"}
        head_fisher = None
        swa_active = False
        swa_updates = 0
        smoke_mode = 0 < margs.max_steps <= 16
        swa_every_eff = 1 if smoke_mode else max(1, int(margs.swa_every))

        while True:
            step += 1
            stage_steps += 1
            total_tokens += cur_B * cur_T
            batch_cur = first_batch if step == 1 else loader.next(device)
            if step == 1:
                first_batch = None

            clock.start()

            if margs.max_steps > 0:
                t_frac_sched = (step - 0.5) / float(max(1, margs.max_steps))
            else:
                est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / max(1.0, mem_budget_s))

            lr_cur, af_cur, mom_cd_cur = clock_wsd_schedule(
                step=step,
                t_frac=t_frac_sched,
                peak_lr=peak_lr,
                warmup_steps=margs.warmup_steps,
                wsd_decay=margs.wsd_decay,
                min_lr_frac=margs.min_lr_frac,
                anneal_start=margs.anneal_start,
                anneal_min=anneal_min,
                mom_cooldown=bool(margs.mom_cooldown),
                batch_mult=cur_batch_mult,
                stage_steps=stage_steps,
                crit_batch_exp=margs.crit_batch_exp,
                sde_ramp_steps=margs.sde_ramp_steps,
            )
            ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * ratio

            # Two-Phase Pretrain -> In-Domain Anneal curriculum for `/data/train/extra/`
            if extra_stream is not None and extra_mix_cfg > 0.0:
                ex_s = float(getattr(margs, "extra_anneal_start", 0.50))
                ex_e = float(getattr(margs, "extra_anneal_end", 0.78))
                if t_frac_sched <= ex_s:
                    extra_prob_ref[0] = extra_mix_cfg
                elif t_frac_sched < ex_e:
                    extra_prob_ref[0] = extra_mix_cfg * ((ex_e - t_frac_sched) / max(1e-6, ex_e - ex_s))
                else:
                    extra_prob_ref[0] = 0.0
                    if extra_stream.active:
                        extra_stream.stop()

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
            )

            # Dual-Window Sharded FP32 Hyperball Cooldown SWA accumulation (wide [0.80..1.00] + tight [0.90..1.00])
            if margs.use_swa:
                t_frac_swa = (
                    (step / float(max(1, margs.max_steps)))
                    if margs.max_steps > 0
                    else min(1.0, (last_sync_tot + (step - last_sync_step) * avg_dt) / max(1.0, mem_budget_s))
                )
                if t_frac_swa >= float(margs.swa_wide_start_frac):
                    if not swa_active:
                        opt.swa_init(slot=0)
                        swa_active = True
                    if swa_updates == 0 or (step % swa_every_eff == 0):
                        opt.swa_update(slot=0)
                        swa_updates += 1
                if t_frac_swa >= float(margs.swa_start_frac):
                    if opt.swa_count(1) == 0:
                        opt.swa_init(slot=1)
                        opt.swa_update(slot=1)
                    elif step % swa_every_eff == 0:
                        opt.swa_update(slot=1)

            # Optional legacy in-clock `dyn_eval` when `--use_deep_ttt 0 --dyn_eval 1`
            should_cal_now = (
                bool(margs.dyn_eval)
                and (not bool(margs.use_deep_ttt))
                and (not dyn_calibrated)
                and (
                    (margs.max_steps > 0 and step == margs.max_steps)
                    or (margs.max_steps == 0 and elapsed_s >= max(0.0, mem_budget_s - 18.0))
                )
            )
            if should_cal_now:
                model.eval()
                row_nu = opt.sync_fp32_to_model()
                head_fisher = build_head_fisher_precond(
                    row_nu, opt.cum_b2_head, prior_alpha=margs.fisher_prior_alpha
                )
                dyn_cfg, dyn_info = calibrate_dynamic_eval(
                    model, ctok, head_fisher, holdout_texts,
                    seq_len=T_final, dyn_chunk=margs.dyn_chunk,
                    device=device, rank=rank, world=world, use_ddp=use_ddp,
                    smoke_mode=smoke_mode,
                )
                model.train()
                dyn_calibrated = True

            go = clock.stop()

            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (not go)
                or should_cal_now
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (margs.max_steps == 0 and elapsed_s >= max(0.0, mem_budget_s - 24.0))
            )
            if near_boundary:
                if rank == 0:
                    ctrl_t[0] = float(clock.total()) - mem_clock_start
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = max(0.0, float(ctrl_t.item()))
                if step > last_sync_step and not should_cal_now:
                    avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                elapsed_s = new_tot
            else:
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

            if rank == 0 and (step == 1 or step % margs.log_every == 0 or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = max(0.0, float(clock.total()) - mem_clock_start)
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                ex_str = f" ex=({extra_prob_ref[0]:.2f},{extra_stream.popped_seqs})" if extra_stream is not None else ""
                print(
                    f"[{member_name}] step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                    f"swa={swa_updates}{ex_str} gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                    flush=True,
                )

            stop_wall = (margs.max_steps == 0 and elapsed_s >= mem_budget_s)
            if not go or stop_wall or (margs.max_steps > 0 and step >= margs.max_steps):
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

            t_frac_next = (step / float(max(1, margs.max_steps))) if margs.max_steps > 0 else (elapsed_s / max(1.0, mem_budget_s))
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if margs.max_steps == 0 and not near_boundary:
                    if rank == 0:
                        ctrl_t[0] = float(clock.total()) - mem_clock_start
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = max(0.0, float(ctrl_t.item()))
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = elapsed_s / max(1.0, mem_budget_s)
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
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, margs.seed + 1000,
                        ctok.bos_id, ctok.eos_id, margs.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                        extra_stream=extra_stream, extra_prob_ref=extra_prob_ref,
                    )
                    if rank == 0:
                        print(
                            f"[{member_name} stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                            f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                            flush=True,
                        )

        loader.stop()
        loader = None
        if extra_stream is not None:
            extra_stream.stop()
            extra_stream = None
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train_done = max(0.0, float(clock.total()) - mem_clock_start) if rank == 0 else elapsed_s

        del ce_ws
        if mtp_ws is not None:
            del mtp_ws
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Holdout-gated Dual-Window FP32 Hyperball Cooldown SWA selection (or exact final FP32 sync)
        if is_qwen3 and hasattr(QM, "uncompile_qwen3_blocks"):
            QM.uncompile_qwen3_blocks()
        if is_inkling and hasattr(IM, "uncompile_inkling_blocks"):
            IM.uncompile_inkling_blocks()
        model.emb_dropout = 0.0
        if hasattr(model, "neftune_eta"):
            model.neftune_eta = 0.0
        model.eval()
        if margs.use_swa and (opt.swa_count(0) >= 1 or opt.swa_count(1) >= 1) and float(doc_bytes_np.sum()) > 0.0:
            if opt.swa_count(0) >= 1:
                opt.swa_update(slot=0)
            if opt.swa_count(1) >= 1:
                opt.swa_update(slot=1)
            _, row_nu_final, swa_info = select_swa_alpha(
                model, opt, ctok, local_wins, doc_bytes_np, T_final, device, use_ddp,
            )
            if rank == 0:
                print(f"[{member_name} swa] {swa_info}", flush=True)
        else:
            opt.swa_free()
            row_nu_final = opt.sync_fp32_to_model()
            swa_info = {"status": f"skipped(wide={opt.swa_count(0)},tight={opt.swa_count(1)})"}

        # Fold factorized surface-sharing input embedding into standard `embed.weight` (zero inference overhead)
        model.fold_surface_rows()

        # Zero-FLOP pure-static 1/tau* temperature fold on unseen-repo `holdout_docs` (`n_members == 1`; K>1 calibrates jointly)
        static_temp_info = {"status": "skipped"}
        if n_members == 1 and float(doc_bytes_np.sum()) > 0.0:
            static_temp_info = calibrate_static_inv_temp(
                model, ctok, local_wins, doc_bytes_np, T_final, device, use_ddp, mcfg,
            )
            if rank == 0:
                print(f"[{member_name} static_temp] {static_temp_info}", flush=True)

        # Measure exact `train_probe_bpb` vs `unseen_holdout_bpb` memorization gap (100% /data/train)
        mem_gap_info = {"status": "skipped"}
        tp_wins = shared.get("train_probe_wins", [])
        tp_bytes = shared.get("train_probe_bytes_np", np.zeros((0,), dtype=np.float64))
        if float(doc_bytes_np.sum()) > 0.0 and float(tp_bytes.sum()) > 0.0:
            t_gap0 = time.perf_counter()
            tp_bpb = eval_static_windows_bpb(model, ctok, tp_wins, tp_bytes, T_final, device, use_ddp)
            ho_bpb = float(static_temp_info.get("bpb_best", swa_info.get("bpb_best", float("nan"))))
            if not math.isfinite(ho_bpb):
                ho_bpb = eval_static_windows_bpb(model, ctok, local_wins, doc_bytes_np, T_final, device, use_ddp)
            mem_gap_info = {
                "status": "measured",
                "train_probe_bpb": round(tp_bpb, 6),
                "unseen_holdout_bpb": round(ho_bpb, 6),
                "memorization_gap": round(ho_bpb - tp_bpb, 6),
                "train_probe_bytes": int(round(float(tp_bytes.sum()))),
                "holdout_bytes": int(round(float(doc_bytes_np.sum()))),
                "eval_s": round(time.perf_counter() - t_gap0, 2),
            }
            if rank == 0:
                print(f"[{member_name} memorization_gap] {mem_gap_info}", flush=True)

        head_fisher = build_head_fisher_precond(
            row_nu_final, opt.cum_b2_head, prior_alpha=margs.fisher_prior_alpha
        )
        ttt_precond = opt.export_ttt_precond()

        # Post-trunk SessionPointer fit + Unified 2TS DeepTurnTTT / Spherical DynEval Tournament
        pointer_head = None
        pointer_s = 0.0
        if margs.use_pointer:
            if rank == 0:
                os.makedirs(margs.out, exist_ok=True)
            if use_ddp:
                dist.barrier()
            t_ptr0 = time.perf_counter()
            import fit_pointer as FP
            ptr_iters = min(int(margs.pointer_iters), 8) if smoke_mode else int(margs.pointer_iters)
            pointer_head = FP.fit(
                model, ctok, toks, cats_mmap, offs, tagger,
                rank, world, margs.seed, holdout_docs, margs.out,
                n_iters=ptr_iters, ptr_fit_docs=shared.get("ptr_fit_docs", None),
            )
            pointer_s = time.perf_counter() - t_ptr0
            if rank == 0:
                print(
                    f"[{member_name} pointer] fit done in {pointer_s:.2f}s (iters={ptr_iters}, "
                    f"oof_docs={len(shared.get('ptr_fit_docs', []))})",
                    flush=True,
                )

        ttt_cfg = {"name": "static_ptr", "enabled": False, "use_pointer": bool(pointer_head is not None)}
        ttt_info = {"status": "disabled"}
        if margs.use_deep_ttt:
            mem_max_score_s = max(115.0, float(margs.ttt_max_score_s) / float(max(1, n_members)))
            if smoke_mode:
                mem_max_score_s = max(250.0, mem_max_score_s)
            ttt_cfg, chosen_dyn, ttt_info = calibrate_deep_ttt(
                model, ctok, head_fisher, ttt_precond, pointer_head,
                local_wins, doc_bytes_np, n_tot_wins,
                seq_len=T_final, device=device, rank=rank, world=world, use_ddp=use_ddp,
                max_score_s=mem_max_score_s, use_sph_dyn=bool(margs.use_sph_dyn), smoke_mode=smoke_mode,
            )
            dyn_cfg = chosen_dyn
            if rank == 0:
                print(f"[{member_name} deep_ttt] cal={ttt_info}", flush=True)

        if rank == 0:
            os.makedirs(margs.out, exist_ok=True)
            if n_members == 1:
                ctok.save(os.path.join(margs.out, "custom_tok.json"))
            torch.save(model.state_dict(), os.path.join(margs.out, "model.pt"))
            torch.save(head_fisher.cpu(), os.path.join(margs.out, "head_fisher.pt"))
            torch.save(ttt_precond, os.path.join(margs.out, "ttt_precond.pt"))
            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            cfg_out = {
                "model": mcfg,
                "tokenizer_path": tok_src_path,
                "dyn_eval": dyn_cfg,
                "ttt_eval": ttt_cfg,
                "train_summary": {
                    "member": member_name,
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
                    "swa": swa_info,
                    "static_temp": static_temp_info,
                    "memorization_gap": mem_gap_info,
                    "dyn_calibration": dyn_info,
                    "pointer_s": round(pointer_s, 2),
                    "ttt_calibration": ttt_info,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            with open(os.path.join(margs.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done {member_name}] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                f"swa={swa_info.get('best_alpha', None)} ttt_cfg={ttt_cfg} dyn_cfg={dyn_cfg}",
                flush=True,
            )

        # Free GPU memory cleanly before any subsequent ensemble member or ensemble calibration
        del model, opt, head_fisher, ttt_precond, pointer_head
        if mtp_mod is not None:
            del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if use_ddp:
            dist.barrier()
        return margs.out
    finally:
        if loader is not None:
            loader.stop()
        if extra_stream is not None:
            extra_stream.stop()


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
            dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=1800))
        else:
            dist.init_process_group("gloo")
            device = torch.device("cpu")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    retok_tmp_dir = None
    _run_ok = False
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                torch._dynamo.config.cache_size_limit = 64
                if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
                    torch._dynamo.config.accumulated_cache_size_limit = 256
            except Exception:
                pass

        member_specs = _parse_ensemble_specs(args)
        n_members = len(member_specs)
        is_ensemble = n_members > 1

        train_dir = os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)

        # 1. Start async streaming metadata scan on rank 0 BEFORE BPE fit + parallel retok
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

        need_holdout = bool(
            args.dyn_eval or args.use_pointer or args.use_deep_ttt or args.use_swa or args.use_rendercopy or is_ensemble
        )
        pre_hold_src = set()
        if need_holdout and args.dyn_holdout_docs > 0 and len(src_offs) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(len(src_offs), size=min(64, len(src_offs) // 8), replace=False)
            pre_hold_src = set(int(x) for x in cand_pool)

        # 2. Fit shared IsoHomoCopyTikTok BPE strictly on `--data/train`
        t_tok0 = time.perf_counter()
        tok_err = [None]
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
                    use_sys_macro=bool(args.use_sys_macro),
                )
                ctok.save(tok_out_tmp)
            except Exception as _e:
                import traceback
                traceback.print_exc()
                tok_err = [repr(_e)]
        if use_ddp:
            dist.broadcast_object_list(tok_err, src=0)
        if tok_err[0] is not None:
            raise RuntimeError(f"rank-0 fit_copy_tokenizer failed: {tok_err[0]}")
        if rank != 0:
            ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Multi-rank parallel corpus re-tokenization + 9-category pre-tagging
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join metadata scan + Within-Repo PPS + Unseen Holdout Split
        if rank == 0:
            try:
                raw_meta, meta_s, meta_err = meta_scanner.join()
                if raw_meta is not None and len(doc_indices) != len(src_offs):
                    res_full, repos_full, insts_full, langs_full, srcs_full = raw_meta
                    idx_np = np.asarray(doc_indices, dtype=np.int64)
                    meta = (
                        res_full[idx_np],
                        [repos_full[int(i)] for i in idx_np],
                        [insts_full[int(i)] for i in idx_np],
                        [langs_full[int(i)] for i in idx_np],
                        [srcs_full[int(i)] for i in idx_np],
                    )
                else:
                    meta = raw_meta
                res_for_probe = meta[0] if meta is not None else None
                prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                    toks, offs, tagger, args.stratify_shards, args.seed + 1000
                )
                k_hold = int(args.dyn_holdout_docs) if need_holdout else 0
                if 0 < args.max_steps <= 16 and need_holdout:
                    k_hold = min(4, max(2, len(offs) // 16))
                k_ptr = int(args.pointer_holdout_docs) if (args.use_pointer and len(offs) >= 1024 and not (0 < args.max_steps <= 16)) else 0
                all_hold = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold + k_ptr, args.seed, args.seq_len)
                holdout_docs = sorted(int(x) for x in all_hold[:k_hold])
                ptr_fit_docs = sorted(int(x) for x in all_hold[k_hold:]) if (k_ptr > 0 and len(all_hold) > k_hold) else []
                holdout_set = set(holdout_docs) | set(ptr_fit_docs)
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, meta, prompt_hashes, holdout_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                )
                k_tp = int(getattr(args, "train_probe_docs", 32)) if need_holdout else 0
                if 0 < args.max_steps <= 16 and k_tp > 0:
                    k_tp = min(4, max(2, len(offs) // 16))
                train_probe_docs = []
                if k_tp > 0 and len(offs) > len(holdout_set) + 4:
                    rng_tp = np.random.default_rng((args.seed, 4242))
                    if res_for_probe is not None and int(np.sum(res_for_probe == 1)) >= k_tp * 2:
                        tp_cands = [
                            i for i in range(len(offs))
                            if i not in holdout_set and res_for_probe[i] == 1 and int(offs[i, 1] - offs[i, 0]) >= 512
                        ]
                    else:
                        tp_cands = [
                            i for i in range(len(offs))
                            if i not in holdout_set and int(offs[i, 1] - offs[i, 0]) >= 512
                        ]
                    if tp_cands:
                        rng_tp.shuffle(tp_cands)
                        train_probe_docs = sorted(int(x) for x in tp_cands[: min(k_tp, len(tp_cands))])
                # Extract unseen-holdout repo_keys (0% SWA val leak), primary train res=1 repo_keys (Tier R0/R1
                # priority), and /data/train's exact OpenHands system prompt (for OpenHandsNorm on c8/c11/c12).
                exclude_repos = frozenset()
                train_res1_repos = frozenset()
                if meta is not None:
                    _m_res, _m_repos = meta[0], meta[1]
                    exclude_repos = frozenset(_m_repos[i] for i in holdout_set if i < len(_m_repos) and _m_repos[i])
                    train_res1_repos = frozenset(
                        _m_repos[i] for i in range(len(_m_repos)) if int(_m_res[i]) == 1 and _m_repos[i]
                    )
                target_sys_prompt = ""
                for _cand_i in range(min(32, len(src_offs))):
                    _b0, _, _ = src_dec.decode_body(src_toks, int(src_offs[_cand_i, 0]), int(src_offs[_cand_i, 1]))
                    if _b0.startswith("<|start_header_id|>system<|end_header_id|>") and "OpenHands" in _b0[:512]:
                        _pe = _b0.find("<|eot_id|>")
                        if 0 < _pe < 16384:
                            target_sys_prompt = _b0[:_pe + len("<|eot_id|>")]
                            break
                plan_pkg = ("ok", (sess_hashes, shard_of, n_prompts, eff_shards, holdout_docs, ptr_fit_docs, train_probe_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err, exclude_repos, train_res1_repos, target_sys_prompt))
            except Exception as _e:
                import traceback
                traceback.print_exc()
                plan_pkg = ("failed", repr(_e))
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if plan_pkg is None or plan_pkg[0] != "ok":
            raise RuntimeError(f"rank-0 plan_pkg failed: {plan_pkg}")
        sess_hashes, shard_of, n_prompts, eff_shards, holdout_docs, ptr_fit_docs, train_probe_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err, exclude_repos, train_res1_repos, target_sys_prompt = plan_pkg[1]
        holdout_set = set(holdout_docs) | set(ptr_fit_docs)

        holdout_texts = []
        if need_holdout:
            for d_i in holdout_docs:
                src_i = int(doc_indices[d_i])
                slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                holdout_texts.append(s_txt)

        # Matched in-training `resolved=1` sessions to measure train-vs-unseen-holdout memorization gap
        train_probe_texts = []
        if need_holdout and train_probe_docs:
            for d_i in train_probe_docs:
                src_i = int(doc_indices[d_i])
                slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                train_probe_texts.append(s_txt)

        smoke_mode = 0 < args.max_steps <= 16
        local_wins, doc_bytes_np, n_tot_wins = (
            prepare_balanced_holdout_windows(
                ctok, holdout_texts, int(args.seq_len), device, rank, world,
                max_wins_per_doc=2, smoke_mode=smoke_mode,
            )
            if holdout_texts
            else ([], np.zeros((0,), dtype=np.float64), 0)
        )
        train_probe_wins, train_probe_bytes_np, _ = (
            prepare_balanced_holdout_windows(
                ctok, train_probe_texts, int(args.seq_len), device, rank, world,
                max_wins_per_doc=2, smoke_mode=smoke_mode,
            )
            if train_probe_texts
            else ([], np.zeros((0,), dtype=np.float64), 0)
        )

        # Initialize global training clock ONCE at root `args.out`
        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        post_per_mem = (
            40.0
            + (24.0 if args.use_pointer else 0.0)
            + (45.0 if args.use_deep_ttt else 0.0)
            + (10.0 if args.use_swa else 0.0)
        )
        ens_cal_reserve = (
            ((24.0 * n_members) if is_ensemble else 0.0)
            + (40.0 if args.use_rendercopy else 0.0)
            + (15.0 if args.use_post_temp else 0.0)
        )

        def _sync_wall_so_far():
            w_t = torch.tensor([time.perf_counter() - t_wall0], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(w_t, src=0)
            return float(w_t.item())

        wall_init = _sync_wall_so_far()
        if args.target_train_wall > 0.0:
            total_train_budget_s = min(
                raw_budget_s,
                max(30.0 * n_members, float(args.target_train_wall) - wall_init - n_members * post_per_mem - ens_cal_reserve),
            )
        else:
            total_train_budget_s = raw_budget_s

        if rank == 0:
            print(
                f"[clock] n_members={n_members} raw_budget={raw_budget_s:.1f}s "
                f"target_wall={args.target_train_wall:.1f}s total_train_budget={total_train_budget_s:.1f}s "
                f"holdout_wins={n_tot_wins}(local={len(local_wins)})",
                flush=True,
            )

        shared = dict(
            ctok=ctok,
            toks=toks,
            offs=offs,
            cats_mmap=cats_mmap,
            tagger=tagger,
            probe_counts=probe_counts,
            w_tc_shell=w_tc_shell,
            w_reply=w_reply,
            anneal_min=anneal_min,
            sess_hashes=sess_hashes,
            shard_of=shard_of,
            eff_shards=eff_shards,
            holdout_docs=holdout_docs,
            ptr_fit_docs=ptr_fit_docs,
            holdout_set=holdout_set,
            holdout_texts=holdout_texts,
            p_inc=p_inc,
            repo_ids=repo_ids,
            sel_stats=sel_stats,
            meta_s=meta_s,
            meta_err=meta_err,
            t_tok_fit=t_tok_fit,
            retok_stats=retok_stats,
            pretag_s=pretag_s,
            tok_src_path=tok_src_path,
            local_wins=local_wins,
            doc_bytes_np=doc_bytes_np,
            n_tot_wins=n_tot_wins,
            train_probe_wins=train_probe_wins,
            train_probe_bytes_np=train_probe_bytes_np,
            exclude_repos=exclude_repos,
            train_res1_repos=train_res1_repos,
            target_sys_prompt=target_sys_prompt,
        )

        member_dirs = []
        for k, (mname, wt, margs) in enumerate(member_specs):
            rem_wt = sum(w_i for (_, w_i, _) in member_specs[k:])
            rem_m = n_members - k
            cur_wall = _sync_wall_so_far()
            clk_t = torch.tensor([float(clock.total())], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(clk_t, src=0)
            rem_clk = max(30.0 * rem_m, raw_budget_s - float(clk_t.item())) if math.isfinite(raw_budget_s) else float("inf")
            if args.target_train_wall > 0.0:
                rem_wall = max(
                    30.0 * rem_m,
                    float(args.target_train_wall) - cur_wall - rem_m * post_per_mem - ens_cal_reserve,
                )
                rem_avail = min(rem_clk, rem_wall)
            else:
                rem_avail = rem_clk
            mem_budget_s = max(30.0, rem_avail * (wt / max(1e-9, rem_wt)))
            mdir = _train_one_member(
                margs, mname, k, n_members, mem_budget_s, t_wall0, shared,
                device, rank, world, use_ddp,
            )
            member_dirs.append(mdir)

        if is_ensemble:
            ens_weights, ens_temps, ens_info = calibrate_ensemble_weights(
                member_dirs, ctok, local_wins, doc_bytes_np, device, rank, use_ddp,
            )
            if rank == 0:
                ctok.save(os.path.join(args.out, "custom_tok.json"))
                root_cfg = {
                    "tokenizer_path": tok_src_path,
                    "ensemble": {
                        "members": [os.path.relpath(d, args.out) for d in member_dirs],
                        "weights": [float(w) for w in ens_weights],
                        "temps": [float(t) for t in ens_temps],
                        "seq_len": int(args.seq_len),
                        "calibration": ens_info,
                    },
                    "train_summary": {
                        "n_members": n_members,
                        "total_clock_s": round(float(clock.total()), 3),
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "ensemble_calibration": ens_info,
                    },
                }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(root_cfg, f, indent=2)
                print(f"[done ensemble] K={n_members} cal={ens_info} wall={time.perf_counter()-t_wall0:.1f}s", flush=True)

        if use_ddp:
            dist.barrier()

        if args.use_rendercopy and n_tot_wins > 0:
            rc_fit_wins = []
            rc_val_wins = local_wins
            rc_val_bytes = float(doc_bytes_np.sum())
            rc_has_both = False
            if len(ptr_fit_docs) >= 8:
                rc_doc_ids = ptr_fit_docs[: int(args.rc_fit_docs)]
                rc_texts = []
                for d_i in rc_doc_ids:
                    src_i = int(doc_indices[d_i])
                    slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                    s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                    rc_texts.append(s_txt)
                rc_fit_wins, _, n_rc_fit_tot = prepare_balanced_holdout_windows(
                    ctok, rc_texts, int(args.seq_len), device, rank, world,
                    max_wins_per_doc=2, smoke_mode=smoke_mode,
                )
                rc_has_both = (n_rc_fit_tot > 0 and n_tot_wins > 0)
            else:
                # Smoke-mode fallback when ptr_fit_docs is empty: disjoint doc split on holdout
                n_hd = len(holdout_texts)
                val_doc_ids = {i for i in range(n_hd) if (i % 4 == 0)}
                rc_fit_wins = [w for w in local_wins if w[1] not in val_doc_ids]
                rc_val_wins = [w for w in local_wins if w[1] in val_doc_ids]
                rc_val_bytes = float(sum(doc_bytes_np[i] for i in val_doc_ids))
                rc_has_both = (n_hd >= 2 and len(val_doc_ids) > 0 and len(val_doc_ids) < n_hd)
            if rc_has_both and rc_val_bytes > 0.0:
                rc_sd, rc_info = fit_rendercopy_bonus(
                    args.out, ctok, rc_fit_wins, rc_val_wins, rc_val_bytes,
                    device, rank, use_ddp, smoke_mode=smoke_mode,
                )
                if rank == 0:
                    cfg_p = os.path.join(args.out, "config.json")
                    with open(cfg_p, "r", encoding="utf-8") as f:
                        cur_cfg = json.load(f)
                    if rc_sd is not None:
                        if is_ensemble and "ensemble" in cur_cfg:
                            cur_cfg["ensemble"]["rc_bonus"] = rc_sd
                        else:
                            cur_cfg["rc_bonus"] = rc_sd
                    cur_cfg.setdefault("train_summary", {})["rendercopy"] = rc_info
                    cur_cfg["train_summary"]["wall_s"] = round(time.perf_counter() - t_wall0, 2)
                    with open(cfg_p, "w", encoding="utf-8") as f:
                        json.dump(cur_cfg, f, indent=2)
                    print(f"[rendercopy] {rc_info} wall={time.perf_counter()-t_wall0:.1f}s", flush=True)

        if use_ddp:
            dist.barrier()

        if args.use_post_temp and n_tot_wins > 0 and float(doc_bytes_np.sum()) > 0.0:
            temp_cfg, temp_info = calibrate_post_stack_temp(
                args.out, ctok, local_wins, doc_bytes_np, device, rank, use_ddp, smoke_mode=smoke_mode
            )
            if rank == 0:
                cfg_p = os.path.join(args.out, "config.json")
                with open(cfg_p, "r", encoding="utf-8") as f:
                    cur_cfg = json.load(f)
                if temp_cfg is not None:
                    if is_ensemble and "ensemble" in cur_cfg:
                        cur_cfg["ensemble"]["temp_cfg"] = temp_cfg
                    else:
                        cur_cfg["temp_cfg"] = temp_cfg
                cur_cfg.setdefault("train_summary", {})["post_temp"] = temp_info
                cur_cfg["train_summary"]["wall_s"] = round(time.perf_counter() - t_wall0, 2)
                with open(cfg_p, "w", encoding="utf-8") as f:
                    json.dump(cur_cfg, f, indent=2)
                print(f"[post_temp] {temp_info} wall={time.perf_counter()-t_wall0:.1f}s", flush=True)

        _run_ok = True
    finally:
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
