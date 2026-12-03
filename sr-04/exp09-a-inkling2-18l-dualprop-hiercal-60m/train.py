"""Group [A][60m] Hopper SM90 18L Unlooped Fourier-FA3 `Inkling 2 Mini` Speedrun Trainer
(`sr-04/exp09-a-inkling2-18l-dualprop-hiercal-60m`):
`18L x 1024D` Unlooped `Inkling 2 Mini` (`loop_num_passes=1`, `D=1024, I=3072, H=16, KV=4, hd=64`,
`n_layers_per_attn_res_block=6`; `5:1` SWA-1024 : Fourier-FA3 `SplitBandInklingAttn` Full-32K, single-pass SM90 fused
`inkling_attnres`, packed zero-graph-break QKV/Sink/Rel & SwiGLU GEMMs + paired KV `static_sconv`, `HydraLexicalMemory`
`{2,3,skip-2,4}`-gram, `MSAR-12`, `Q-Canon` + `Canon-D`, `LexSym` `indep_head`, `SmearGate`, Compile-Away `DualSurface`,
`ArgsOnly-LSE0(mpt=8.0)`) + Dual-Stream Power-2 QMC Proportional `<tool_args>` Window Sampling (`gamma=2.0, alpha=0.02`)
+ Step-0 `/data/train/extra/` UST Streaming (`p_a=0.22, p_b=0.10`) with Zero-Skip Per-Lane Primary Cursors + Window-Sharded
Unpadded Eval + 4-Way Repo-Disjoint Distributed `ResBias + 3-Level Hierarchical post_id_inv_tau[V]` Calibration.
"""
import os
import time

_T_PROC0 = time.perf_counter()

# Per-rank isolated /tmp JIT caches BEFORE `import torch` / `triton` (even if pre-set by launcher)
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
for _ek, _sub in (
    ("TRITON_CACHE_DIR", "triton"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("TORCH_EXTENSIONS_DIR", "torch_ext"),
    ("CUDA_CACHE_PATH", "nv_cache"),
):
    _ev = os.environ.get(_ek, "").rstrip("/")
    if not _ev:
        os.environ[_ek] = f"{_jit_root}/{_sub}"
    elif not _ev.endswith(f"/r{_local_rank_env}") and not _ev.endswith(f"_r{_local_rank_env}"):
        os.environ[_ek] = f"{_ev}/r{_local_rank_env}"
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
from atomic_tagger import AtomicThinkMixin
from bpe_buffer import worker_encoder
import cuda_kernels as CK
import extra_stream as EXS
import inkling_attnres as AR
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
    ap.add_argument("--layers", type=int, default=18)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--loop_start", type=int, default=6)
    ap.add_argument("--loop_end", type=int, default=12)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=6)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--checkpoint_mode", type=str, default="none")
    # Group [A] 18L Unlooped Fourier-FA3 Inkling 2 Mini Architectural Controls (`0.000s` extra eval overhead)
    ap.add_argument("--attn_bias_mode", type=str, default="hyb")
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--use_lexsym", type=int, default=1)
    ap.add_argument("--use_fourier_attn", type=int, default=1)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--use_sublayer_scale", type=int, default=1)
    ap.add_argument("--post_attn_scale", type=float, default=2.0)
    ap.add_argument("--post_mlp_scale", type=float, default=0.5)
    ap.add_argument("--use_hydra_mem", type=int, default=1)
    ap.add_argument("--hydra_hd", type=int, default=64)
    ap.add_argument("--lops_scales", type=int, default=0)
    ap.add_argument("--ve_mode", type=str, default="none")
    ap.add_argument("--ve_gate_dim", type=int, default=32)
    ap.add_argument("--use_smear_gate", type=int, default=1)
    ap.add_argument("--smear_dim", type=int, default=16)
    ap.add_argument("--use_dualsurface", type=int, default=1)
    ap.add_argument("--use_msar12", type=int, default=1)
    ap.add_argument("--use_q_canon", type=int, default=1)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--use_full_xsa", type=int, default=0)
    ap.add_argument("--use_blexmixv", type=int, default=0)
    ap.add_argument("--blex_every", type=int, default=3)
    ap.add_argument("--blex_gate_dim", type=int, default=32)
    ap.add_argument("--blex_gate_bias", type=float, default=-1.5)
    ap.add_argument("--sys_macro", type=int, default=1)
    ap.add_argument("--head_bias_mode", type=str, default="frozen_lse0")  # "none" | "frozen_lse0" | "fixed_lse0" | "learn_lse0"
    ap.add_argument("--lse0_smooth", type=float, default=1.0)
    ap.add_argument("--lse0_mpt", type=float, default=8.0)
    ap.add_argument("--fit_eval_temp", type=int, default=1)
    ap.add_argument("--emb_drop_max", type=float, default=0.02)
    # 3-Stage Native-32K Constant-N_loc (`8Kx32 -> 16Kx16 -> 32Kx8`) + d2l Clock-WSD + MomCooldown (`adamc_wd=0`, `z_loss=0`)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.14)
    ap.add_argument("--stage2_end", type=float, default=0.34)
    ap.add_argument("--warmup_steps", type=int, default=35)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--emb_wd", type=float, default=0.01)
    ap.add_argument("--ve_lr_scale", type=float, default=1.5)
    ap.add_argument("--canon_lr_scale", type=float, default=3.0)
    ap.add_argument("--adamc_wd", type=int, default=0)
    ap.add_argument("--z_loss", type=float, default=0.0)
    # Within-Repo PPS + Power-2 QMC Proportional `<tool_args>` Window Sampling + Rotated-Prefix Orphan Copy Damping
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--win_prop_gamma", type=float, default=2.0)
    ap.add_argument("--win_prop_alpha", type=float, default=0.02)
    ap.add_argument("--argdense_k", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.85)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.12)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=90.0)
    # Async Zero-Idle `/data/train/extra/` Step-0 UST Curriculum (`ExtraCurriculumManager`)
    ap.add_argument("--use_extra", type=int, default=1)
    ap.add_argument("--a_subsets", type=str, default="auto")
    ap.add_argument("--b_subsets", type=str, default="auto")
    ap.add_argument("--p_a_extra", type=float, default=0.22)
    ap.add_argument("--p_b_extra", type=float, default=0.10)
    ap.add_argument("--extra_start_frac", type=float, default=0.0)
    ap.add_argument("--extra_min_primary_passes", type=float, default=0.0)
    ap.add_argument("--extra_mid_start", type=float, default=0.58)
    ap.add_argument("--extra_cool_start", type=float, default=0.78)
    ap.add_argument("--extra_cool_pa", type=float, default=0.0)
    ap.add_argument("--extra_role_gate", type=int, default=1)
    ap.add_argument("--extra_smoke", type=int, default=0)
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
    # Zero-Eval-Cost Anti-Memorization Controls (`0.000s` inference overhead)
    ap.add_argument("--head_row_eq", type=float, default=0.05)
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.82)
    ap.add_argument("--swa_every", type=int, default=16)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=1.94)
    ap.add_argument("--use_hier_cal", type=int, default=1)
    ap.add_argument("--aux_hold_docs", type=int, default=48)
    ap.add_argument("--val_docs", type=int, default=32)
    ap.add_argument("--seen_eval_docs", type=int, default=16)
    ap.add_argument("--eval_milestones", type=str, default="1800,3800,5200")
    ap.add_argument("--target_train_wall", type=float, default=3480.0)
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


def _extract_leading_sys_body(text: str) -> str:
    """Runtime-only extraction of a leading `<|start_header_id|>system<|end_header_id|>{body}<|eot_id|>` body."""
    if not text:
        return ""
    off0 = 17 if text.startswith("<|begin_of_text|>") else 0
    if not text.startswith("<|start_header_id|>system<|end_header_id|>", off0):
        return ""
    b0 = off0 + 42
    b1 = text.find("<|eot_id|>", b0, b0 + 32768)
    if b1 < 0:
        return ""
    body = text[b0:b1]
    return body if len(body) >= 256 else ""


def discover_system_bodies(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    extra_root: str,
    seed: int,
    exclude_src_set=None,
    max_macros: int = 16,
    min_freq: int = 3,
) -> list:
    """Discovers recurring system-prompt bodies strictly at runtime from `--data/train` (+ `--data/train/extra/*`)."""
    excl = exclude_src_set or set()
    avail = [i for i in range(len(src_offs)) if i not in excl]
    if not avail:
        avail = list(range(len(src_offs)))
    rng = np.random.default_rng((int(seed), 60607))
    n_samp = min(len(avail), 384)
    samp_idxs = [avail[int(k)] for k in rng.choice(len(avail), size=n_samp, replace=False)] if n_samp < len(avail) else avail
    counts = collections.Counter()
    for idx in samp_idxs:
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        if shi - slo <= 16:
            continue
        pref_s, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 8192))
        body = _extract_leading_sys_body(pref_s)
        if body:
            counts[body] += 1

    if extra_root and os.path.isdir(extra_root):
        import concurrent.futures

        gz_paths = [
            os.path.join(extra_root, sub, "sessions.jsonl.gz")
            for sub in sorted(os.listdir(extra_root))
            if os.path.isfile(os.path.join(extra_root, sub, "sessions.jsonl.gz"))
        ]
        if gz_paths:
            def _scan_gz_sys(gp: str):
                loc = []
                for obj in EXS._sample_gz_objs(gp, 8):
                    txt = obj.get("text")
                    if isinstance(txt, str):
                        bd = _extract_leading_sys_body(txt)
                        if bd:
                            loc.append(bd)
                return loc

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(gz_paths))) as ex:
                for loc_list in ex.map(_scan_gz_sys, gz_paths):
                    for bd in loc_list:
                        counts[bd] += 1

    kept = [b for b, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= int(min_freq)]
    return kept[: max(0, int(max_macros))]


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
    system_bodies=None,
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

    sys_bodies = [str(b) for b in (system_bodies or ()) if b]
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
    for k in range(len(sys_bodies)):
        special_map[f"<|system_prompt_{k}|>"] = nxt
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
        system_bodies=sys_bodies,
    )

    test_samples = list(texts[:min(8, len(texts))])
    if sys_bodies:
        test_samples.append(f"<|start_header_id|>system<|end_header_id|>{sys_bodies[0]}<|eot_id|>hello")
    for s in test_samples:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    # NEVER use /dev/shm (Cause N8 Slurm cgroup tmpfs RAM OOM when paired with ExtraCorpusPool)
    need = int(est_bytes * 2.6) + (4 << 30)  # room for merged.u16 + merged_cats.u8 + temporary shards
    for base in (tempfile.gettempdir(), fallback_parent):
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
            meta = [tmp_dir, int(n_use), float(cal_mb_s), ""]
        except Exception as _e:
            traceback.print_exc()
            meta = ["", 0, 0.0, repr(_e)]
    else:
        meta = [None, 0, 0.0, ""]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[3]:
        raise RuntimeError(f"Rank-0 retokenize setup failed: {meta[3]}")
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


def resolve_train_split_dir(data_arg: str) -> str:
    cand = os.path.join(data_arg, "train")
    if os.path.isdir(cand) and (
        os.path.isfile(os.path.join(cand, "tokens.bin"))
        or os.path.isfile(os.path.join(cand, "sessions.jsonl.gz"))
    ):
        return cand
    return data_arg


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

    # Direct quality * repo-diversity weighting (without dividing by mean_q, which canceled repo-level resolved=1 signal)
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


def build_args_block_prefix(cats_mmap: np.ndarray, blk_shift: int = 8) -> np.ndarray:
    """256-token block prefix sum (`~26 MB` RAM) of `<tool_args>` tokens (`cats in {6, 7}`) for O(1) argdense windowing."""
    blk = 1 << int(blk_shift)
    n_tok = int(len(cats_mmap))
    n_blk = (n_tok + blk - 1) >> int(blk_shift)
    ps = np.zeros(n_blk + 1, dtype=np.int32)
    if n_tok <= 0:
        return ps
    chunk_toks = (1 << 17) * blk  # 33,554,432 tokens (32 MB uint8 slice)
    b_pos = 0
    running = 0
    for t0 in range(0, n_tok, chunk_toks):
        sl = np.asarray(cats_mmap[t0:min(n_tok, t0 + chunk_toks)], dtype=np.uint8)
        m = ((sl == 6) | (sl == 7)).astype(np.uint8)
        rem = len(m) & (blk - 1)
        if rem:
            m = np.pad(m, (0, blk - rem), mode="constant")
        bc = m.reshape(-1, blk).sum(axis=1, dtype=np.int32)
        cs = np.cumsum(bc, dtype=np.int64) + running
        nb_c = len(bc)
        ps[b_pos + 1:b_pos + 1 + nb_c] = cs.astype(np.int32)
        running = int(cs[-1])
        b_pos += nb_c
    return ps


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    argdense_k: int = 1,
    args_blk_ps: np.ndarray = None,
    cats_mmap: np.ndarray = None,
    blk_shift: int = 8,
    win_prop_gamma: float = 2.0,
    win_prop_alpha: float = 0.02,
):
    """Packs `<=T` sessions intact and `>T` sessions via Power-`gamma` QMC Proportional `<tool_args>` FFD (`L=T, S=T//2`)."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    k_try = max(1, int(argdense_k))
    prop_g = float(win_prop_gamma)
    prop_a = float(win_prop_alpha)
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
            base_w = (int(epoch) + hv) % n_win
            if n_win > 1 and prop_g > 0.0 and (args_blk_ps is not None or cats_mmap is not None):
                cnts = np.empty(n_win, dtype=np.float64)
                for wc in range(n_win):
                    if wc == 0:
                        w_lo, w_hi, sf_c = slo, slo + T, 0
                    elif wc == n_win - 1:
                        w_lo, w_hi, sf_c = shi - T, shi, warm
                    else:
                        lo_c = wc * S
                        w_lo, w_hi, sf_c = slo + lo_c, slo + lo_c + T, warm
                    sc_lo = min(w_hi, w_lo + sf_c)
                    b_lo = sc_lo >> blk_shift
                    b_hi = w_hi >> blk_shift
                    if args_blk_ps is not None and b_hi > b_lo:
                        cnts[wc] = max(0, int(args_blk_ps[b_hi] - args_blk_ps[b_lo]))
                    elif cats_mmap is not None:
                        c_sl = cats_mmap[sc_lo:w_hi]
                        cnts[wc] = int(((c_sl == 6) | (c_sl == 7)).sum())
                    else:
                        cnts[wc] = 0.0
                cg = cnts * cnts if abs(prop_g - 2.0) <= 1e-6 else np.power(cnts, prop_g)
                w_p = cg + prop_a * max(1.0, float(cg.mean()))
                w_sum = float(w_p.sum())
                if w_sum > 0.0:
                    u_s = ((float(hv) / 2147483648.0) + float(epoch) * GoldenEpochResampler.PHI) % 1.0
                    cdf = np.cumsum(w_p / w_sum)
                    w = min(n_win - 1, int(np.searchsorted(cdf, u_s, side="right")))
                else:
                    w = base_w
            else:
                k_cand = min(k_try, n_win)
                if k_cand > 1 and (args_blk_ps is not None or cats_mmap is not None):
                    best_w = base_w
                    best_cnt = -1
                    stride_w = max(1, n_win // k_cand)
                    for c_i in range(k_cand):
                        wc = (base_w + c_i * stride_w) % n_win
                        if wc == 0:
                            w_lo, w_hi, sf_c = slo, slo + T, 0
                        elif wc == n_win - 1:
                            w_lo, w_hi, sf_c = shi - T, shi, warm
                        else:
                            lo_c = wc * S
                            w_lo, w_hi, sf_c = slo + lo_c, slo + lo_c + T, warm
                        sc_lo = min(w_hi, w_lo + sf_c)
                        b_lo = sc_lo >> blk_shift
                        b_hi = w_hi >> blk_shift
                        if args_blk_ps is not None and b_hi > b_lo:
                            cnt_c = int(args_blk_ps[b_hi] - args_blk_ps[b_lo])
                        elif cats_mmap is not None:
                            c_sl = cats_mmap[sc_lo:w_hi]
                            cnt_c = int(((c_sl == 6) | (c_sl == 7)).sum())
                        else:
                            cnt_c = 0
                        if cnt_c > best_cnt:
                            best_cnt = cnt_c
                            best_w = wc
                    w = best_w
                else:
                    w = base_w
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
    argdense_k: int = 1,
    args_blk_ps: np.ndarray = None,
    cats_mmap: np.ndarray = None,
    win_prop_gamma: float = 2.0,
    win_prop_alpha: float = 0.02,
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
                argdense_k=argdense_k, args_blk_ps=args_blk_ps, cats_mmap=cats_mmap,
                win_prop_gamma=win_prop_gamma, win_prop_alpha=win_prop_alpha,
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
                        argdense_k=argdense_k, args_blk_ps=args_blk_ps, cats_mmap=cats_mmap,
                        win_prop_gamma=win_prop_gamma, win_prop_alpha=win_prop_alpha,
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
        extra_pool=None,
        extra_seed: int = 0,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.extra_pool = extra_pool
        self.extra_seed = int(extra_seed) + int(rank) * 100003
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

        self._perm_cache = {}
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

    def _get_epoch_data(self, ep: int):
        ep = int(ep)
        cached = self._perm_cache.get(ep)
        if cached is not None:
            return cached
        key = (self.T, ep)
        if key in self.epoch_cache:
            bins, shard_bounds, bin_costs = self.epoch_cache[key]
        else:
            bins, shard_bounds, bin_costs = self.pack_fn(self.T, ep)
            self.epoch_cache[key] = (bins, shard_bounds, bin_costs)
        perm = build_serpentine_workmatched_perm(
            shard_bounds, bin_costs, self.B, self.bl, self.work_match_block, self.data_seed, ep
        )
        n_ep_steps = max(1, len(perm) // self.B)
        out = (bins, perm, n_ep_steps, shard_bounds, bin_costs)
        self._perm_cache[ep] = out
        return out

    def _load_epoch(self, ep: int):
        if ep == self._cur_ep:
            return
        bins, perm, n_ep_steps, shard_bounds, bin_costs = self._get_epoch_data(ep)
        self.bins = bins
        self.shard_bounds = shard_bounds
        self.bin_costs = bin_costs
        self._perm = perm
        self._cur_ep = ep
        self.n_ep_steps = n_ep_steps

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
        lane_ep = [int(self._cur_ep) for _ in range(self.bl)]
        lane_pos = [int(self.ep_step) for _ in range(self.bl)]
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

                for j in range(self.bl):
                    sampled_ext = None
                    if self.extra_pool is not None and self.extra_pool.enabled:
                        _tier, ext_bin = self.extra_pool.try_sample_bin(T, self.bos_id, self.eos_id)
                        if ext_bin is not None:
                            sampled_ext = (ext_bin[0], ext_bin[1], ext_bin[2])
                    if sampled_ext is not None:
                        ids_1d, cats_1d, elig_1d = sampled_ext
                    else:
                        ep_j = lane_ep[j]
                        bins_j, perm_j, n_st_j, _, _ = self._get_epoch_data(ep_j)
                        if lane_pos[j] >= n_st_j:
                            ep_j += 1
                            lane_ep[j] = ep_j
                            lane_pos[j] = 0
                            bins_j, perm_j, n_st_j, _, _ = self._get_epoch_data(ep_j)
                        b_idx = int(perm_j[lane_pos[j] * self.B + self.lo + j])
                        lane_pos[j] += 1
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, bins_j[b_idx], T, self.bos_id, self.eos_id,
                            orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                        )
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d
                tgt_flat, cat_tgt_flat, valid_flat = build_dense_targets(ids_2d, cats_2d, elig_2d, self.eos_id)
                cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(ids_2d, eos_id=self.eos_id)

                # Pure NumPy writes into pre-pinned CPU slot — ZERO CUDA API calls in bg thread!
                sl = self._slots[slot_idx]
                cu_len = len(cu_np)
                sl["ids"].numpy()[:] = ids_2d.reshape(-1)
                sl["cu"].numpy()[:cu_len] = cu_np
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


def compute_args_only_lse0_bias(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    train_excl_set: set,
    vocab_size: int,
    seed: int,
    smooth: float = 1.0,
    max_docs: int = 2048,
    repo_ids: np.ndarray = None,
    repo_alpha: float = 0.50,
    mean_per_tok: float = 8.0,
) -> np.ndarray:
    """Computes Repo-Sqrt Weighted `ArgsOnly-LSE0(mpt)` unigram log-prior (`logsumexp(b) == 0.0`) strictly over
    non-holdout `--data/train` `<tool_args>` tokens (`cats in {6, 7}`), eliminating mega-repo unigram skew."""
    avail = [i for i in range(len(offs)) if i not in train_excl_set]
    if len(avail) > max_docs:
        rng = np.random.default_rng((int(seed), 51515))
        avail = [avail[int(k)] for k in rng.choice(len(avail), size=max_docs, replace=False)]
    repo_doc_cnt = {}
    doc_rkeys = []
    for d in avail:
        rk = int(repo_ids[d]) if (repo_ids is not None and d < len(repo_ids) and int(repo_ids[d]) >= 0) else (-1 - int(d))
        doc_rkeys.append(rk)
        repo_doc_cnt[rk] = repo_doc_cnt.get(rk, 0) + 1
    w_counts = np.zeros(int(vocab_size), dtype=np.float64)
    for d, rk in zip(avail, doc_rkeys):
        slo, shi = int(offs[d, 0]), int(offs[d, 1])
        if shi - slo <= 2:
            continue
        c_sl = cats_mmap[slo:shi]
        m = (c_sl == 6) | (c_sl == 7)
        if np.any(m):
            w_d = 1.0 / (float(max(1, repo_doc_cnt[rk])) ** float(repo_alpha))
            t_sl = np.asarray(toks[slo:shi][m], dtype=np.int64)
            w_counts += w_d * np.bincount(t_sl, minlength=int(vocab_size))[: int(vocab_size)]
    tot_w = float(w_counts.sum())
    if tot_w > 0.0 and float(mean_per_tok) > 0.0:
        target_mass = float(vocab_size) * max(0.5, float(mean_per_tok))
        w_counts = w_counts * (target_mass / tot_w)
    lp = np.log(w_counts + max(1e-3, float(smooth)))
    m_lp = float(lp.max())
    lse = m_lp + math.log(float(np.exp(lp - m_lp).sum()))
    return (lp - lse).astype(np.float32)


def _enumerate_arg_windows(toks: np.ndarray, cats: np.ndarray, offs: np.ndarray, docs_list, T: int, eos_id: int):
    """Enumerates all `<tool_args>`-bearing `(L=T, S=T//2)` windows across `docs_list`, sorted descending by length
    so round-robin `all_wins[rank::world]` balances sequence-attention FLOPs across all GPUs."""
    S = max(1, T // 2)
    all_wins = []
    for doc_ord, doc in enumerate(docs_list):
        doc = int(doc)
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
            c_sl = cats[slo + lo + score_from : slo + hi]
            if len(c_sl) > 0 and np.any((c_sl == 6) | (c_sl == 7)):
                all_wins.append((-(hi - lo), doc_ord, doc, slo + lo, slo + hi, score_from))
            if hi >= n:
                break
            prev_hi = hi
            lo += S
    all_wins.sort()
    return all_wins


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
    cand_inv_taus=None,
):
    """Window-sharded unpadded `<tool_args>` BPB (`cats in {6, 7}`) at native `T=32,768, stride=16,384`
    with `precast_eval_bf16_()` (`0.0s` Inductor recompile). If `cand_inv_taus` is passed, simultaneously
    scores every `1/tau` candidate on the SAME forward pass!"""
    docs_list = list(eval_docs)
    inv_taus = [float(x) for x in cand_inv_taus] if cand_inv_taus else None
    if not docs_list:
        return (99.0, 0, [99.0 for _ in inv_taus]) if inv_taus is not None else (99.0, 0)
    device = model.embed.weight.device
    was_training = model.training
    model.eval()
    model.precast_eval_bf16_()
    try:
        T = int(model.c["seq_len"])
        bos_id = int(ctok.bos_id)
        eos_id = int(ctok.eos_id)
        pb_lens = ctok.pb_lens
        need_pad = int(model.c.get("loop_num_passes", 1)) > 1

        if head_weight is not None:
            W = head_weight
        elif model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
            W = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        else:
            W = model.lm_head.weight
        hb_f32 = model.head_bias.detach().float().unsqueeze(0) if model.head_bias is not None else None
        pt_f32 = model.post_id_inv_tau.detach().float() if getattr(model, "post_id_inv_tau", None) is not None else None
        use_fp32_mm = (device.type == "cuda")
        W_bf16_t = W.to(torch.bfloat16).t().contiguous() if use_fp32_mm else None
        W_fp32_t = None if use_fp32_mm else W.float().t().contiguous()

        all_wins = _enumerate_arg_windows(toks, cats, offs, docs_list, T, eos_id)
        my_wins = all_wins[rank::world]
        pad_buf = np.empty(T, dtype=np.int64) if need_pad else None
        tot_nll = 0.0
        cand_nlls = [0.0 for _ in inv_taus] if inv_taus is not None else None
        tot_bytes = 0
        for _neg_len, _doc_ord, _doc, w_lo, w_hi, score_from in my_wins:
            ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
            cats_np = np.asarray(cats[w_lo:w_hi], dtype=np.uint8)
            arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
            if not np.any(arg_mask):
                continue
            q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
            n_w = len(ids_np)
            if need_pad and n_w < T:
                pad_buf.fill(bos_id)
                pad_buf[:n_w] = ids_np
                _pad_tail_2048(pad_buf, n_w, T, eos_id)
                ids = torch.from_numpy(pad_buf).to(device)
            else:
                ids = torch.from_numpy(ids_np).to(device)
            cu, mx = M.doc_boundaries(ids[None], eos_id=eos_id)
            h = model.hidden(ids, cu, mx)
            q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
            x_cur = ids.index_select(0, q_ix)
            tgt = ids.index_select(0, q_ix + 1)
            for c0 in range(0, len(q_ix), 1024):
                qc = q_ix[c0 : c0 + 1024]
                xc = x_cur[c0 : c0 + 1024]
                tc = tgt[c0 : c0 + 1024]
                hq = h.index_select(0, qc)
                if use_fp32_mm:
                    logits = torch.mm(hq.to(torch.bfloat16), W_bf16_t, out_dtype=torch.float32)
                else:
                    logits = hq.float() @ W_fp32_t
                if hb_f32 is not None:
                    logits = logits + hb_f32
                if pt_f32 is not None:
                    logits = logits * pt_f32.index_select(0, xc).unsqueeze(-1)
                tgt_log = logits.gather(1, tc[:, None])[:, 0]
                lse = torch.logsumexp(logits, dim=-1)
                tot_nll += float((lse - tgt_log).sum().item())
                if inv_taus is not None:
                    for k_t, inv_t in enumerate(inv_taus):
                        if abs(inv_t - 1.0) <= 1e-7:
                            cand_nlls[k_t] += float((lse - tgt_log).sum().item())
                        else:
                            lse_t = torch.logsumexp(logits * inv_t, dim=-1)
                            cand_nlls[k_t] += float((lse_t - tgt_log * inv_t).sum().item())
            tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())

        vec = [tot_nll, float(tot_bytes)] + (cand_nlls if inv_taus is not None else [])
        stats = torch.tensor(vec, dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        all_nll = float(stats[0].item())
        all_bytes = int(round(float(stats[1].item())))
        if all_bytes <= 0:
            return (99.0, 0, [99.0 for _ in inv_taus]) if inv_taus is not None else (99.0, 0)
        bpb_base = (all_nll / math.log(2.0)) / float(all_bytes)
        if inv_taus is not None:
            cand_bpbs = [(float(stats[2 + k_t].item()) / math.log(2.0)) / float(all_bytes) for k_t in range(len(inv_taus))]
            return bpb_base, all_bytes, cand_bpbs
        return bpb_base, all_bytes
    finally:
        model.clear_eval_pack_()
        if was_training:
            model.train()


def _build_3level_token_groups(ctok: M.CopyTikTok, tagger: ToolArgsTokenTagger):
    """Constructs 3-level data-free lexical token hierarchy `(ByteLen x RoleClass, CanonSubword, TokenID)`."""
    V = int(ctok.vocab_size)
    special_set = set(int(x) for x in ctok.special_tokens.values()) | {int(ctok.bos_id), int(ctok.eos_id)}
    raw_g1 = np.zeros(V, dtype=np.int64)
    for tid in range(V):
        if tid in special_set:
            raw_g1[tid] = 0
            continue
        b = ctok.pb[tid] if tid < len(ctok.pb) else b""
        bl = len(b)
        if bl <= 1:
            lb = 1
        elif bl == 2:
            lb = 2
        elif bl == 3:
            lb = 3
        elif bl == 4:
            lb = 4
        elif bl <= 6:
            lb = 5
        elif bl <= 10:
            lb = 6
        elif bl <= 16:
            lb = 7
        else:
            lb = 8
        b0 = b[0] if bl > 0 else 0
        if b0 in (9, 10, 13, 32):
            cb = 0
        elif (48 <= b0 <= 57) or (65 <= b0 <= 90) or (97 <= b0 <= 122) or b0 == 95:
            cb = 1
        else:
            cb = 2
        raw_g1[tid] = 1 + (lb - 1) * 3 + cb
    _, g1_inv = np.unique(raw_g1, return_inverse=True)
    _, g2_inv = np.unique(np.asarray(tagger.canon_lut[:V], dtype=np.int64), return_inverse=True)
    g3_inv = np.arange(V, dtype=np.int64)
    return (
        g1_inv.astype(np.int64), int(g1_inv.max()) + 1,
        g2_inv.astype(np.int64), int(g2_inv.max()) + 1,
        g3_inv, V,
    )


@torch.no_grad()
def _collect_sharded_arg_features(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    docs_list,
    rank: int,
    world: int,
):
    """Extracts `<tool_args>` query hidden states `(hq, x_cur, y_tgt, doc_even)` sharded across ranks (`<35 MiB`/GPU)."""
    device = model.embed.weight.device
    D = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    need_pad = int(model.c.get("loop_num_passes", 1)) > 1
    h_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    all_wins = _enumerate_arg_windows(toks, cats, offs, docs_list, T, eos_id)
    my_wins = all_wins[rank::world]
    pad_buf = np.empty(T, dtype=np.int64) if need_pad else None

    hq_chunks = []
    x_chunks = []
    y_chunks = []
    ev_chunks = []
    loc_tot_b = 0
    loc_ev_b = 0
    loc_od_b = 0

    for _neg_len, doc_ord, _doc, w_lo, w_hi, score_from in my_wins:
        ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
        cats_np = np.asarray(cats[w_lo:w_hi], dtype=np.uint8)
        arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
        if not np.any(arg_mask):
            continue
        q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
        n_w = len(ids_np)
        if need_pad and n_w < T:
            pad_buf.fill(bos_id)
            pad_buf[:n_w] = ids_np
            _pad_tail_2048(pad_buf, n_w, T, eos_id)
            ids = torch.from_numpy(pad_buf).to(device)
        else:
            ids = torch.from_numpy(ids_np).to(device)
        cu, mx = M.doc_boundaries(ids[None], eos_id=eos_id)
        h = model.hidden(ids, cu, mx)
        q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
        hq_chunks.append(h.index_select(0, q_ix).to(h_dtype).contiguous())
        x_chunks.append(ids.index_select(0, q_ix).to(torch.long))
        y_chunks.append(ids.index_select(0, q_ix + 1).to(torch.long))
        is_ev = (int(doc_ord) % 2 == 0)
        ev_chunks.append(torch.full((len(q_ix),), is_ev, dtype=torch.bool, device=device))
        w_b = int(pb_lens[ids_np[q_pos_np + 1]].sum())
        loc_tot_b += w_b
        if is_ev:
            loc_ev_b += w_b
        else:
            loc_od_b += w_b

    if hq_chunks:
        hq_all = torch.cat(hq_chunks, dim=0)
        x_all = torch.cat(x_chunks, dim=0)
        y_all = torch.cat(y_chunks, dim=0)
        ev_all = torch.cat(ev_chunks, dim=0)
    else:
        hq_all = torch.empty((0, D), dtype=h_dtype, device=device)
        x_all = torch.empty((0,), dtype=torch.long, device=device)
        y_all = torch.empty((0,), dtype=torch.long, device=device)
        ev_all = torch.empty((0,), dtype=torch.bool, device=device)

    b_vec = torch.tensor([float(loc_tot_b), float(loc_ev_b), float(loc_od_b)], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(b_vec, op=dist.ReduceOp.SUM)
    bytes_tup = (
        int(round(float(b_vec[0].item()))),
        int(round(float(b_vec[1].item()))),
        int(round(float(b_vec[2].item()))),
    )
    return hq_all, x_all, y_all, ev_all, bytes_tup


@torch.no_grad()
def _eval_cached_features_bpb(
    hq: torch.Tensor,
    x_cur: torch.Tensor,
    y_tgt: torch.Tensor,
    doc_even: torch.Tensor,
    bytes_tup,
    W_t: torch.Tensor,
    hb_f32: torch.Tensor,
    post_tau_f32: torch.Tensor,
    world: int,
    device: torch.device,
):
    use_fp32_mm = (device.type == "cuda")
    hb_row = hb_f32.unsqueeze(0) if hb_f32 is not None else None
    nll_tot = 0.0
    nll_ev = 0.0
    nll_od = 0.0
    n_q = hq.shape[0]
    for c0 in range(0, n_q, 2048):
        c1 = min(n_q, c0 + 2048)
        hq_c = hq[c0:c1]
        xc = x_cur[c0:c1]
        yc = y_tgt[c0:c1]
        evc = doc_even[c0:c1]
        if use_fp32_mm:
            logits = torch.mm(hq_c, W_t, out_dtype=torch.float32)
        else:
            logits = hq_c.float() @ W_t
        if hb_row is not None:
            logits = logits + hb_row
        if post_tau_f32 is not None:
            logits = logits * post_tau_f32.index_select(0, xc).unsqueeze(-1)
        tgt_log = logits.gather(1, yc[:, None])[:, 0]
        tok_nll = torch.logsumexp(logits, dim=-1) - tgt_log
        nll_tot += float(tok_nll.sum().item())
        if bool(evc.any().item()):
            nll_ev += float(tok_nll[evc].sum().item())
        odc = ~evc
        if bool(odc.any().item()):
            nll_od += float(tok_nll[odc].sum().item())

    s_vec = torch.tensor([nll_tot, nll_ev, nll_od], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(s_vec, op=dist.ReduceOp.SUM)
    b_tot, b_ev, b_od = bytes_tup
    ln2 = math.log(2.0)
    vf = (float(s_vec[0].item()) / ln2) / float(max(1, b_tot)) if b_tot > 0 else 99.0
    ve = (float(s_vec[1].item()) / ln2) / float(max(1, b_ev)) if b_ev > 0 else vf
    vo = (float(s_vec[2].item()) / ln2) / float(max(1, b_od)) if b_od > 0 else vf
    return vf, ve, vo


@torch.no_grad()
def _fit_resbias_on_aux(
    hq: torch.Tensor,
    y_tgt: torch.Tensor,
    V: int,
    W_t: torch.Tensor,
    base_hb_f32: torch.Tensor,
    world: int,
    device: torch.device,
    alpha_rb: float = 16.0,
    eta_rb: float = 0.60,
    clip_rb: float = 0.65,
) -> torch.Tensor:
    """Closed-form shrinkage log-odds residual head bias `delta_b[V]` fitted strictly on `aux_hold_docs`."""
    use_fp32_mm = (device.type == "cuda")
    hb_row = base_hb_f32.unsqueeze(0)
    ep_mat = torch.zeros((2, V), dtype=torch.float64, device=device)
    n_q = hq.shape[0]
    if n_q > 0:
        ep_mat[0].add_(torch.bincount(y_tgt, minlength=V)[:V].to(torch.float64))
    for c0 in range(0, n_q, 2048):
        c1 = min(n_q, c0 + 2048)
        hq_c = hq[c0:c1]
        if use_fp32_mm:
            logits = torch.mm(hq_c, W_t, out_dtype=torch.float32) + hb_row
        else:
            logits = (hq_c.float() @ W_t) + hb_row
        probs = torch.softmax(logits, dim=-1)
        ep_mat[1].add_(probs.sum(dim=0, dtype=torch.float64))
    if world > 1 and dist.is_initialized():
        dist.all_reduce(ep_mat, op=dist.ReduceOp.SUM)
    delta_b = float(eta_rb) * torch.log((ep_mat[0] + float(alpha_rb)) / (ep_mat[1] + float(alpha_rb))).clamp(
        -float(clip_rb), float(clip_rb)
    )
    delta_b = delta_b - delta_b.mean()
    return (base_hb_f32 + delta_b.to(torch.float32)).contiguous()


@torch.no_grad()
def _fit_additive_group_newton(
    hq: torch.Tensor,
    x_cur: torch.Tensor,
    y_tgt: torch.Tensor,
    s_base_f64: torch.Tensor,
    grp_of_tok_dev: torch.Tensor,
    G: int,
    W_t: torch.Tensor,
    hb_f32: torch.Tensor,
    world: int,
    device: torch.device,
    lam_prior: float,
    n_iters: int = 4,
    s_min: float = 0.68,
    s_max: float = 1.48,
) -> torch.Tensor:
    """Globally convex 1D-per-group Newton solver for `s[v] = clamp(s_base[v] + d_{grp[v]}, s_min, s_max)`."""
    use_fp32_mm = (device.type == "cuda")
    hb_row = hb_f32.unsqueeze(0)
    d_grp = torch.zeros(G, dtype=torch.float64, device=device)
    gh_mat = torch.empty((2, G), dtype=torch.float64, device=device)
    n_q = hq.shape[0]
    lam = float(lam_prior)

    for _ in range(int(n_iters)):
        s_tok = (s_base_f64 + d_grp.index_select(0, grp_of_tok_dev)).clamp(float(s_min), float(s_max)).to(torch.float32)
        gh_mat.zero_()
        for c0 in range(0, n_q, 2048):
            c1 = min(n_q, c0 + 2048)
            hq_c = hq[c0:c1]
            xc = x_cur[c0:c1]
            yc = y_tgt[c0:c1]
            if use_fp32_mm:
                logits = torch.mm(hq_c, W_t, out_dtype=torch.float32) + hb_row
            else:
                logits = (hq_c.float() @ W_t) + hb_row
            s_c = s_tok.index_select(0, xc)
            l = logits * s_c.unsqueeze(-1)
            l_max = l.max(dim=-1, keepdim=True).values
            l_sh = l - l_max
            exp_l = torch.exp(l_sh)
            p = exp_l / exp_l.sum(dim=-1, keepdim=True)
            mu_sh = (p * l_sh).sum(dim=-1)
            var_l = (p * (l_sh - mu_sh.unsqueeze(-1)).square()).sum(dim=-1)
            y_sh = l_sh.gather(1, yc[:, None])[:, 0]
            grad_c = ((mu_sh - y_sh) / s_c).to(torch.float64)
            hess_c = (var_l / (s_c * s_c)).to(torch.float64)
            g_ix = grp_of_tok_dev.index_select(0, xc)
            gh_mat[0].scatter_add_(0, g_ix, grad_c)
            gh_mat[1].scatter_add_(0, g_ix, hess_c)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(gh_mat, op=dist.ReduceOp.SUM)
        step_d = ((gh_mat[0] + lam * d_grp) / (gh_mat[1] + lam).clamp(min=1e-6)).clamp(-0.20, 0.20)
        d_grp = (d_grp - step_d).clamp(-0.42, 0.42)

    return (s_base_f64 + d_grp.index_select(0, grp_of_tok_dev)).clamp(float(s_min), float(s_max))


@torch.no_grad()
def calibrate_head_and_post_id_tau_distributed(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    tagger: ToolArgsTokenTagger,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    aux_hold_docs,
    val_eval_docs,
    rank: int,
    world: int,
):
    """4-way repo-disjoint distributed `ResBias + 3-Level Hierarchical post_id_inv_tau[V]` calibration:
    fits strictly on `aux_hold_docs` (`0` hyperparam peeking on `val_eval_docs`) and selects among
    `{tau_only, resbias_only, flat_idtau, hier_idtau, resbias_plus_hier}` under split-half `(vf, ve, vo)` gating."""
    t0 = time.perf_counter()
    device = model.embed.weight.device
    V = int(ctok.vocab_size)
    was_training = model.training
    model.eval()
    model.precast_eval_bf16_()
    try:
        hq_aux, x_aux, y_aux, _ev_aux, b_aux = _collect_sharded_arg_features(
            model, ctok, toks, cats, offs, aux_hold_docs, rank, world
        )
        hq_val, x_val, y_val, ev_val, b_val = _collect_sharded_arg_features(
            model, ctok, toks, cats, offs, val_eval_docs, rank, world
        )
    finally:
        model.clear_eval_pack_()
        if was_training:
            model.train()

    if b_aux[0] <= 0 or b_val[0] <= 0:
        return None, {"skipped": True, "aux_bytes": b_aux[0], "val_bytes": b_val[0]}

    if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
        W = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
    else:
        W = model.lm_head.weight
    W_t = W.to(torch.bfloat16).t().contiguous() if device.type == "cuda" else W.float().t().contiguous()
    base_hb_f32 = (
        model.head_bias.detach().float().clone()
        if model.head_bias is not None
        else torch.zeros(V, dtype=torch.float32, device=device)
    )

    g1_np, G1, g2_np, G2, g3_np, G3 = _build_3level_token_groups(ctok, tagger)
    g1_dev = torch.from_numpy(g1_np).to(device=device, dtype=torch.long)
    g2_dev = torch.from_numpy(g2_np).to(device=device, dtype=torch.long)
    g3_dev = torch.from_numpy(g3_np).to(device=device, dtype=torch.long)
    ones_f64 = torch.ones(V, dtype=torch.float64, device=device)

    def _fit_3level(hb_cur: torch.Tensor) -> torch.Tensor:
        s1 = _fit_additive_group_newton(hq_aux, x_aux, y_aux, ones_f64, g1_dev, G1, W_t, hb_cur, world, device, lam_prior=8.0, n_iters=4)
        s2 = _fit_additive_group_newton(hq_aux, x_aux, y_aux, s1, g2_dev, G2, W_t, hb_cur, world, device, lam_prior=20.0, n_iters=4)
        s3 = _fit_additive_group_newton(hq_aux, x_aux, y_aux, s2, g3_dev, G3, W_t, hb_cur, world, device, lam_prior=44.0, n_iters=4)
        return s3.to(torch.float32).contiguous()

    hb_rb_f32 = _fit_resbias_on_aux(hq_aux, y_aux, V, W_t, base_hb_f32, world, device)
    tau_flat = _fit_additive_group_newton(
        hq_aux, x_aux, y_aux, ones_f64, g3_dev, G3, W_t, base_hb_f32, world, device, lam_prior=36.0, n_iters=4
    ).to(torch.float32).contiguous()
    tau_hier = _fit_3level(base_hb_f32)
    tau_rb_hier = _fit_3level(hb_rb_f32)

    cands = [
        ("tau_only", base_hb_f32, None),
        ("resbias_only", hb_rb_f32, None),
        ("flat_idtau", base_hb_f32, tau_flat),
        ("hier_idtau", base_hb_f32, tau_hier),
        ("resbias_plus_hier", hb_rb_f32, tau_rb_hier),
    ]
    scores = {}
    vf0, ve0, vo0 = _eval_cached_features_bpb(hq_val, x_val, y_val, ev_val, b_val, W_t, base_hb_f32, None, world, device)
    scores["tau_only"] = (round(vf0, 6), round(ve0, 6), round(vo0, 6))

    win_name = "tau_only"
    win_vf = vf0
    win_hb = base_hb_f32
    win_tau = None
    for cname, chb, ctau in cands[1:]:
        vf_c, ve_c, vo_c = _eval_cached_features_bpb(hq_val, x_val, y_val, ev_val, b_val, W_t, chb, ctau, world, device)
        scores[cname] = (round(vf_c, 6), round(ve_c, 6), round(vo_c, 6))
        if (vf_c <= vf0 - 1e-4) and (ve_c <= ve0) and (vo_c <= vo0) and (vf_c < win_vf):
            win_name = cname
            win_vf = vf_c
            win_hb = chb
            win_tau = ctau

    if win_name in ("resbias_only", "resbias_plus_hier"):
        model.set_head_bias_(win_hb)
    if win_tau is not None:
        model.set_post_id_inv_tau_(win_tau)
        tau_min, tau_max = float(win_tau.min().item()), float(win_tau.max().item())
    else:
        model.set_post_id_inv_tau_(None)
        tau_min, tau_max = 1.0, 1.0

    del hq_aux, x_aux, y_aux, hq_val, x_val, y_val, ev_val, W_t
    cal_info = {
        "selected": win_name,
        "tau_only_bpb": round(vf0, 6),
        "selected_bpb": round(win_vf, 6),
        "delta_bpb": round(win_vf - vf0, 6),
        "tau_range": (round(tau_min, 4), round(tau_max, 4)),
        "aux_bytes": int(b_aux[0]),
        "val_bytes": int(b_val[0]),
        "groups": (int(G1), int(G2), int(G3)),
        "candidates": scores,
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return win_vf, cal_info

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

    enc = worker_encoder(ctok)
    tok_buf = []
    cat_buf = []
    buf_toks = 0
    with open(tok_sh_path, "wb") as f_tok, open(cat_sh_path, "wb") as f_cat:
        for k_loc, g_idx in enumerate(range(d0, d1)):
            src_idx = int(doc_indices[g_idx])
            slo, shi = int(src_offs[src_idx, 0]), int(src_offs[src_idx, 1])
            s, hb, he = src_dec.decode_body(src_toks, slo, shi)
            repo_fbs[k_loc] = _extract_repo_name_str(s) if s else ""
            ids_body = enc(s) if s else []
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
    k_aux_hold: int,
    k_val: int,
    seed: int,
    seq_len: int,
    prev_fit=None,
    prev_val=None,
):
    """Selects (or refines on metadata hot-swap) strictly repo-disjoint `aux_hold_docs`, `val_eval_docs`, and `train_excl`."""
    n = len(offs)
    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)

    if prev_fit is None and prev_val is None:
        k_tot = max(0, int(k_aux_hold) + int(k_val))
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
        fit_docs = sorted(fit_cands[:int(k_aux_hold)])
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
    train_dir = resolve_train_split_dir(args.data)
    data_root = (
        os.path.dirname(os.path.abspath(train_dir))
        if os.path.basename(os.path.normpath(train_dir)) == "train"
        else args.data
    )
    tok_src_path = M.resolve_tokenizer_path(
        os.path.join(data_root, "tokenizer", "tokenizer.json"),
        os.path.join(data_root, "tokenizer.json"),
        os.path.join(args.data, "tokenizer", "tokenizer.json"),
        os.path.join(args.data, "tokenizer.json"),
        args.data,
    )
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
        meta_scanner = None
        try:
            if os.environ.get("_NANOTB_SIMULATE_R0_PRE_CUDA_ERR") == "1":
                raise RuntimeError("Simulated rank-0 pre-CUDA setup failure")

            # 1. Launch `/usr/bin/gzip -dc` streaming metadata scanner IMMEDIATELY in background
            meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)

            # 2. Fit IsoHomoCopyTikTok BPE across all 96 CPU cores (+ runtime `<|system_prompt_{k}|>` macros)
            t_tok0 = time.perf_counter()
            pre_hold_src = set()
            if (args.val_docs > 0 or args.swa_enable) and len(src_offs) >= 128:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(len(src_offs), size=min(128, len(src_offs) // 8), replace=False)
                pre_hold_src = set(int(x) for x in cand_pool)

            extra_root_pre = os.path.join(train_dir, "extra")
            if not os.path.isdir(extra_root_pre):
                extra_root_pre = os.path.join(args.data, "extra")
            sys_bodies = (
                discover_system_bodies(
                    src_toks, src_offs, src_dec,
                    extra_root=(extra_root_pre if args.use_extra else ""),
                    seed=args.seed,
                    exclude_src_set=pre_hold_src,
                )
                if args.sys_macro
                else []
            )
            ctok = fit_copy_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=args.target_vocab,
                fit_docs=args.tok_fit_docs,
                seed=args.seed,
                exclude_src_set=pre_hold_src,
                slice_toks=args.tok_fit_slice_toks,
                max_mb=args.tok_fit_max_mb,
                tc_frac=args.tok_fit_tc_frac,
                system_bodies=sys_bodies,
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
                "n_sys_macros": int(len(sys_bodies)),
            }
            tmp_flag = ready_flag + f".tmp.{os.getpid()}"
            with open(tmp_flag, "w", encoding="utf-8") as f_rf:
                json.dump(ready_info, f_rf)
            os.replace(tmp_flag, ready_flag)
        except BaseException as _e:
            if meta_scanner is not None:
                meta_scanner.close()
            try:
                err_flag = ready_flag + f".err.{os.getpid()}"
                with open(err_flag, "w", encoding="utf-8") as f_rf:
                    json.dump({"ts": time.time(), "error": repr(_e)}, f_rf)
                os.replace(err_flag, ready_flag)
            except OSError:
                pass
            raise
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
        repo_fb_list, meta_scanner, tmp_dir, ready_info,
    )


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def _run_main():
    t_wall0 = _T_PROC0
    t_start_epoch = time.time()
    args = parse()
    use_ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    meta_scanner = None
    loader = None
    extra_pool = None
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

        # 4. Zero-wait metadata poll + 4-Way Repo-Disjoint Holdout Split (`aux_hold_docs`, `val_eval_docs`, `seen_eval_docs`)
        smoke_small = (0 < args.max_steps <= 16) or (len(offs) < 1024)
        if smoke_small:
            k_val_eval = min(4, max(2, len(offs) // 32)) if (args.val_docs > 0 or args.swa_enable or args.pema_enable) else 0
            k_aux_hold = min(4, max(2, len(offs) // 32)) if (bool(args.use_hier_cal) and k_val_eval > 0) else 0
            k_seen_eval = min(4, max(2, len(offs) // 32)) if args.seen_eval_docs > 0 else 0
        else:
            k_val_eval = int(args.val_docs) if (args.val_docs > 0 or args.swa_enable or args.pema_enable) else 0
            k_aux_hold = int(args.aux_hold_docs) if (bool(args.use_hier_cal) and k_val_eval > 0) else 0
            k_seen_eval = int(args.seen_eval_docs)

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        train_dir = resolve_train_split_dir(args.data)
        extra_root = os.path.join(train_dir, "extra")
        if not os.path.isdir(extra_root):
            extra_root = os.path.join(args.data, "extra")
        enable_extra = bool(args.use_extra) and ((not smoke_small) or bool(args.extra_smoke)) and os.path.isdir(extra_root)

        if rank == 0:
            try:
                if os.environ.get("_NANOTB_SIMULATE_R0_PLAN_ERR") == "1":
                    raise RuntimeError("Simulated rank-0 selection plan failure")
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                raw_meta, meta_s, meta_err = meta_scanner.try_join(max_wait_s=0.05, force_kill=False)
                meta_pending = (meta_err == "running")
                if raw_meta is not None:
                    active_meta = _slice_raw_meta(raw_meta)
                else:
                    active_meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))

                aux_hold_docs, val_eval_docs, train_excl_set = split_and_guard_holdout_docs(
                    offs, active_meta, prompt_hashes, k_aux_hold, k_val_eval, args.seed, args.seq_len
                )
                holdout_repos = sorted({
                    active_meta[1][int(d)]
                    for d in train_excl_set
                    if 0 <= int(d) < len(active_meta[1]) and active_meta[1][int(d)]
                })
                res_arr_m, repos_list_m, _ = active_meta
                train_all_repos = sorted({
                    repos_list_m[d]
                    for d in range(len(offs))
                    if d not in train_excl_set and d < len(repos_list_m) and repos_list_m[d]
                })
                train_res1_repos = sorted({
                    repos_list_m[d]
                    for d in range(len(offs))
                    if d not in train_excl_set and d < len(repos_list_m) and repos_list_m[d] and int(res_arr_m[d]) == 1
                })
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
                sel_stats["n_aux_hold"] = len(aux_hold_docs)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                disc_info = EXS.discover_extra_subsets(train_dir, extra_root) if enable_extra else None
                lse0_bias = (
                    compute_args_only_lse0_bias(
                        toks, cats_mmap, offs, train_excl_set, ctok.vocab_size,
                        seed=args.seed, smooth=float(args.lse0_smooth),
                        repo_ids=repo_ids, repo_alpha=float(args.repo_alpha),
                        mean_per_tok=float(args.lse0_mpt),
                    )
                    if str(args.head_bias_mode) in ("frozen_lse0", "fixed_lse0", "learn_lse0")
                    else None
                )
                plan_pkg = (
                    shard_of, n_prompts, eff_shards, aux_hold_docs, val_eval_docs, sorted(train_excl_set),
                    holdout_repos, train_all_repos, train_res1_repos, disc_info, lse0_bias,
                    p_inc, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending),
                )
            except Exception as _e:
                traceback.print_exc()
                plan_pkg = ("__ERR__", repr(_e))
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if isinstance(plan_pkg, tuple) and len(plan_pkg) == 2 and plan_pkg[0] == "__ERR__":
            raise RuntimeError(f"Rank-0 selection plan setup failed: {plan_pkg[1]}")
        (
            shard_of, n_prompts, eff_shards, aux_hold_docs, val_eval_docs, train_excl_list,
            holdout_repos, train_all_repos, train_res1_repos, disc_info, lse0_bias,
            p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)
        seen_eval_docs = pick_seen_eval_docs(offs, p_inc, train_excl_set, k_seen_eval, args.seed, args.seq_len)
        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)]

        # Launch async `/data/train/extra/` UST 2-tier curriculum producers BEFORE packing/compiling!
        if enable_extra:
            ex_start_eff = 0.0 if bool(args.extra_smoke) else float(args.extra_start_frac)
            ex_min_passes_eff = 0.0 if bool(args.extra_smoke) else float(args.extra_min_primary_passes)
            extra_pool = EXS.ExtraCurriculumManager(
                extra_dir=extra_root,
                ctok=ctok,
                tagger=tagger,
                rank=rank,
                world=world,
                seed=args.seed + 3000,
                ctx_warmup=int(args.ctx_warmup),
                a_subsets=str(args.a_subsets),
                b_subsets=str(args.b_subsets),
                p_a_plateau=float(args.p_a_extra),
                p_b_plateau=float(args.p_b_extra),
                start_frac=ex_start_eff,
                mid_start=float(args.extra_mid_start),
                cool_start=float(args.extra_cool_start),
                cool_p_a=float(args.extra_cool_pa),
                hold_repos=set(holdout_repos),
                train_res1_repos=set(train_res1_repos),
                train_all_repos=set(train_all_repos),
                extra_role_gate=bool(args.extra_role_gate),
                disc_info=disc_info,
                min_primary_passes=ex_min_passes_eff,
            )
            if extra_pool.enabled:
                extra_pool.start()
        else:
            extra_pool = None

        # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            if T_final <= 32768:
                if bool(args.stage3_double):
                    # Optional Stage-3 batch-doubled schedule: 16K x 16 (262K) -> 32K x 8 (262K) -> 32K x 16 (524K)
                    T1 = max(128, T_final // 2)
                    B1 = B_final * 2
                    T2 = T_final
                    B2 = B_final
                    T3 = T_final
                    B3 = B_final * 2
                else:
                    # Constant N_loc=32,768 across all 3 stages: 8K x 32 (262K) -> 16K x 16 (262K) -> 32K x 8 (262K)
                    T1 = max(128, T_final // 4)
                    B1 = B_final * 4
                    T2 = max(256, T_final // 2)
                    B2 = B_final * 2
                    T3 = T_final
                    B3 = B_final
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

        # Exact Inkling 2 Mini 5:1 sliding-window-1024 : full-32K work-matching profile (looped or unlooped)
        n_layers_tot = int(args.layers)
        lp_s = min(int(args.loop_start), n_layers_tot)
        lp_e = min(max(lp_s, int(args.loop_end)), n_layers_tot)
        visit_phys = (
            list(range(lp_s))
            + list(range(lp_s, lp_e)) * int(args.loop_num_passes)
            + list(range(lp_e, n_layers_tot))
        )
        layer_windows = [
            int(args.sliding_window_size) if ((li + 1) % 6 != 0) else -1
            for li in visit_phys
        ]

        args_blk_ps = (
            build_args_block_prefix(cats_mmap)
            if (bool(args.one_win_per_sess) and (float(args.win_prop_gamma) > 0.0 or int(args.argdense_k) > 1))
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
                argdense_k=int(args.argdense_k),
                args_blk_ps=args_blk_ps,
                cats_mmap=cats_mmap,
                win_prop_gamma=float(args.win_prop_gamma),
                win_prop_alpha=float(args.win_prop_alpha),
            )

        epoch_cache = {}
        for (T_s, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)
        if (T_final, 0) not in epoch_cache:
            epoch_cache[(T_final, 0)] = pack_fn(T_final, 0)
        primary_epoch_toks = max(1, len(epoch_cache[(T_final, 0)][0]) * T_final)

        # 6. Build Group [A] Hopper SM90 `18L Unlooped Fourier-FA3 Inkling 2 Mini`
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        surf_rows_all = None
        if args.use_dualsurface or args.use_hydra_mem:
            surf_rows_all = LEX.surface_rows(
                ctok.pb,
                tagger.canon_lut,
                specials=(*ctok.special_tokens.values(), ctok.bos_id, ctok.eos_id),
            ).to(device=device, dtype=torch.long)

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
            sliding_window_size=int(args.sliding_window_size),
            loop_start=int(args.loop_start),
            loop_end=int(args.loop_end),
            loop_num_passes=int(args.loop_num_passes),
            loop_gate_rank=int(args.loop_gate_rank),
            n_layers_per_attn_res_block=int(args.n_layers_per_attn_res_block),
            seq_len=T_final,
            checkpoint_loop=bool(args.checkpoint_loop),
            checkpoint_mode=str(args.checkpoint_mode),
            emb_drop=0.0,
            indep_head=bool(args.indep_head),
            use_lexsym=bool(args.use_lexsym),
            use_fourier_attn=bool(args.use_fourier_attn),
            fourier_rel_near=int(args.fourier_rel_near),
            fourier_rel_freqs=int(args.fourier_rel_freqs),
            use_sublayer_scale=bool(args.use_sublayer_scale),
            post_attn_scale=float(args.post_attn_scale),
            post_mlp_scale=float(args.post_mlp_scale),
            use_hydra_mem=bool(args.use_hydra_mem),
            hydra_hd=int(args.hydra_hd),
            lops_scales=bool(args.lops_scales),
            ve_mode=str(args.ve_mode),
            ve_gate_dim=int(args.ve_gate_dim),
            use_smear_gate=bool(args.use_smear_gate),
            smear_dim=int(args.smear_dim),
            use_dualsurface=bool(args.use_dualsurface),
            attn_bias_mode=str(args.attn_bias_mode),
            use_msar12=bool(args.use_msar12),
            use_q_canon=bool(args.use_q_canon),
            use_canon_d=bool(args.use_canon_d),
            use_full_xsa=bool(args.use_full_xsa),
            use_blexmixv=bool(args.use_blexmixv),
            blex_every=int(args.blex_every),
            blex_gate_dim=int(args.blex_gate_dim),
            blex_gate_bias=float(args.blex_gate_bias),
            has_head_bias=(str(args.head_bias_mode) != "none"),
            learn_head_bias=(str(args.head_bias_mode) == "learn_lse0"),
        )
        model = M.Inkling2Mini(mcfg, surface_rows=(surf_rows_all if args.use_dualsurface else None)).to(device)
        model.init_weights(args.seed)
        if lse0_bias is not None:
            model.set_head_bias_(torch.from_numpy(lse0_bias))
        if model.hydra_mem is not None and surf_rows_all is not None:
            model.set_hydra_canon_lut_(surf_rows_all[:, 0])

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = (
            CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device)
            if args.smem_ce
            else False
        )

        if args.compile and device.type == "cuda":
            M.compile_blocks(dynamic=False)
            OZ.compile_optim_helpers()

        opt = OZ.ShardedInklingMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            emb_wd=float(args.emb_wd),
            ve_lr_scale=float(args.ve_lr_scale),
            canon_lr_scale=float(args.canon_lr_scale),
            head_row_eq=float(args.head_row_eq),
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

        # 20-Category LUTs (`0..9` primary `/data/train` + `10..19` role-gated `/data/train/extra/`)
        orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
        w_dead_lut = torch.tensor(
            [
                args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.5 * args.w_tool, 0.0, 0.0, 0.25 * args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [
                0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.5 * args.w_user, 0.0, 0.25 * w_reply, 0.5 * w_tc_shell, 0.0, 0.0, 0.0, 0.0,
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
        w_copy_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w,
            ],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 1.00, 1.00, 0.0, orphan_w,
            ],
            dtype=torch.float32, device=device,
        )
        if args.ctx_only_conj:
            conj_cat_lut = torch.tensor(
                [
                    True, False, True, True, False, False, False, False, True, False,
                    True, False, True, True, False, False, False, False, True, False,
                ],
                dtype=torch.bool, device=device,
            )
        else:
            conj_cat_lut = torch.tensor(
                [
                    True, False, True, True, False, False, True, True, True, True,
                    True, False, True, True, False, False, True, True, True, True,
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
            surf_rows=(model.head_surface_rows if args.use_dualsurface else None),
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
        z_loss_main = float(args.z_loss)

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
            emb_drop_cur = float(args.emb_drop_max) * stg12_scale
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, emb_drop_cur

        def run_step(
            batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None, do_swa_snap: bool = False,
        ):
            ids, cu, mx, tgt, cat_tgt, valid = batch_tuple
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
            (
                af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, emb_drop_cur
            ) = compute_aux_schedules(t_frac_cur, af_cur)
            model.set_dropout(emb_drop_cur if lr_cur > 0.0 else 0.0)

            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )
            w_tot = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask = (
                (cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)
                | (cat_tgt == 16) | (cat_tgt == 17) | (cat_tgt == 19)
            ).to(torch.float32) * vf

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

            loss_main = CK.FusedDenseBF16CE.apply(
                h, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True, z_loss_main, model.head_bias,
            )

            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                hb_det = model.head_bias.detach() if model.head_bias is not None else None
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
                        None, 0.0, False, 0.0, hb_det,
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
                        None, 0.0, False, 0.0, hb_det,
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

            wd_scale = (lr_cur / max(1e-12, peak_lr)) if args.adamc_wd else 1.0
            st = opt.step(
                lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, wd_sched_scale=wd_scale,
            )
            if do_swa_snap and lr_cur > 0.0:
                if args.swa_enable and t_frac_cur >= float(args.swa_start):
                    opt.swa_update()
                if args.pema_enable and t_frac_cur >= float(args.pema_start):
                    opt.pema_update(t_frac_cur, gamma=float(args.pema_gamma))

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                        grp["weight_decay"] = 0.01 * wd_scale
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

        # 7. Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes + 0-attn-replay HBM guard
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        total_vram = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else 0
        is_unloop_auto_ckpt = (int(args.loop_num_passes) == 1) and (not bool(args.checkpoint_loop))
        L_tot = int(args.layers)
        unloop_ckpt_ladder = [
            (False, "none", int(args.loop_start), int(args.loop_end)),
            (True, "split_all", L_tot // 3, (2 * L_tot) // 3),
            (True, "split_all", L_tot // 6, L_tot - (L_tot // 6)),
            (True, "split_all", 0, L_tot),
        ]

        def _set_unloop_ckpt_lvl(lvl: int):
            ck_on, ck_m, ls_c, le_c = unloop_ckpt_ladder[min(max(0, int(lvl)), len(unloop_ckpt_ladder) - 1)]
            model.c["checkpoint_loop"] = ck_on
            model.c["checkpoint_mode"] = ck_m
            model.c["loop_start"] = ls_c
            model.c["loop_end"] = le_c

        stage_ckpt_levels = [0 for _ in stages]
        cur_warm_lvl = 0
        for s_i in range(len(stages)):
            T_s, B_s, e_s = stages[s_i]
            if device.type != "cuda" and s_i > 0:
                break
            n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
            warm_tf = 0.05 if s_i < 2 else 0.80
            if is_unloop_auto_ckpt and device.type == "cuda":
                lvl_try = cur_warm_lvl
                while True:
                    _set_unloop_ckpt_lvl(lvl_try)
                    opt.zero_grads()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    warm_loader = StageLoader(
                        toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                    )
                    oom_hit = 0
                    try:
                        for _ in range(n_warm):
                            b_warm = warm_loader.next(device)
                            run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                    except torch.cuda.OutOfMemoryError:
                        oom_hit = 1
                        opt.zero_grads()
                        torch.cuda.empty_cache()
                    finally:
                        warm_loader.stop()
                    peak_b = float(torch.cuda.max_memory_allocated(device)) if not oom_hit else float(total_vram)
                    st_mem = torch.tensor([float(oom_hit), peak_b], dtype=torch.float64, device=device)
                    if use_ddp:
                        dist.all_reduce(st_mem, op=dist.ReduceOp.MAX)
                    any_oom = int(st_mem[0].item()) > 0
                    max_pk = float(st_mem[1].item())
                    if (any_oom or max_pk > 0.84 * float(total_vram)) and lvl_try + 1 < len(unloop_ckpt_ladder):
                        lvl_try += 1
                        if rank == 0:
                            print(
                                f"[hbm_guard] stage={s_i+1}({T_s}x{B_s}) oom={any_oom} peak={max_pk/1e9:.2f}GB -> "
                                f"escalating unloop split-ckpt level={lvl_try} {unloop_ckpt_ladder[lvl_try]}",
                                flush=True,
                            )
                        continue
                    stage_ckpt_levels[s_i] = lvl_try
                    # Pre-escalate before Stage 3 if Stage 2 (`N_local=32K`) already exceeded 44% VRAM
                    if s_i == 1 and len(stages) >= 3 and stages[2][1] > B_s and max_pk > 0.44 * float(total_vram):
                        cur_warm_lvl = max(lvl_try, 1)
                    else:
                        cur_warm_lvl = lvl_try
                    if rank == 0:
                        print(
                            f"[hbm_preflight] stage={s_i+1}({T_s}x{B_s}) peak={max_pk/1e9:.2f}GB/"
                            f"{total_vram/1e9:.1f}GB ckpt_lvl={lvl_try} {unloop_ckpt_ladder[lvl_try]}",
                            flush=True,
                        )
                    break
            else:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                warm_loader = StageLoader(
                    toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                )
                for _ in range(n_warm):
                    b_warm = warm_loader.next(device)
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                warm_loader.stop()
                if device.type == "cuda" and s_i == 1 and len(stages) >= 3 and stages[2][1] > B_s:
                    peak_b = float(torch.cuda.max_memory_allocated(device))
                    pk_t = torch.tensor([peak_b], dtype=torch.float64, device=device)
                    if use_ddp:
                        dist.all_reduce(pk_t, op=dist.ReduceOp.MAX)
                    peak_s2 = float(pk_t.item())
                    if peak_s2 > 0.56 * float(total_vram) and model.c.get("checkpoint_mode") == "split_pass01":
                        model.c["checkpoint_mode"] = "split_all"
                        mcfg["checkpoint_mode"] = "split_all"
                        if rank == 0:
                            print(f"[hbm_guard] Stage-2 peak={peak_s2/1e9:.2f}GB -> checkpoint_mode='split_all'", flush=True)

        if is_unloop_auto_ckpt:
            _set_unloop_ckpt_lvl(stage_ckpt_levels[0])

        # Unlooped `eval_docs_tool_args_bpb` runs eager packed BF16 + SM90 Triton (`0` Inductor graphs);
        # only warm up `_MSG_GATE` if `loop_num_passes > 1`.
        if device.type == "cuda" and int(args.loop_num_passes) > 1 and (len(val_eval_docs) > 0 or len(seen_eval_docs) > 0):
            warm_ev_docs = (val_eval_docs[:1] or seen_eval_docs[:1]) * world
            eval_docs_tool_args_bpb(
                model, ctok, toks, cats_mmap, offs, warm_ev_docs, rank, world, head_weight=opt.head_act
            )

        model.load_state_dict(init_sd)
        del init_sd
        model.set_dropout(0.0)
        if use_mtp and init_mtp_sd is not None:
            mtp_mod.load_state_dict(init_mtp_sd)
            del init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.swa_free()
        opt.swa_count = 0
        opt.pema_count = 0
        opt.zero_grads()

        # Reset `/data/train/extra/` curriculum fraction & primary-pass progress to `0.0` before clock starts!
        if extra_pool is not None and extra_pool.enabled:
            extra_pool.set_progress(0.0, 0.0)

        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac = stages[0]
        base_bt = float(max(1, cur_T * cur_B))
        cur_batch_mult = 1.0
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            extra_pool=extra_pool, extra_seed=args.seed + 2000,
        )
        first_batch = loader.next(device)

        if rank == 0:
            p_cnts = model.param_counts()
            n_params = p_cnts["total_params"]
            n_mtp_p = sum(p.numel() for p in mtp_params)
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s sys_macros={retok_stats.get('n_sys_macros', 0)} "
                f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={conj_stats} "
                f"params={n_params/1e6:.2f}M(non_emb={p_cnts['non_embed_params']/1e6:.2f}M,ve={p_cnts['ve_params']/1e6:.2f}M,"
                f"hydra={p_cnts.get('hydra_params', 0)/1e6:.2f}M,canon={p_cnts.get('canon_params', 0)/1e6:.2f}M,+mtp={n_mtp_p/1e6:.2f}M) "
                f"ckpt={model.c['checkpoint_mode']} fourier={model.c.get('use_fourier_attn', False)} "
                f"lexsym={model.c.get('use_lexsym', False)} subscale={model.c.get('use_sublayer_scale', False)} "
                f"hydramem={model.c.get('use_hydra_mem', False)} bias={model.c['attn_bias_mode']} msar12={model.c['use_msar12']} "
                f"q_canon={model.c['use_q_canon']} canon_d={model.c['use_canon_d']} xsa={model.c['use_full_xsa']} "
                f"blexmixv={model.c.get('use_blexmixv', False)} head_bias={args.head_bias_mode} ve={model.ve_mode} "
                f"smear={model.use_smear_gate} dualsurf={model.use_dualsurface} triton_attnres={AR.HAS_TRITON} "
                f"smem_ce={smem_ok}(chunk={ce_chunk_eff},z_loss={z_loss_main}) "
                f"prim_ep_toks={primary_epoch_toks/1e6:.1f}M argdense_k={args.argdense_k} "
                f"extra={extra_pool.stats() if extra_pool is not None else None} "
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
        milestone_steps = {int(x.strip()) for x in args.eval_milestones.split(",") if x.strip()}
        if smoke_small and args.max_steps > 0:
            milestone_steps = {max(1, int(args.max_steps) // 2)}
        post_cal_reserve_s = (
            7.5 if (args.swa_enable and args.pema_enable)
            else (4.5 if (args.swa_enable or args.pema_enable) else 1.5)
        )
        step_budget_s = max(10.0, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"train_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s "
                f"milestones={sorted(milestone_steps)} aux_docs={len(aux_hold_docs)} val_docs={len(val_eval_docs)} seen_docs={len(seen_eval_docs)}",
                flush=True,
            )

        # 8. Clocked Speedrun Training Loop + Seen/Unseen Memorization-Gap Milestones + Sphere-SWA / PEMA(fix) + HierCal
        step = 0
        stage_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        primary_tokens_est = 0.0
        stage_prim_tokens = 0.0
        stage_log = []
        milestone_log = []
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
        elapsed_s = 0.0
        avg_dt = 0.25
        last_sync_step = 0
        last_sync_tot = 0.0
        finalized_in_clock = False
        dyn_cfg = {"enabled": False, "lr_head": 0.0}
        swa_info = {
            "enabled": bool(args.swa_enable or args.pema_enable),
            "selected_mode": "live",
            "selected_alpha": 0.0,
            "swa_snapshots": 0,
            "pema_snapshots": 0,
        }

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

            primary_passes_cur = primary_tokens_est / float(max(1, primary_epoch_toks))
            if extra_pool is not None and extra_pool.enabled:
                extra_pool.set_progress(t_frac_sched, primary_passes_cur)
                pa_step, pb_step = extra_pool.mix_probs(t_frac_sched)
                step_prim_toks = max(0.0, 1.0 - pa_step - pb_step) * float(cur_B * cur_T)
            else:
                step_prim_toks = float(cur_B * cur_T)
            primary_tokens_est += step_prim_toks
            stage_prim_tokens += step_prim_toks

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
            do_swa_snap = bool(args.swa_enable or args.pema_enable) and (
                (step % max(1, int(args.swa_every)) == 0)
                or (args.max_steps > 0 and step >= args.max_steps - 1)
            )
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                do_swa_snap=do_swa_snap,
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
                    "eval_s": round(time.perf_counter() - t_ms0, 2),
                }
                milestone_log.append(ms_rec)
                if rank == 0:
                    print(f"[milestone] {ms_rec}", flush=True)

            if should_finalize_now:
                model.eval()
                model.set_dropout(0.0)
                if args.swa_enable and opt.swa_count == 0 and lr_cur > 0.0:
                    opt.swa_update()
                if args.pema_enable and opt.pema_count == 0 and lr_cur > 0.0:
                    opt.pema_update(max(float(args.pema_start), t_frac_sched), gamma=float(args.pema_gamma))
                opt.sync_fp32_to_model()
                t_swa0 = time.perf_counter()
                temp_grid = (0.90, 0.93, 0.95, 0.97, 0.985, 1.0, 1.015, 1.03, 1.06, 1.10)
                inv_taus_grid = [round(1.0 / t, 6) for t in temp_grid] if bool(args.fit_eval_temp) else None
                ev_live = eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world,
                    cand_inv_taus=inv_taus_grid,
                )
                if inv_taus_grid is not None:
                    bpb_live, val_b, best_tau_bpbs = ev_live
                else:
                    bpb_live, val_b = ev_live
                    best_tau_bpbs = None
                cand_scores = {"live": round(bpb_live, 6)}
                best_mode = "live"
                best_alpha = 0.0
                best_bpb = bpb_live
                avg_cands = []
                if args.swa_enable and opt.swa_count >= 1:
                    for a_try in ((1.0,) if smoke_small else (0.75, 1.0)):
                        avg_cands.append(("swa", float(a_try)))
                if args.pema_enable and opt.pema_count >= 1:
                    for a_try in ((1.0,) if smoke_small else (0.75, 1.0)):
                        avg_cands.append(("pema", float(a_try)))
                if avg_cands and len(val_eval_docs) > 0 and val_b > 0:
                    live_bak = None
                    for m_try, a_try in avg_cands:
                        live_bak = opt.sync_avg_to_model(m_try, alpha=a_try, live_adam_backup=live_bak)
                        ev_a = eval_docs_tool_args_bpb(
                            model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world,
                            cand_inv_taus=inv_taus_grid,
                        )
                        if inv_taus_grid is not None:
                            bpb_a, _, tau_bpbs_a = ev_a
                        else:
                            bpb_a, _ = ev_a
                            tau_bpbs_a = None
                        cand_scores[f"{m_try}_{a_try}"] = round(bpb_a, 6)
                        if bpb_a < best_bpb - 1e-5:
                            best_bpb = bpb_a
                            best_mode = m_try
                            best_alpha = float(a_try)
                            best_tau_bpbs = tau_bpbs_a
                    if best_mode != "live" and best_alpha > 0.0:
                        opt.sync_avg_to_model(best_mode, alpha=best_alpha, live_adam_backup=live_bak)
                    else:
                        opt.restore_live_model(live_bak)
                    del live_bak

                swa_snaps = int(opt.swa_count)
                pema_snaps = int(opt.pema_count)
                opt.swa_free()

                selected_inv_tau = 1.0
                pre_temp_bpb = best_bpb
                if inv_taus_grid is not None and best_tau_bpbs is not None and val_b > 0:
                    best_k = int(np.argmin(np.asarray(best_tau_bpbs, dtype=np.float64)))
                    if float(best_tau_bpbs[best_k]) < best_bpb - 5e-5:
                        selected_inv_tau = float(inv_taus_grid[best_k])
                        best_bpb = float(best_tau_bpbs[best_k])
                        model.apply_logit_temperature_(selected_inv_tau)

                hier_cal_info = {"enabled": False}
                if bool(args.use_hier_cal) and len(aux_hold_docs) >= 2 and len(val_eval_docs) >= 2 and val_b > 0:
                    cal_vf, hier_cal_info = calibrate_head_and_post_id_tau_distributed(
                        model, ctok, tagger, toks, cats_mmap, offs,
                        aux_hold_docs, val_eval_docs, rank, world,
                    )
                    hier_cal_info["enabled"] = True
                    if cal_vf is not None:
                        best_bpb = float(cal_vf)

                seen_fin, seen_b_fin = eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world
                )
                fin_rec = {
                    "tag": "final_post_avg",
                    "step": int(step),
                    "tokens": int(total_tokens),
                    "seen_train_bpb": round(seen_fin, 6),
                    "unseen_val_bpb": round(best_bpb, 6),
                    "mem_gap_bpb": round(best_bpb - seen_fin, 6),
                    "seen_bytes": int(seen_b_fin),
                    "unseen_bytes": int(val_b),
                    "selected_mode": best_mode,
                    "selected_alpha": best_alpha,
                    "selected_inv_tau": selected_inv_tau,
                    "hier_cal_selected": hier_cal_info.get("selected", "none"),
                }
                milestone_log.append(fin_rec)
                swa_info = {
                    "enabled": bool(args.swa_enable or args.pema_enable),
                    "swa_snapshots": swa_snaps,
                    "pema_snapshots": pema_snaps,
                    "selected_mode": best_mode,
                    "selected_alpha": best_alpha,
                    "selected_inv_tau": selected_inv_tau,
                    "live_bpb": round(bpb_live, 6),
                    "pre_temp_bpb": round(pre_temp_bpb, 6),
                    "selected_bpb": round(best_bpb, 6),
                    "delta_bpb": round(best_bpb - bpb_live, 6),
                    "candidates": cand_scores,
                    "hier_cal": hier_cal_info,
                    "val_bytes": int(val_b),
                    "eval_s": round(time.perf_counter() - t_swa0, 2),
                }
                if rank == 0:
                    print(f"[swa_select] {swa_info}", flush=True)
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
                if extra_pool is not None and extra_pool.enabled:
                    pa_ex, pb_ex = extra_pool.mix_probs(t_frac_sched)
                    ex_p = (max(0.0, 1.0 - pa_ex - pb_ex), pa_ex, pb_ex)
                else:
                    ex_p = (1.0, 0.0, 0.0)
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                    f"ex=({ex_p[0]:.2f},{ex_p[1]:.2f},{ex_p[2]:.2f}) "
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
                    loader.stop()
                    prim_stage_steps = max(0, int(round(stage_prim_tokens / float(max(1, cur_B * cur_T)))))
                    ep_next, frac_next = loader.cursor_state(prim_stage_steps)
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1,
                        "T": cur_T,
                        "B": cur_B,
                        "steps": stage_steps,
                        "prim_steps_eff": prim_stage_steps,
                        "end_s": round(elapsed_s, 2),
                        "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                        "handoff": (int(ep_next), round(float(frac_next), 4)),
                    })

                    # Hot-swap completed background `AsyncMetadataScanner` plan at stage boundary (`~2ms`)!
                    if meta_pending:
                        if rank == 0:
                            try:
                                raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=0.25, force_kill=False)
                                still_running = (meta_err2 == "running")
                                if raw_m2 is not None:
                                    act_m2 = _slice_raw_meta(raw_m2)
                                    fit2, val2, excl2 = split_and_guard_holdout_docs(
                                        offs, act_m2, prompt_hashes, k_aux_hold, k_val_eval,
                                        args.seed, args.seq_len, prev_fit=aux_hold_docs, prev_val=val_eval_docs,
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
                                    hold_repos2 = sorted({
                                        act_m2[1][int(d)]
                                        for d in excl2
                                        if 0 <= int(d) < len(act_m2[1]) and act_m2[1][int(d)]
                                    })
                                    sel_stats2["meta_hotswapped"] = True
                                    sel_stats2["n_aux_hold"] = len(fit2)
                                    sel_stats2["n_val_eval"] = len(val2)
                                    hs_pkg = (
                                        "swapped", fit2, val2, sorted(excl2), hold_repos2,
                                        p_inc2, repo_ids2, sel_stats2, round(meta_s2, 2), meta_err2,
                                    )
                                elif still_running:
                                    hs_pkg = ("running", None, None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                                else:
                                    hs_pkg = ("failed", None, None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                            except Exception as _e:
                                traceback.print_exc()
                                hs_pkg = ("failed", None, None, None, None, None, None, None, 0.0, repr(_e))
                        else:
                            hs_pkg = None
                        if use_ddp:
                            hs_list = [hs_pkg]
                            dist.broadcast_object_list(hs_list, src=0)
                            hs_pkg = hs_list[0]
                        if hs_pkg[0] == "swapped":
                            meta_pending = False
                            _, aux_hold_docs, val_eval_docs, excl2_l, hold_repos2, p_inc, repo_ids, sel_stats, meta_s, meta_err = hs_pkg
                            train_excl_set = set(excl2_l)
                            if extra_pool is not None:
                                extra_pool.add_hold_repos(hold_repos2)
                            seen_eval_docs = pick_seen_eval_docs(
                                offs, p_inc, train_excl_set, k_seen_eval, args.seed, args.seq_len
                            )
                            resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                            epoch_cache.clear()
                            epoch_cache[(T_final, 0)] = pack_fn(T_final, 0)
                            primary_epoch_toks = max(1, len(epoch_cache[(T_final, 0)][0]) * T_final)
                            if rank == 0:
                                print(
                                    f"[meta_hotswap] meta_s={meta_s:.1f}s err={meta_err} sel={sel_stats}",
                                    flush=True,
                                )
                        elif hs_pkg[0] == "failed":
                            meta_pending = False
                            meta_s, meta_err = hs_pkg[8], hs_pkg[9]
                            if rank == 0:
                                print(f"[meta_hotswap] kept_intrinsic meta_s={meta_s:.1f}s err={meta_err}", flush=True)

                    cur_stage_idx += 1
                    if is_unloop_auto_ckpt:
                        _set_unloop_ckpt_lvl(stage_ckpt_levels[cur_stage_idx])
                    cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_prim_tokens = 0.0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                        extra_pool=extra_pool, extra_seed=args.seed + 2000 + cur_stage_idx * 997,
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
            model.set_dropout(0.0)
            opt.sync_fp32_to_model()
            opt.swa_free()

        # Bit-exact compile-away fold of DualSurface into `embed.weight` & `lm_head.weight` (`0.000s` eval cost!)
        had_dualsurface = bool(model.use_dualsurface)
        model.fold_dualsurface_for_save_()
        mcfg["use_dualsurface"] = False
        mcfg["has_head_bias"] = bool(model.c.get("has_head_bias", False))
        mcfg["has_post_id_tau"] = bool(model.c.get("has_post_id_tau", False))
        if is_unloop_auto_ckpt:
            _set_unloop_ckpt_lvl(0)
            mcfg["checkpoint_loop"] = False
            mcfg["checkpoint_mode"] = "none"
            mcfg["loop_start"] = int(args.loop_start)
            mcfg["loop_end"] = int(args.loop_end)

        extra_summary = extra_pool.stats() if extra_pool is not None else {"enabled": False}

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            cfg_out = {
                "model": mcfg,
                "tokenizer_path": tok_src_path,
                "dyn_eval": dyn_cfg,
                "group_a_wide_unloop_inkling2": {
                    "arch": "fourier_unlooped_inkling_2_mini",
                    "layers": int(args.layers),
                    "hidden": int(args.hidden),
                    "inter": int(args.inter),
                    "heads": int(args.heads),
                    "kv_heads": int(args.kv_heads),
                    "n_layers_per_attn_res_block": int(args.n_layers_per_attn_res_block),
                    "loop_num_passes": int(args.loop_num_passes),
                    "indep_head": bool(args.indep_head),
                    "use_lexsym": bool(args.use_lexsym),
                    "use_fourier_attn": bool(args.use_fourier_attn),
                    "fourier_rel_near": int(args.fourier_rel_near),
                    "fourier_rel_freqs": int(args.fourier_rel_freqs),
                    "use_sublayer_scale": bool(args.use_sublayer_scale),
                    "post_attn_scale": float(args.post_attn_scale),
                    "post_mlp_scale": float(args.post_mlp_scale),
                    "use_hydra_mem": bool(args.use_hydra_mem),
                    "hydra_hd": int(args.hydra_hd),
                    "stage_ckpt_levels": list(stage_ckpt_levels),
                    "checkpoint_mode": str(model.c["checkpoint_mode"]),
                    "lops_scales": bool(args.lops_scales),
                    "attn_bias_mode": str(args.attn_bias_mode),
                    "use_msar12": bool(args.use_msar12),
                    "use_q_canon": bool(args.use_q_canon),
                    "use_canon_d": bool(args.use_canon_d),
                    "use_full_xsa": bool(args.use_full_xsa),
                    "use_blexmixv": bool(args.use_blexmixv),
                    "blex_every": int(args.blex_every),
                    "blex_gate_dim": int(args.blex_gate_dim),
                    "blex_gate_bias": float(args.blex_gate_bias),
                    "stage3_double": bool(args.stage3_double),
                    "head_bias_mode": str(args.head_bias_mode),
                    "lse0_mpt": float(args.lse0_mpt),
                    "win_prop_gamma": float(args.win_prop_gamma),
                    "win_prop_alpha": float(args.win_prop_alpha),
                    "argdense_k": int(args.argdense_k),
                    "use_hier_cal": bool(args.use_hier_cal),
                    "aux_hold_docs": int(args.aux_hold_docs),
                    "sys_macro": bool(args.sys_macro),
                    "n_sys_macros": int(retok_stats.get("n_sys_macros", 0)),
                    "ve_mode": str(args.ve_mode),
                    "ve_gate_dim": int(args.ve_gate_dim),
                    "use_smear_gate": bool(args.use_smear_gate),
                    "smear_dim": int(args.smear_dim),
                    "trained_with_dualsurface": had_dualsurface,
                },
                "optim_and_data_controls": {
                    "adamc_wd": bool(args.adamc_wd),
                    "emb_wd": float(args.emb_wd),
                    "ve_lr_scale": float(args.ve_lr_scale),
                    "canon_lr_scale": float(args.canon_lr_scale),
                    "head_row_eq": float(args.head_row_eq),
                    "z_loss": float(args.z_loss),
                    "fit_eval_temp": bool(args.fit_eval_temp),
                    "emb_drop_max": float(args.emb_drop_max),
                    "ctx_only_conj": bool(args.ctx_only_conj),
                    "conj_end": float(args.conj_end),
                    "unbiased_mtp": bool(args.unbiased_mtp),
                    "swa_start": float(args.swa_start),
                    "swa_every": int(args.swa_every),
                    "pema_enable": bool(args.pema_enable),
                    "pema_start": float(args.pema_start),
                    "pema_gamma": float(args.pema_gamma),
                    "primary_epoch_toks": int(primary_epoch_toks),
                    "primary_passes_est": round(primary_tokens_est / float(max(1, primary_epoch_toks)), 4),
                    "extra": extra_summary,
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
                    "triton_attnres": bool(AR.HAS_TRITON),
                    "conj_stats": conj_stats,
                    "selection": sel_stats,
                    "swa": swa_info,
                    "extra": extra_summary,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                f"stages={stage_log} swa={swa_info} extra={extra_summary} milestones={milestone_log}",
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
        if extra_pool is not None:
            extra_pool.stop()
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
