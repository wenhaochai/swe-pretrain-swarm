"""Group A (`sr-05/exp11`): Unlooped 16L Full-Width Inkling 2 Mini (`D=1024`) + `DCT-FourierRelPos` + `CanonLexical` + `Hydra-MSConv` + `Sqrt-Prop` `lm_head.bias` Prior + `ExtraWindowStream` + `PEMA`/`SWA`.

Validated on a 19-run repo-disjoint Inkling ablation matrix (`#7c1181b`, 2-seed mean `2.65845 -> 2.56852`, `-0.08993` BPB):
  - Zero-padding unlooped `16L` Inkling trunk (`D=1024, I=3072, H=16/4x64, loop_num_passes=1`, `3:1` SWA-1024 : Full-32K at `L3, L7, L11, L15`, `n_layers_per_attn_res_block=4`, `0` ZeRO-1 padded matrices across all 4 Muon buckets)
  - `DCT-FourierRelPos` (`d_rel=16`, continuous Chebyshev/DCT log-distance + 4 log-periodic `(cos, sin)` Fourier pairs)
  - `CanonLexical` (`TokenSmear` + `CanonBigramHash` + per-head `LexicalValueCarry` on RFC-8259/`cat -n` `canon_lut`)
  - Fused 3-Branch Causal Multi-Scale Depthwise Conv (`Hydra-MSConv`, `k in {4, 8, 12}`) + `x0_mlp_anchor`
  - Document-Sqrt-Weighted `<tool_args>` Log-Unigram `lm_head.bias` Prior (`w_d = 1 / sqrt(M_d), eps=0.20`, folded at save)
  - Runtime `<system>` prompt-body macro tokens + 4-channel `DualSurface` (`head_row_eq=0.15`, folded at save)
  - Runtime-discovered `/data/train/extra` `ExtraWindowStream` (`p=0.25 -> 0.15 -> 0` at `t=0.78`)
  - Constant-`N_loc = 32,768` (`16Kx16 -> 32Kx8`) uncheckpointed Clock-WSD + Re-Origined Karras `PEMA` (`gamma=1.94`) + `1/tau` save-time logit temperature calibration
  - Pure static stateless causal LM (`budget.json = {"test_time_adaptation": false}`).
"""
import atexit
import os
import shutil

# Per-UID, per-LOCAL_RANK, per-PID writable /tmp JIT cache isolation BEFORE `import torch` / `triton`
# (`sr-60@d6d8e916` fix for `nanotb/394` & `nanotb/404` shared-FS / stale-umask lock races)
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}_p{os.getpid()}"
os.makedirs(_jit_root, exist_ok=True)
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
atexit.register(shutil.rmtree, _jit_root, True)

import argparse
import collections
from datetime import timedelta
import gzip
import hashlib
import heapq
import json
import math
import multiprocessing
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import warnings
import zlib

import numpy as np
import torch
import torch._dynamo
import torch.distributed as dist
import torch.nn.functional as F

# KNOWN_FAILURES.md #7: raise Dynamo cache_size_limit & recompile_limit well above distinct Block AttnRes depth counts
torch._dynamo.config.cache_size_limit = 64
if hasattr(torch._dynamo.config, "recompile_limit"):
    torch._dynamo.config.recompile_limit = 64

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
import extra_stream as ES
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
INV_TAU_GRID = (0.94, 0.97, 1.00, 1.03, 1.06, 1.09, 1.12)

_FUSED_SETUP_CTX = None


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=0.92)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    # Unlooped 16L Full-Width Inkling 2 Mini (`D=1024`, 16 layers at `loop_passes=1`, 0 ZeRO-1 padding)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--swa_period", type=int, default=4)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--rel_basis", type=str, default="dct_fourier")
    ap.add_argument("--sconv_kernel", type=int, default=4)
    ap.add_argument("--loop_passes", type=int, default=1)
    ap.add_argument("--loop_start", type=int, default=4)
    ap.add_argument("--loop_end", type=int, default=12)
    ap.add_argument("--attn_res_block", type=int, default=4)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--unckpt_max_toks", type=int, default=32768)
    ap.add_argument("--split_ckpt", type=int, default=1)
    ap.add_argument("--try_no_ckpt", type=int, default=1)
    ap.add_argument("--use_static_sconv", type=int, default=1)
    ap.add_argument("--use_split_band", type=int, default=1)
    # Validated Stage-1/2/2c Inkling `S2_9c` architectural + lexical stack (`#7c1181b`)
    ap.add_argument("--use_fourier_attn", type=int, default=1)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--ar_reset_boundary", type=int, default=1)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--use_canon_emb", type=int, default=1)
    ap.add_argument("--use_hydra_msconv", type=int, default=1)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--lexmix_mode", type=str, default="pair8")
    ap.add_argument("--cumul_loop_blocks", type=int, default=0)
    ap.add_argument("--use_dualsurf", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--pass_norms_ar", type=int, default=0)
    ap.add_argument("--x0_mlp_anchor", type=int, default=1)
    ap.add_argument("--x0_mlp_init", type=float, default=0.08)
    ap.add_argument("--o_init_mult", type=float, default=1.0)
    ap.add_argument("--repo_norm_q", type=int, default=0)
    # Sqrt-Prop `<tool_args>` log-unigram `lm_head.bias` prior (folded at save)
    ap.add_argument("--head_bias", type=int, default=1)
    ap.add_argument("--use_head_prior", type=int, default=1)
    ap.add_argument("--head_prior_eps", type=float, default=0.20)
    ap.add_argument("--head_bias_lr_scale", type=float, default=0.25)
    ap.add_argument("--head_bias_wd", type=float, default=0.0)
    # Constant-`N_loc = 32,768` 2-Stage Schedule (`16Kx16 -> 32Kx8`, `stage3_double_batch=0`) + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.15)
    ap.add_argument("--stage2_end", type=float, default=0.78)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Runtime-discovered `/data/train/extra` `ExtraWindowStream`
    ap.add_argument("--use_extra", type=int, default=1)
    ap.add_argument("--extra_p_stage1", type=float, default=0.25)
    ap.add_argument("--extra_p_stage2", type=float, default=0.15)
    ap.add_argument("--extra_workers", type=int, default=2)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD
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
    ap.add_argument("--meta_timeout_s", type=float, default=90.0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE + `<system>` prompt-body macros (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--max_sys_macros", type=int, default=16)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # 9-Category Transducer-Canonicalized Weights + HomoConj-CE + Sync-Free TF-MTP-{2,3}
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
    ap.add_argument("--ctx_only_conj", type=int, default=0)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # SMEM CE + Re-Origined Karras PEMA (`gamma=1.94`) + SWA + `1/tau` Save-Time Calibration + Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--emb_wd", type=float, default=0.0)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=1.94)
    ap.add_argument("--pema_every", type=int, default=8)
    ap.add_argument("--swa_k", type=int, default=8)
    ap.add_argument("--swa_start", type=float, default=0.80)
    ap.add_argument("--inv_tau_cal", type=int, default=1)
    ap.add_argument("--holdout_docs", type=int, default=32)
    ap.add_argument("--post_reserve_s", type=float, default=16.0)
    ap.add_argument("--target_train_wall", type=float, default=3480.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--step_wall_cap", type=float, default=8400.0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--preflight", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    # Local repo-disjoint ablation helpers (default disabled in submissions)
    ap.add_argument("--exclude_repos_file", type=str, default="")
    ap.add_argument("--cache_setup_dir", type=str, default="")
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


def resolve_train_split_dir(data_arg: str) -> str:
    """Resolves `<data>` cleanly whether `tokens.bin` is present or only `sessions.jsonl.gz` exists (`nanotb/379`)."""
    cands = [data_arg, os.path.join(data_arg, "train")]
    for c in cands:
        if os.path.isfile(os.path.join(c, "tokens.bin")) and os.path.isfile(os.path.join(c, "offsets.npy")):
            return c
    for c in cands:
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            if os.path.isfile(os.path.join(c, fn)):
                return c
    return cands[0] if os.path.isdir(cands[0]) else cands[1]


def try_resolve_tokenizer_path(*cands) -> str:
    try:
        return M.resolve_tokenizer_path(*cands)
    except FileNotFoundError:
        return ""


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
    mi = re.search(re_inst, hdr)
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

    is_jsonl_store = False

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


class JsonlSourceStore:
    """Fallback `/tmp` byte-memmap source decoder when `tokens.bin` is absent (`nanotb/379` `--data` compatibility)."""

    is_jsonl_store = True

    def __init__(self, split_dir: str, tmp_parent: str):
        jsonl_path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(split_dir, fn)
            if os.path.isfile(p):
                jsonl_path = p
                break
        if jsonl_path is None:
            raise FileNotFoundError(f"Neither tokens.bin nor sessions.jsonl.gz found under {split_dir}")
        self._tmp_dir = tempfile.mkdtemp(prefix="nanotb_jsonl_src_", dir=tmp_parent)
        raw_path = os.path.join(self._tmp_dir, "texts.utf8")
        byte_starts = []
        byte_ends = []
        cur = 0
        gz_bin = shutil.which("pigz") or shutil.which("gzip")
        proc = None
        try:
            if gz_bin:
                proc = subprocess.Popen([gz_bin, "-dc", jsonl_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                stream = proc.stdout
            else:
                stream = gzip.open(jsonl_path, "rb")
            with open(raw_path, "wb") as fo:
                for raw_line in stream:
                    if not raw_line or not raw_line.strip():
                        continue
                    row = json.loads(raw_line)
                    txt = str(row.get("text", ""))
                    if txt.startswith("<|begin_of_text|>"):
                        txt = txt[17:]
                    if txt.endswith("<|end_of_text|>"):
                        txt = txt[:-15]
                    b = txt.encode("utf-8")
                    fo.write(b)
                    byte_starts.append(cur)
                    cur += len(b)
                    byte_ends.append(cur)
            if proc is not None:
                proc.wait()
            else:
                stream.close()
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
        self._total_bytes = int(cur)
        self._mmap = (
            np.memmap(raw_path, dtype=np.uint8, mode="r", shape=(self._total_bytes,))
            if self._total_bytes > 0
            else np.zeros(0, dtype=np.uint8)
        )
        self.byte_offs = (
            np.stack([np.asarray(byte_starts, dtype=np.int64), np.asarray(byte_ends, dtype=np.int64)], axis=1)
            if byte_starts
            else np.zeros((0, 2), dtype=np.int64)
        )
        # Pseudo-token offsets (`~4 bytes/tok`) so `token_bounds` balances work evenly across workers
        est_lens = np.maximum(2, (self.byte_offs[:, 1] - self.byte_offs[:, 0] + 3) // 4) if len(byte_starts) else np.zeros(0, dtype=np.int64)
        ends = np.cumsum(est_lens)
        starts = np.zeros_like(ends)
        if len(ends) > 1:
            starts[1:] = ends[:-1]
        self.pseudo_offs = np.stack([starts, ends], axis=1) if len(ends) else np.zeros((0, 2), dtype=np.int64)
        self.eot_id = None
        self.added_contents = []

    def decode_doc(self, doc_idx: int):
        blo, bhi = int(self.byte_offs[doc_idx, 0]), int(self.byte_offs[doc_idx, 1])
        if bhi <= blo:
            return "", True, True
        return bytes(self._mmap[blo:bhi]).decode("utf-8", errors="replace"), True, True

    def decode_doc_slice(self, doc_idx: int, sl_toks: int, rng, first_chunk: bool = False):
        s, hb, he = self.decode_doc(doc_idx)
        max_chars = max(512, int(sl_toks) * 4)
        if len(s) <= max_chars:
            return s, hb, he
        if first_chunk:
            return s[:max_chars], hb, False
        eot_pos = s.find("<|eot_id|>")
        sys_skip = min((eot_pos + 10) if (0 <= eot_pos < 24576) else 0, max(0, len(s) - max_chars))
        max_lo = max(sys_skip, len(s) - max_chars)
        off_c = int(rng.integers(sys_skip, max_lo + 1)) if max_lo > sys_skip else sys_skip
        return s[off_c:off_c + max_chars], False, False

    def decode_body(self, toks, slo: int, shi: int):
        # `toks` holds `doc_idx` via `toks[slo]` -> for JsonlSourceStore we pass `doc_idx` via `decode_doc`
        raise NotImplementedError("Use decode_doc for JsonlSourceStore")

    def close(self):
        self._mmap = None
        if self._tmp_dir and os.path.isdir(self._tmp_dir):
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)
_RE_SYS_TURN = re.compile(r"<\|start_header_id\|>system<\|end_header_id\|>([\s\S]{256,32768}?)<\|eot_id\|>")


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_name_str(s: str) -> str:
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


def discover_system_body_macros(texts: list[str], max_macros: int = 16) -> list[str]:
    """Runtime discovery of recurring `<system>` prompt bodies strictly from `--data/train` samples (`0` hardcoding)."""
    if max_macros <= 0 or not texts:
        return []
    counts = collections.Counter()
    for s in texts:
        m = _RE_SYS_TURN.search(s, 0, min(len(s), 49152))
        if m is not None:
            body = m.group(1)
            if 256 <= len(body) <= 32768:
                counts[body] += 1
    min_cnt = max(2, min(4, len(texts) // 20))
    kept = [body for body, cnt in counts.most_common(max_macros) if cnt >= min_cnt]
    return kept


def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,
    exclude_src_set=None,
    slice_toks: int = 4096,
    max_mb: float = 48.0,
    tc_frac: float = 0.10,
    max_sys_macros: int = 16,
) -> M.CopyTikTok:
    """Fits lossless IsoHomoCopy-Aligned byte-level BPE + runtime `<system>` macros strictly on `--data/train`."""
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

    # Sample full leading system turns on a subset so runtime `<system>` body macro discovery sees complete headers
    sys_sample_texts = []
    n_sys_probe = min(len(cand_idxs), 256)
    for idx in cand_idxs[:n_sys_probe]:
        if getattr(src_dec, "is_jsonl_store", False):
            s_head, _, _ = src_dec.decode_doc_slice(idx, 4096, rng, first_chunk=True)
        else:
            slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            s_head, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 4096))
        if s_head:
            sys_sample_texts.append(s_head)
    sys_macros_list = discover_system_body_macros(sys_sample_texts, max_macros=int(max_sys_macros))

    texts = []
    overflow = []
    seen_repos = set()
    raw_bytes = 0
    for k_i, idx in enumerate(cand_idxs):
        if getattr(src_dec, "is_jsonl_store", False):
            s, _, _ = src_dec.decode_doc_slice(idx, sl_toks, rng, first_chunk=(k_i % 20 == 0))
        else:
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
        for sb in sys_macros_list:
            if sb in sc:
                sc = sc.replace(sb, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    n_reserved = len(specials) + len(sys_macros_list)
    n_bpe = max(256, int(target_vocab) - n_reserved)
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
    for sb in sys_macros_list:
        if sb not in special_map and sb not in sys_body_map:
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

    check_samples = list(sys_sample_texts[:4]) + list(texts[:min(8, len(texts))])
    for s in check_samples:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if len(offs) > 0:
            assert int(offs[0, 0]) == 0 and int(offs[-1, 1]) == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    """Stages temporary retokenized memmaps strictly in `/tmp` (never shared-memory ramfs)."""
    need = int(est_bytes * 2.6) + (4 << 30)
    for base in (tempfile.gettempdir(), fallback_parent):
        try:
            if base and os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


class _BaseToolArgsTokenTagger:
    """Exact byte-level + escape-aware 2-gram 9-category classifier operating on CopyTikTok uint16 slices."""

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


def pick_unseen_holdout_docs(offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int):
    """Picks up to `k_holdout` singleton-repo (or singleton-prompt) sessions strictly from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < max(32, k_holdout * 4):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(128, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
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
    repo_norm_q: bool = False,
):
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

    if repo_norm_q:
        repo_num = np.bincount(repo_ids, weights=eff_L_train * q_raw, minlength=n_repos)
        mean_q = repo_num / np.maximum(repo_toks, 1.0)
        score = repo_w[repo_ids] * (q_raw / np.maximum(mean_q[repo_ids], 1e-6))
    else:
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
        "repo_norm_q": bool(repo_norm_q),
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
            always_list.append(grp[0])
            u0 = float(rng.random())
            if len(grp) > 1:
                r_idxs = np.asarray(grp[1:], dtype=np.int64)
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
    ctx_warmup: int = 128,
    epoch: int = 0,
):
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
    orphan_damp: bool = False,
    orphan_prefix: int = 4096,
):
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
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` with zero-blocking `ExtraWindowStream` mixing."""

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
        orphan_damp: bool = False,
        orphan_prefix: int = 4096,
        extra_stream=None,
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
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.extra_stream = extra_stream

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
            self._thr = threading.Thread(target=self._run, daemon=False)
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
                        slot_idx = self.free_q.get(timeout=0.1)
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
                    ext_win = None
                    if self.extra_stream is not None and self.extra_stream.should_use_extra():
                        ext_win = self.extra_stream.try_pop_window(T)
                    if ext_win is not None:
                        ids_1d, cats_1d, elig_1d = ext_win
                    else:
                        b_idx = int(self._perm[base + j])
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                            orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                        )
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d
                tgt_flat, cat_tgt_flat, valid_flat = build_dense_targets(ids_2d, cats_2d, elig_2d, self.eos_id)
                cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(ids_2d, eos_id=self.eos_id)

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
                        self.q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                pos += 1
        except BaseException as exc:
            self.q.put(exc)

    def next(self, device):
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


# --------------------- Training-Only Detached `<tool_call>` Multi-Token Prediction + Clock-WSD Schedule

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
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.head2 = _MTPHorizonHead(hidden, n_ctx_toks=1, eps=eps)
        self.head3 = _MTPHorizonHead(hidden, n_ctx_toks=2, eps=eps)

    @torch.no_grad()
    def init_weights(self, seed: int):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3030)
        self.head2.init_weights(gen)
        self.head3.init_weights(gen)


def step_clock_frac(s_frac: float) -> float:
    """Linear step-to-schedule mapping (`N_loc = 32,768` constant `262,144` global tokens/step across both stages)."""
    return min(1.0, max(0.0, float(s_frac)))


def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.68,
    anneal_min: float = 0.15,
    mom_cooldown: bool = True,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    crit_batch_exp: float = 0.35,
    sde_ramp_steps: int = 32,
):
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


def compute_sqrt_prop_head_prior(
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    holdout_set: set,
    eps_smooth: float,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """8-rank sharded Document-Sqrt-Weighted `<tool_args>` Log-Unigram Prior (`w_d = 1 / sqrt(M_d)`),
    smoothed with `eps_smooth / v_eff` and shifted so `logsumexp(prior) == 0.0`."""
    V = int(ctok.vocab_size)
    v_eff = min(
        V,
        max(
            1,
            len(ctok.mergeable_ranks) + len(ctok.special_tokens) + len(ctok.system_bodies),
        ),
    )
    eos_id = int(ctok.eos_id)
    train_docs = [i for i in range(len(offs)) if i not in holdout_set]
    w_counts = np.zeros(V, dtype=np.float64)
    n_arg_docs = 0
    tot_arg_toks = 0
    for d in train_docs[rank::world]:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        if hi - lo < 2:
            continue
        ids_s = toks[lo:hi]
        c_s = cats_mmap[lo:hi]
        is_arg = ((c_s[1:] == 6) | (c_s[1:] == 7)) & (ids_s[:-1] != eos_id) & (ids_s[1:] != eos_id)
        m_d = int(is_arg.sum())
        if m_d > 0:
            n_arg_docs += 1
            tot_arg_toks += m_d
            arg_toks = np.asarray(ids_s[1:][is_arg], dtype=np.int64)
            w_counts += np.bincount(arg_toks, minlength=V).astype(np.float64) * (1.0 / math.sqrt(float(m_d)))

    pack_t = torch.empty(V + 2, dtype=torch.float64, device=device)
    pack_t[:V] = torch.from_numpy(w_counts).to(device=device, dtype=torch.float64)
    pack_t[V] = float(n_arg_docs)
    pack_t[V + 1] = float(tot_arg_toks)
    if use_ddp and world > 1:
        dist.all_reduce(pack_t, op=dist.ReduceOp.SUM)

    wc = pack_t[:V].cpu().numpy()
    n_docs_all = int(round(float(pack_t[V].item())))
    n_toks_all = int(round(float(pack_t[V + 1].item())))
    tot_w = float(wc[:v_eff].sum())
    if tot_w <= 0.0:
        return None, {"enabled": False, "reason": "no_arg_tokens"}

    eps = max(1e-4, min(0.95, float(eps_smooth)))
    probs = np.zeros(V, dtype=np.float64)
    probs[:v_eff] = (1.0 - eps) * (wc[:v_eff] / tot_w) + eps / float(v_eff)
    prior = np.full(V, -30.0, dtype=np.float64)
    prior[:v_eff] = np.log(np.maximum(probs[:v_eff], 1e-12))
    prior_t = torch.from_numpy(prior).to(device=device, dtype=torch.float32)
    prior_t = prior_t - torch.logsumexp(prior_t, dim=0)
    stats = {
        "enabled": True,
        "eps": round(eps, 4),
        "v_eff": int(v_eff),
        "arg_docs": int(n_docs_all),
        "arg_toks": int(n_toks_all),
        "tot_sqrt_w": round(tot_w, 2),
        "min": round(float(prior_t[:v_eff].min().item()), 3),
        "max": round(float(prior_t[:v_eff].max().item()), 3),
    }
    return prior_t, stats


def _filter_docs_with_args(doc_ids, cats_mmap: np.ndarray, offs: np.ndarray, T_w: int, stride: int, max_windows: int = 2):
    kept = []
    for d in doc_ids:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        L = hi - lo
        if L < 8:
            continue
        c = cats_mmap[lo:hi]
        if int(np.sum((c == 6) | (c == 7))) >= 8:
            kept.append(int(d))
    return kept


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
    is_jsonl = bool(getattr(src_dec, "is_jsonl_store", False))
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
            if is_jsonl:
                s, hb, he = src_dec.decode_doc(src_idx)
            else:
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


@torch.no_grad()
def eval_static_val_bpb_grid(
    mdl: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    doc_ids_eval,
    fixed_N_loc: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    inv_taus=(1.0,),
    max_windows: int = 2,
) -> list[float]:
    """Evaluates unseen-repo `dev_bpb_tool_args` proxy across `inv_taus` in ONE forward pass per window at `fixed_N_loc`."""
    n_taus = len(inv_taus)
    if not doc_ids_eval:
        return [0.0] * n_taus
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
    T_w = int(mdl.c["seq_len"])
    eval_len = max(T_w, int(fixed_N_loc))
    stride = max(1, T_w // 2)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)

    all_windows = []
    for d in doc_ids_eval:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        L = hi - lo
        if L < 4:
            continue
        pos = 0
        prev_end = 0
        w_cnt = 0
        while pos < L and w_cnt < max_windows:
            end = min(L, pos + T_w)
            w_len = end - pos
            sf = max(1, prev_end - pos)
            if sf < w_len:
                w_cats = cats_mmap[lo + pos:lo + end]
                arg_rel = np.flatnonzero(((w_cats == 6) | (w_cats == 7)) & (np.arange(w_len) >= sf))
                if len(arg_rel) > 0:
                    all_windows.append((w_len, int(lo + pos), int(lo + end), arg_rel))
                    w_cnt += 1
            if end >= L:
                break
            prev_end = end
            pos += stride
    all_windows.sort(key=lambda x: -x[0])
    local_windows = all_windows[rank::world]

    pad_np = np.empty(eval_len, dtype=np.int64)
    tot_nlls = [0.0] * n_taus
    tot_bytes = 0
    w_head = (
        LEX.compose_vocab(mdl.lm_head.weight, mdl.head_surface_rows)
        if mdl.head_surface_rows is not None
        else mdl.lm_head.weight
    )
    act_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    W_dt = w_head.to(act_dt)
    b_eff = mdl.effective_bias()
    b_dt = b_eff.to(act_dt) if b_eff is not None else None

    for w_len, a_lo, a_hi, arg_rel in local_windows:
        pad_np.fill(bos_id)
        pad_np[:w_len] = toks[a_lo:a_hi]
        _pad_tail_2048(pad_np, w_len, eval_len, eos_id)
        ids_1d = torch.from_numpy(pad_np).to(device=device, dtype=torch.long)
        cu, mx = M.doc_boundaries(ids_1d.view(1, eval_len), eos_id=eos_id)
        h = mdl.hidden(ids_1d, cu, mx)

        pred_idx = torch.from_numpy(arg_rel - 1).to(device=device, dtype=torch.long)
        tgt_np = np.asarray(toks[a_lo + arg_rel], dtype=np.int64)
        tgt_t = torch.from_numpy(tgt_np).to(device=device, dtype=torch.long)
        h_arg = h.index_select(0, pred_idx)
        logits_arg = F.linear(h_arg, W_dt, b_dt).float()
        for k_t, inv_t in enumerate(inv_taus):
            scaled_logits = logits_arg if abs(float(inv_t) - 1.0) < 1e-8 else (logits_arg * float(inv_t))
            tot_nlls[k_t] += float(F.cross_entropy(scaled_logits, tgt_t, reduction="sum").item())
        tot_bytes += int(pb_lens[tgt_np].sum())

    t_vec = torch.tensor(tot_nlls + [float(tot_bytes)], dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
    b_all = float(t_vec[-1].item())
    if b_all <= 0:
        return [99.0] * n_taus
    denom = b_all * math.log(2.0)
    return [float(t_vec[k_t].item()) / denom for k_t in range(n_taus)]


def eval_static_val_bpb(
    mdl: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    doc_ids_eval,
    fixed_N_loc: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    max_windows: int = 2,
) -> float:
    return eval_static_val_bpb_grid(
        mdl, ctok, toks, cats_mmap, offs, doc_ids_eval,
        fixed_N_loc=fixed_N_loc, device=device, rank=rank, world=world,
        use_ddp=use_ddp, inv_taus=(1.0,), max_windows=max_windows,
    )[0]


def _build_inkling_cfg(args, vocab_size: int, bos_id: int, eos_id: int, seq_len: int, eot_id: int = -1) -> dict:
    hd = int(args.head_dim)
    d_rel = int(args.d_rel)
    return dict(
        M.CONFIG,
        vocab=int(vocab_size),
        bos_id=int(bos_id),
        eos_id=int(eos_id),
        eot_id=int(eot_id),
        hidden=int(args.hidden),
        inter=int(args.mlp_dim),
        layers=int(args.layers),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=hd,
        seq_len=int(seq_len),
        sliding_window_size=int(args.sliding_window),
        swa_period=int(args.swa_period),
        full_attn_offset=int(args.full_attn_offset),
        d_rel=d_rel,
        rel_extent=int(args.rel_extent),
        use_fourier_attn=bool(args.use_fourier_attn),
        fourier_rel_near=int(args.fourier_rel_near),
        fourier_rel_freqs=int(args.fourier_rel_freqs),
        qk_l2_clip_threshold=round(2.0 * math.sqrt(hd), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(d_rel), 6),
        sconv_kernel_size=int(args.sconv_kernel),
        loop_num_passes=int(args.loop_passes),
        loop_start=int(args.loop_start),
        loop_end=int(args.loop_end),
        n_layers_per_attn_res_block=int(args.attn_res_block),
        ar_reset_boundary=bool(args.ar_reset_boundary),
        sublayer_scale=bool(args.sublayer_scale),
        attn_scale_init=float(args.attn_scale_init),
        mlp_scale_init=float(args.mlp_scale_init),
        loop_gate_rank=int(args.loop_gate_rank),
        checkpoint_loop=bool(args.checkpoint_loop),
        unckpt_max_toks=int(args.unckpt_max_toks),
        use_static_sconv=bool(args.use_static_sconv),
        use_split_band=bool(args.use_split_band),
        use_smear=bool(args.use_smear),
        use_canon_emb=bool(args.use_canon_emb),
        use_hydra_msconv=bool(args.use_hydra_msconv),
        use_canon_d=bool(args.use_canon_d),
        lexmix_mode=str(args.lexmix_mode),
        cumul_loop_blocks=int(args.cumul_loop_blocks),
        use_dualsurf=bool(args.use_dualsurf),
        pass_norms_ar=bool(args.pass_norms_ar),
        x0_mlp_anchor=bool(args.x0_mlp_anchor),
        x0_mlp_init=float(args.x0_mlp_init),
        o_init_mult=float(args.o_init_mult),
        head_bias=bool(args.head_bias),
        emb_drop=float(args.emb_drop),
    )


def run_peak_gpu_preflight(args, max_local_toks: int, T_final: int, device: torch.device, rank: int, world: int, use_ddp: bool):
    """Collective-free `N_loc = 32,768` HBM preflight + Inductor/Triton kernel pre-compilation before `clock.init()`."""
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    V_pf = int(args.target_vocab)
    bos_pf, eos_pf = V_pf - 12, V_pf - 11
    pf_cfg = _build_inkling_cfg(args, V_pf, bos_pf, eos_pf, T_final)
    pf_cfg["use_dualsurf"] = False
    pf_model = M.Inkling2Mini(pf_cfg).to(device)
    pf_model.train()

    N_loc = int(max_local_toks)
    B_loc = max(1, N_loc // max(1, T_final))
    ids_pf = torch.randint(0, max(2, V_pf - 16), (B_loc, T_final), device=device, dtype=torch.long)
    if T_final >= 4096:
        ids_pf[:, T_final // 2] = eos_pf
    cu_pf, mx_pf = M.doc_boundaries(ids_pf, eos_id=eos_pf)
    tgt_pf = torch.randint(0, max(2, V_pf - 16), (N_loc,), device=device, dtype=torch.long)
    w_pf = torch.ones(N_loc, device=device, dtype=torch.float32)
    am_pf = torch.ones(N_loc, device=device, dtype=torch.float32)
    w_sum_pf = torch.tensor(float(N_loc), device=device, dtype=torch.float32)
    ce_chunk_pf = min(int(args.ce_chunk), N_loc)
    ce_ws_pf = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_pf, vocab=V_pf, hidden=int(args.hidden), device=device, world=1, alloc_wgrad=True
    )
    W_pf = pf_model.lm_head.weight.detach().to(torch.bfloat16).requires_grad_(True)
    b_pf = pf_model.effective_bias()

    h_pf = pf_model.hidden(ids_pf.reshape(-1), cu_pf, mx_pf)
    loss_pf = CK.FusedDenseBF16CE.apply(
        h_pf, W_pf, tgt_pf, w_pf, am_pf, w_sum_pf, None, 1.0, ce_ws_pf, None, None, None, None, 0.0, True, b_pf
    )
    loss_pf.backward()
    torch.cuda.synchronize(device)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    res_gb = torch.cuda.max_memory_reserved(device) / (1024.0 ** 3)

    del loss_pf, h_pf, W_pf, b_pf, ce_ws_pf, ids_pf, cu_pf, tgt_pf, w_pf, am_pf, pf_model
    torch.cuda.empty_cache()
    dt = time.perf_counter() - t0
    if rank == 0:
        print(
            f"[preflight] peak N_loc={N_loc} (B_loc={B_loc}xT={T_final}, unckpt_max={int(args.unckpt_max_toks)}) "
            f"fwd+bwd OK in {dt:.2f}s | peak_alloc={peak_gb:.2f}GiB reserved={res_gb:.2f}GiB",
            flush=True,
        )
    return peak_gb, res_gb


def run_pre_cuda_fused_setup(args, rank: int, world: int, t_start_epoch: float):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU."""
    global _FUSED_SETUP_CTX
    train_dir = resolve_train_split_dir(args.data)
    tok_src_path = try_resolve_tokenizer_path(
        os.path.join(args.data, "tokenizer", "tokenizer.json"),
        os.path.join(args.data, "tokenizer.json"),
        os.path.join(os.path.dirname(os.path.abspath(train_dir)), "tokenizer", "tokenizer.json"),
        args.data,
    )
    cache_dir = str(args.cache_setup_dir).strip()
    cache_meta_flag = os.path.join(cache_dir, "_cached_ready.json") if cache_dir else ""
    ready_flag = os.path.join(args.out, "_setup_ready.json")

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        if os.path.exists(ready_flag):
            try:
                os.unlink(ready_flag)
            except OSError:
                pass
        jsonl_store = None
        try:
            if cache_dir and os.path.isfile(cache_meta_flag):
                with open(cache_meta_flag, "r", encoding="utf-8") as fc:
                    c_info = json.load(fc)
                shutil.copyfile(os.path.join(cache_dir, "custom_tok.json"), os.path.join(args.out, "custom_tok.json"))
                ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
                tagger = ToolArgsTokenTagger(ctok)
                tmp_dir = cache_dir
                total_toks = int(c_info["total_toks"])
                t_tok_fit = float(c_info.get("tok_fit_s", 0.0))
                offs = np.load(os.path.join(cache_dir, "offs.npy"))
                doc_indices = np.load(os.path.join(cache_dir, "doc_indices.npy"))
                prompt_hashes = np.load(os.path.join(cache_dir, "prompt_hashes.npy"))
                sess_hashes = np.load(os.path.join(cache_dir, "sess_hashes.npy"))
                with open(os.path.join(cache_dir, "repo_fb.json"), "r", encoding="utf-8") as fr:
                    repo_fb_list = json.load(fr)
                meta_scanner = AsyncMetadataScanner(train_dir, int(c_info["n_total_docs"]), timeout_s=args.meta_timeout_s)
                ready_info = dict(c_info, ts=time.time(), tmp_dir=tmp_dir, cached=True)
            else:
                has_tokens_bin = (
                    os.path.isfile(os.path.join(train_dir, "tokens.bin"))
                    and os.path.isfile(os.path.join(train_dir, "offsets.npy"))
                    and bool(tok_src_path)
                )
                if has_tokens_bin:
                    src_toks, src_offs = load_source_tokens(train_dir)
                    src_dec = SourceDecoder(tok_src_path)
                else:
                    jsonl_store = JsonlSourceStore(train_dir, tempfile.gettempdir())
                    src_toks = None
                    src_offs = jsonl_store.pseudo_offs
                    src_dec = jsonl_store
                meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)

                t_tok0 = time.perf_counter()
                ctok = fit_copy_tokenizer(
                    src_toks, src_offs, src_dec,
                    target_vocab=args.target_vocab,
                    fit_docs=args.tok_fit_docs,
                    seed=args.seed,
                    slice_toks=args.tok_fit_slice_toks,
                    max_mb=args.tok_fit_max_mb,
                    tc_frac=args.tok_fit_tc_frac,
                    max_sys_macros=args.max_sys_macros,
                )
                ctok.save(os.path.join(args.out, "custom_tok.json"))
                t_tok_fit = time.perf_counter() - t_tok0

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
                    cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64) if n_total > 0 else np.zeros(0, dtype=np.int64)
                    if getattr(src_dec, "is_jsonl_store", False):
                        cal_texts = [src_dec.decode_doc(int(i))[0] for i in cal_idx]
                    else:
                        cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
                    cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
                    tc0 = time.perf_counter()
                    for s_cal in cal_texts:
                        ctok.encode_to_numpy(s_cal)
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
                if cache_dir:
                    os.makedirs(cache_dir, exist_ok=True)
                    tmp_dir = cache_dir
                else:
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
                        res_p1 = [_fused_worker_pass1(tasks_p1[0])] if tasks_p1 else []
                        total_toks = int(res_p1[0][1].sum()) if res_p1 else 0
                        with open(os.path.join(tmp_dir, "merged.u16"), "wb") as f_m16:
                            f_m16.truncate(total_toks * 2)
                        with open(os.path.join(tmp_dir, "merged_cats.u8"), "wb") as f_m8:
                            f_m8.truncate(total_toks)
                        if res_p1:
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
                    "sys_macros": int(len(ctok.system_bodies)),
                    "source_mode": "jsonl" if getattr(src_dec, "is_jsonl_store", False) else "tokens_bin",
                    "cached": bool(cache_dir),
                }
                if cache_dir:
                    shutil.copyfile(os.path.join(args.out, "custom_tok.json"), os.path.join(cache_dir, "custom_tok.json"))
                    with open(os.path.join(cache_dir, "repo_fb.json"), "w", encoding="utf-8") as fr:
                        json.dump(repo_fb_list, fr)
                    with open(cache_meta_flag, "w", encoding="utf-8") as fc:
                        json.dump(ready_info, fc)
            tmp_flag = ready_flag + f".tmp.{os.getpid()}"
            with open(tmp_flag, "w", encoding="utf-8") as f_rf:
                json.dump(ready_info, f_rf)
            os.replace(tmp_flag, ready_flag)
        except BaseException as exc_setup:
            err_flag = ready_flag + f".tmp.{os.getpid()}"
            try:
                with open(err_flag, "w", encoding="utf-8") as f_rf:
                    json.dump({"ts": time.time(), "error": repr(exc_setup)}, f_rf)
                os.replace(err_flag, ready_flag)
            except Exception:
                pass
            raise
        finally:
            if jsonl_store is not None:
                jsonl_store.close()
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
        if "error" in ready_info:
            raise RuntimeError(f"Rank-0 pre-CUDA setup failed: {ready_info['error']}")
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
        train_dir, tok_src_path, ctok, tagger,
        toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
        repo_fb_list, meta_scanner, tmp_dir, ready_info,
    )


def _cleanup_retok_dir(path: str, rank: int, keep_cached: bool = False):
    if keep_cached:
        return
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def _run_main():
    t_wall0 = time.perf_counter()
    t_start_epoch = time.time()
    args = parse()
    use_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    keep_cached_dir = bool(str(args.cache_setup_dir).strip())
    meta_scanner = None
    loader = None
    extra_stream = None
    try:
        # 1. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL
        (
            train_dir, tok_src_path, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
        ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        n_src_docs = int(retok_stats.get("n_total_docs", len(doc_indices)))
        t_tok_fit = float(retok_stats["tok_fit_s"])

        # 2. Initialize CUDA + NCCL/Gloo AFTER forked CPU workers have cleanly exited
        if use_ddp:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                dist.init_process_group(backend="nccl", timeout=timedelta(seconds=180), device_id=device)
            else:
                device = torch.device("cpu")
                dist.init_process_group(backend="gloo", timeout=timedelta(seconds=180))
            rank = dist.get_rank()
            world = dist.get_world_size()
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_gloo = use_ddp and dist.get_backend() == "gloo"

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

        smoke_mode = (0 < args.max_steps <= 16) or (len(offs) < 128)
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            T2 = T_final
            B2 = B_final
            if int(args.stage3_double_batch) > 0:
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, float(args.stage2_end)),
                    (T_final, B_final * 2, 2.0),
                ]
            else:
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, 2.0),
                ]
        else:
            stages = [(T_final, B_final, 2.0)]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

        if not bool(args.use_static_sconv):
            M.static_sconv = M._STATIC_SCONV_MOD.static_sconv_ref
        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), int(ctok.vocab_size))] = None
        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        # 3. Collective-free `N_loc = 32,768` GPU preflight synchronized via `all_reduce(MAX)` before `clock.init()`
        if device.type == "cuda" and args.preflight and not smoke_mode:
            try:
                if int(args.try_no_ckpt) > 0 and int(args.loop_passes) == 1:
                    args.unckpt_max_toks = max(int(args.unckpt_max_toks), max_local_toks)
                while True:
                    pf_oom = 0
                    pf_peak = 0.0
                    try:
                        pf_peak, _ = run_peak_gpu_preflight(args, max_local_toks, T_final, device, rank, world, use_ddp)
                    except torch.cuda.OutOfMemoryError:
                        traceback.print_exc()
                        pf_oom = 1
                    if use_ddp:
                        oom_t = torch.tensor([float(pf_oom), float(pf_peak)], device=device, dtype=torch.float32)
                        dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                        pf_oom = int(oom_t[0].item() > 0.5)
                        pf_peak = float(oom_t[1].item())
                    if int(args.unckpt_max_toks) > 0 and (pf_oom or pf_peak > 62.0):
                        args.unckpt_max_toks = 0
                        args.checkpoint_loop = 1
                        torch.cuda.empty_cache()
                        if rank == 0:
                            print(
                                f"[warn] uncheckpointed N_loc={max_local_toks} hit {pf_peak:.2f}GiB (oom={pf_oom}); falling back to unckpt_max_toks=0",
                                flush=True,
                            )
                        continue
                    break
                if pf_oom:
                    raise RuntimeError(f"GPU preflight OOM even with unckpt_max_toks={args.unckpt_max_toks}")
                if use_ddp:
                    dist.barrier()
            except Exception as pf_exc:
                if args.compile and "Compiler" in repr(pf_exc):
                    if rank == 0:
                        print(f"[warn] Inductor C++ compiler unavailable ({pf_exc}); falling back to eager+Triton", flush=True)
                    M._SLIDE_PRE = M._sliding_attn_pre
                    M._FULL_PRE = M._full_attn_pre
                    M._ATTN_POST = M._attn_out_and_sconv
                    M._MLP_POST = M._mlp_and_sconv
                    M._MSG_GATE = M._msg_gate_fn
                    OZ._muon_shard_c_row = OZ._muon_shard_step_row
                    OZ._muon_shard_c_col = OZ._muon_shard_step_col
                    OZ._adamh_sh1_c = OZ._adamh_sharded_part1
                    OZ._adamh_sh2_c = OZ._adamh_sharded_part2
                    args.compile = 0
                    run_peak_gpu_preflight(args, max_local_toks, T_final, device, rank, world, use_ddp)
                    if use_ddp:
                        dist.barrier()
                else:
                    raise

        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join overlapped metadata scan + runtime `/data/train/extra` subset discovery (wrapped in rank-0 try/except)
        if rank == 0:
            try:
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                raw_meta, meta_s, meta_err = meta_scanner.join()
                if raw_meta is not None:
                    if len(doc_indices) != n_src_docs:
                        res_full, repos_full, insts_full = raw_meta
                        idx_np = np.asarray(doc_indices, dtype=np.int64)
                        meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
                    else:
                        meta = raw_meta
                else:
                    meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))

                excl_repos = set()
                if str(args.exclude_repos_file).strip():
                    with open(str(args.exclude_repos_file).strip(), "r", encoding="utf-8") as fe:
                        raw_er = fe.read().strip()
                    if raw_er.startswith("["):
                        excl_repos = set(json.loads(raw_er))
                    else:
                        excl_repos = {ln.strip() for ln in raw_er.splitlines() if ln.strip()}

                k_hold = int(args.holdout_docs) if int(args.holdout_docs) > 0 else 0
                if smoke_mode and k_hold > 0:
                    k_hold = min(10, max(4, len(offs) // 8))
                holdout_docs = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len)
                holdout_set = set(holdout_docs)
                if excl_repos and meta is not None:
                    repos_cur = meta[1]
                    for di, rk in enumerate(repos_cur):
                        if rk and rk in excl_repos:
                            holdout_set.add(int(di))

                # Canonicalize unseen holdout + excluded repos so `ExtraWindowStream` never leaks holdout repos
                excl_extra_canon = set()
                for rk in excl_repos:
                    ck = ES.canon_repo_key(rk)
                    if ck:
                        excl_extra_canon.add(ck)
                if meta is not None:
                    for di in holdout_set:
                        if 0 <= di < len(meta[1]):
                            ck = ES.canon_repo_key(meta[1][di])
                            if ck:
                                excl_extra_canon.add(ck)

                extra_disc_info = None
                if bool(args.use_extra) and os.path.isdir(os.path.join(train_dir, "extra")):
                    try:
                        extra_disc_info = ES.auto_discover_subsets(train_dir)
                    except Exception:
                        traceback.print_exc()
                        extra_disc_info = None

                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, meta, prompt_hashes, holdout_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    repo_norm_q=bool(args.repo_norm_q),
                )
                val_doc_ids = list(holdout_docs)
                plan_pkg = (
                    "ok",
                    shard_of, n_prompts, eff_shards,
                    sorted(holdout_set), val_doc_ids, p_inc, repo_ids, sel_stats,
                    sorted(excl_extra_canon), extra_disc_info, round(meta_s, 2), meta_err,
                )
            except Exception as exc_plan:
                traceback.print_exc()
                plan_pkg = ("failed", repr(exc_plan))
            finally:
                meta_scanner.close()
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if plan_pkg[0] != "ok":
            raise RuntimeError(f"Rank-0 selection plan failed: {plan_pkg[1]}")
        (
            _,
            shard_of, n_prompts, eff_shards,
            holdout_list, val_doc_ids, p_inc, repo_ids, sel_stats,
            excl_extra_list, extra_disc_info, meta_s, meta_err,
        ) = plan_pkg
        holdout_set = set(holdout_list)
        excl_extra_canon = set(excl_extra_list)

        # 5. Build logical `3:1` SWA-1024 : Full-32K (`L3, L7, L11, L15`) attention-area cost model + StageLoader cache
        eot_tok_id = int(ctok.special_tokens.get("<|eot_id|>", -1))
        mcfg = _build_inkling_cfg(args, ctok.vocab_size, ctok.bos_id, ctok.eos_id, T_final, eot_id=eot_tok_id)
        logical_windows = []
        sw = int(mcfg["sliding_window_size"])
        sw_p = max(1, int(mcfg.get("swa_period", 4)))
        full_off = int(mcfg.get("full_attn_offset", sw_p - 1)) % sw_p
        ls_i, le_i, n_lp = int(mcfg["loop_start"]), int(mcfg["loop_end"]), int(mcfg["loop_num_passes"])
        for l_i in range(ls_i):
            logical_windows.append(-1 if ((l_i % sw_p) == full_off) else sw)
        for _ in range(n_lp):
            for l_i in range(ls_i, le_i):
                logical_windows.append(-1 if ((l_i % sw_p) == full_off) else sw)
        for l_i in range(le_i, int(mcfg["layers"])):
            logical_windows.append(-1 if ((l_i % sw_p) == full_off) else sw)

        resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=logical_windows,
            )

        epoch_cache = {}
        for (T_s, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        # 6. Shared 9-Category LUTs + Model + Sqrt-Prop `head_prior` + ZeRO-1 `ShardedInklingMuonH` + `ToolCallMTPAdapter`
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
        orphan_w = float(args.orphan_scale) if bool(args.orphan_damp) else 1.0
        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w],
            dtype=torch.float32, device=device,
        )
        if bool(args.ctx_only_conj):
            conj_cat_lut = torch.tensor(
                [True, False, True, True, False, False, False, False, True, False],
                dtype=torch.bool, device=device,
            )
        else:
            conj_cat_lut = torch.tensor(
                [True, False, True, True, False, False, True, True, True, True],
                dtype=torch.bool, device=device,
            )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

        ds_specials = (*ctok.special_tokens.values(), *ctok.system_bodies.values(), ctok.bos_id, ctok.eos_id)
        surf_rows = (
            LEX.surface_rows(ctok.pb, tagger.canon_lut, ds_specials).to(device)
            if bool(args.use_dualsurf)
            else None
        )
        model = M.Inkling2Mini(mcfg, surface_rows=surf_rows).to(device)
        model.init_weights(args.seed)

        if bool(args.use_head_prior) and bool(args.head_bias):
            prior_t, head_prior_stats = compute_sqrt_prop_head_prior(
                ctok, toks, cats_mmap, offs, holdout_set,
                eps_smooth=float(args.head_prior_eps),
                device=device, rank=rank, world=world, use_ddp=use_ddp,
            )
            if prior_t is not None:
                model.set_head_prior(prior_t)
        else:
            head_prior_stats = {"enabled": False}

        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, int(args.hidden), device) if (args.smem_ce and device.type == "cuda") else False

        opt = OZ.ShardedInklingMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            emb_wd=float(args.emb_wd),
            head_row_eq=float(args.head_row_eq),
            head_bias_lr_scale=float(args.head_bias_lr_scale),
            head_bias_wd=float(args.head_bias_wd),
        )
        pad_summary = opt.padding_summary()
        if args.compile and device.type == "cuda":
            opt.warmup_compiled_helpers()

        use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
        mtp_cap = min(int(args.mtp_cap), max_local_toks)
        if use_mtp:
            mtp_mod = ToolCallMTPAdapter(int(args.hidden), eps=mcfg["eps"]).to(device)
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
                chunk=mtp_cap, vocab=ctok.vocab_size, hidden=int(args.hidden), device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
        else:
            mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
            mtp_params = []

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=int(args.hidden), device=device, world=world,
            surf_rows=model.head_surface_rows,
        )
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]

        base_scale = (512.0 / float(args.hidden)) ** 0.5 * float(args.lr_mult)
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
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None,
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
                    w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap, N_loc - 2)
                    w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                    w3_sum = w3_sel.sum()

            w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
            if use_ddp and world > 1:
                if is_gloo:
                    dist.all_reduce(w_stats, op=dist.ReduceOp.SUM)
                    w_stats.mul_(1.0 / float(world))
                    w_work = None
                else:
                    w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True)
            else:
                w_work = None

            opt.zero_grads()
            if mtp_flat_buf is not None:
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv
            head_works.clear()

            h = model.hidden(ids, cu, mx)
            if args.head_drop > 0.0 and model.training:
                h = F.dropout(h, p=float(args.head_drop), training=True)
            if do_prof:
                ev1.record()

            b_eff = model.effective_bias()
            loss_main = CK.FusedDenseBF16CE.apply(
                h, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True, b_eff,
            )

            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                b_det = b_eff.detach() if b_eff is not None else None
                emb_src = (
                    LEX.compose_vocab(model.embed.weight.detach(), model.surface_rows)
                    if model.surface_rows is not None
                    else model.embed.weight.detach()
                ).to(h.dtype)
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    e1_2 = emb_src.index_select(0, tgt.index_select(0, idx2))
                    z2 = mtp_mod.head2(h2_in, e1_2)
                    tgt2 = tgt.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, b_det,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    h3_in = h.index_select(0, idx3)
                    e1_3 = emb_src.index_select(0, tgt.index_select(0, idx3))
                    e2_3 = emb_src.index_select(0, tgt.index_select(0, idx3 + 1))
                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                    tgt3 = tgt.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, b_det,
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
                if is_gloo:
                    dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.SUM)
                    mtp_flat_buf.mul_(1.0 / float(world))
                else:
                    mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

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
                    f"[prof_cuda_events {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                    f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                    f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                    flush=True,
                )
            return loss_main, st

        # 7. Unclocked warmup across distinct `N_loc` shapes BEFORE `clock.init()` (zero recompiles inside clock)
        init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        seen_nloc = set()
        for s_i, (T_s, B_s, _) in enumerate(stages):
            nloc_s = (B_s // world) * T_s
            if device.type != "cuda" and s_i > 0:
                break
            if nloc_s in seen_nloc:
                continue
            seen_nloc.add(nloc_s)
            warm_loader = StageLoader(
                toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            )
            b_warm = warm_loader.next(device)
            run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=0.05)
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

        # Start asynchronous `/data/train/extra` window stream if subsets were discovered
        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac = stages[0]
        if bool(args.use_extra) and extra_disc_info is not None and extra_disc_info.get("weights"):
            extra_stream = ES.ExtraWindowStream(
                train_dir, ctok, tagger,
                rank=rank, world=world, seed=args.seed,
                subsets="auto", discovered_info=extra_disc_info,
                exclude_repos_canon=excl_extra_canon,
                max_queue=16 if smoke_mode else 40,
                target_T=cur_T,
                n_workers=1 if smoke_mode else max(1, int(args.extra_workers)),
            )
            if extra_stream.start():
                extra_stream.set_prob(float(args.extra_p_stage1) if len(stages) >= 2 else float(args.extra_p_stage2))
            else:
                extra_stream = None

        base_bt = float(max(1, cur_T * cur_B))
        cur_batch_mult = 1.0
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            extra_stream=extra_stream,
        )
        first_batch = loader.next(device)

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        # 8. Initialize wall-clock budget controller
        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        reserve_s = 0.0 if smoke_mode else float(args.post_reserve_s)
        if args.target_train_wall > 0.0:
            wall_so_far = time.perf_counter() - t_wall0
            tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(tw_t, src=0)
            wall_so_far = float(tw_t.item())
            m_budget_s = min(
                max(20.0, raw_budget_s - reserve_s),
                max(20.0, float(args.target_train_wall) - wall_so_far - reserve_s),
            )
        else:
            m_budget_s = max(20.0, raw_budget_s - reserve_s)

        if rank == 0:
            n_params = sum(p.numel() for p in model.parameters())
            n_non_emb = sum(
                p.numel() for p in model.parameters()
                if p is not model.embed.weight and p is not model.lm_head.weight
            )
            n_mtp_p = sum(p.numel() for p in mtp_params)
            n_visits = int(args.layers) + max(0, int(args.loop_passes) - 1) * (int(args.loop_end) - int(args.loop_start))
            ext_subs = extra_stream.schedule_summary() if extra_stream is not None else "disabled"
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s retok={retok_stats.get('retok_s', 0.0):.1f}s "
                f"sys_macros={len(ctok.system_bodies)} src={retok_stats.get('source_mode', 'tokens_bin')} "
                f"Inkling2Mini L={args.layers}->{n_visits}v(p={args.loop_passes}) D={args.hidden} I={args.mlp_dim} H={args.heads}/{args.kv_heads}x{args.head_dim} "
                f"fourier={args.use_fourier_attn}({args.fourier_rel_near}/{args.fourier_rel_freqs}) lexmix={args.lexmix_mode} hydra={args.use_hydra_msconv} x0_mlp={args.x0_mlp_anchor} "
                f"dualsurf={args.use_dualsurf} head_prior={head_prior_stats} unckpt_max={args.unckpt_max_toks} "
                f"params={n_params/1e6:.2f}M(non_emb={n_non_emb/1e6:.2f}M,+mtp={n_mtp_p/1e6:.2f}M) "
                f"zero1_pad={pad_summary} extra_subs={ext_subs} train_budget={m_budget_s:.1f}s smem_ce={smem_ok} stages={stages}",
                flush=True,
            )

        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
        if rank == 0:
            ctrl_t[0] = float(clock.total())
        if use_ddp:
            dist.broadcast(ctrl_t, src=0)
        member_clock0 = float(ctrl_t.item())
        wall_t = torch.zeros(1, dtype=torch.float32, device=device)
        cap_hit = False

        step = 0
        stage_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        stage_log = []
        step_curve = []
        elapsed_s = 0.0
        avg_dt = 0.14
        last_sync_step = 0
        last_sync_tot = 0.0

        swa_k = max(0, int(args.swa_k))
        swa_milestones = (
            [float(args.swa_start) + (0.985 - float(args.swa_start)) * (i / max(1, swa_k - 1)) for i in range(swa_k)]
            if swa_k >= 2
            else ([float(args.swa_start)] if swa_k == 1 else [])
        )
        swa_next_i = 0
        pema_every = max(1, int(args.pema_every))
        extra_stopped = False

        val_curve_docs = (
            _filter_docs_with_args(
                val_doc_ids, cats_mmap, offs, T_final, max(1, T_final // 2), max_windows=1 if smoke_mode else 2
            )[: (4 if (smoke_mode or device.type != "cuda") else 24)]
            if val_doc_ids else []
        )
        if not val_curve_docs and val_doc_ids:
            val_curve_docs = list(val_doc_ids[: min(8, len(val_doc_ids))])
        curve_milestones = [0.25, 0.50, 0.75] if (not smoke_mode and bool(val_curve_docs) and device.type == "cuda") else []
        curve_next_i = 0
        val_curve = []

        # 9. Timed training loop
        while True:
            step += 1
            stage_steps += 1
            total_tokens += cur_B * cur_T
            batch_cur = first_batch if step == 1 else loader.next(device)
            if step == 1:
                first_batch = None

            clock.start()

            if args.max_steps > 0:
                t_frac_sched = step_clock_frac((step - 0.5) / float(max(1, args.max_steps)))
            else:
                est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / max(1.0, m_budget_s))

            if extra_stream is not None and not extra_stopped:
                if t_frac_sched >= float(args.stage2_end):
                    extra_stream.set_prob(0.0)
                elif cur_stage_idx == 0 and len(stages) >= 2:
                    extra_stream.set_prob(float(args.extra_p_stage1))
                else:
                    p_lin = max(
                        0.0,
                        float(args.extra_p_stage2)
                        * (1.0 - max(0.0, t_frac_sched - float(args.stage1_end)) / max(1e-6, float(args.stage2_end) - float(args.stage1_end))),
                    )
                    extra_stream.set_prob(p_lin)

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

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 20 else None
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
            )

            go = clock.stop()

            next_swa_frac = swa_milestones[swa_next_i] if swa_next_i < len(swa_milestones) else 2.0
            next_curve_frac = curve_milestones[curve_next_i] if curve_next_i < len(curve_milestones) else 2.0
            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (not go)
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (swa_next_i < len(swa_milestones) and t_frac_sched >= next_swa_frac - 0.015)
                or (curve_next_i < len(curve_milestones) and t_frac_sched >= next_curve_frac - 0.015)
                or (args.max_steps == 0 and elapsed_s >= max(0.0, m_budget_s - 20.0))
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

                if args.max_steps > 0 and args.step_wall_cap > 0 and not cap_hit:
                    if rank == 0:
                        wall_t[0] = time.perf_counter() - t_wall0
                    if use_ddp:
                        dist.broadcast(wall_t, src=0)
                    cap_hit = float(wall_t.item()) >= args.step_wall_cap
                    if cap_hit and rank == 0:
                        print(f"[warn] step_wall_cap {args.step_wall_cap:.0f}s hit at step {step}/{args.max_steps}", flush=True)

                t_sync_frac = step_clock_frac(step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))

                if extra_stream is not None and not extra_stopped and t_sync_frac >= float(args.stage2_end) + 0.01:
                    extra_stream.set_prob(0.0)
                    extra_stream.stop()
                    extra_stopped = True

                # Zero-collective ZeRO-1 Re-Origined Karras PEMA (`gamma=1.94`) + uniform SWA updates
                if t_sync_frac >= float(args.pema_start) and (step % pema_every == 0 or not go):
                    opt.pema_update(t_cur=t_sync_frac, gamma=float(args.pema_gamma))
                if swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]:
                    opt.swa_update()
                    while swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]:
                        swa_next_i += 1

                if curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i] and val_curve_docs:
                    t_ev0 = time.perf_counter()
                    opt.sync_fp32_to_model()
                    model.eval()
                    vbpb_c = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_curve_docs,
                        fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                        max_windows=2,
                    )
                    model.train()
                    if opt._param_copy_dsts:
                        torch._foreach_copy_(opt._param_copy_dsts, opt._param_copy_srcs)
                    pt = {
                        "frac": round(float(t_sync_frac), 3),
                        "step": int(step),
                        "tokens_b": round(total_tokens / 1e9, 4),
                        "clock_s": round(elapsed_s, 1),
                        "val_bpb": round(vbpb_c, 6),
                        "eval_s": round(time.perf_counter() - t_ev0, 2),
                    }
                    val_curve.append(pt)
                    if rank == 0:
                        print(f"[curve] {pt}", flush=True)
                    while curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i]:
                        curve_next_i += 1
            else:
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

            if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = max(0.0, float(clock.total()) - member_clock0)
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                ext_tag = f" {extra_stream.stats_str()}" if extra_stream is not None else ""
                step_curve.append({
                    "step": int(step),
                    "tokens_b": round(total_tokens / 1e9, 4),
                    "clock_s": round(tot_r0, 2),
                    "loss": round(float(loss.item()), 5),
                    "args_nll": round(args_nll, 5),
                })
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}Kx{cur_B}) "
                    f"toks={total_tokens/1e9:.3f}B t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f}){ext_tag}",
                    flush=True,
                )

            stop_wall = (args.max_steps == 0 and elapsed_s >= m_budget_s)
            if not go or stop_wall or cap_hit or (args.max_steps > 0 and step >= args.max_steps):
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

            t_frac_next = step_clock_frac(step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if args.max_steps == 0 and not near_boundary:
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
                    if extra_stream is not None and not extra_stopped:
                        extra_stream.set_target_T(cur_T)
                        extra_stream.set_prob(float(args.extra_p_stage2))
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                        extra_stream=extra_stream,
                    )
                    if rank == 0:
                        print(
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                            f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                            flush=True,
                        )

        # 10. Cleanly stop background workers + include final iterate in PEMA/SWA + gather live FP32 master weights
        loader.stop()
        loader = None
        extra_sched_str = extra_stream.schedule_summary() if extra_stream is not None else "disabled"
        extra_final_stats = extra_stream.stats_str() if extra_stream is not None else "disabled"
        if extra_stream is not None:
            extra_stream.stop()
            extra_stream = None
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train_done = max(0.0, float(clock.total()) - member_clock0) if rank == 0 else elapsed_s

        if opt.pema_count >= 1:
            opt.pema_update(t_cur=1.0, gamma=float(args.pema_gamma))
        if opt.swa_count >= 1:
            opt.swa_update()

        del ce_ws
        if mtp_ws is not None:
            del mtp_ws
        if mtp_mod is not None:
            del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask
        if device.type == "cuda":
            torch.cuda.empty_cache()

        model.eval()
        opt.sync_fp32_to_model()
        live_adam_backup = [p.detach().clone() for p in opt.adam_params]

        # 11. Sharded 8-rank post-clock selection over `{live, pema_0.75, pema_1.00, swa_1.00} x INV_TAU_GRID`
        cnt_t = torch.tensor([opt.pema_count, opt.swa_count], dtype=torch.int64, device=device)
        if use_ddp and world > 1:
            dist.all_reduce(cnt_t, op=dist.ReduceOp.MIN)
        pema_cnt_min = int(cnt_t[0].item())
        swa_cnt_min = int(cnt_t[1].item())

        tau_grid = INV_TAU_GRID if (bool(args.inv_tau_cal) and not smoke_mode and len(val_curve_docs) >= 8) else (1.00,)
        idx_tau_1 = tau_grid.index(1.00)

        swa_info = {
            "enabled": False,
            "winner": "live",
            "pema_snaps": pema_cnt_min,
            "swa_snaps": swa_cnt_min,
            "inv_tau_fold": 1.0,
        }
        inv_tau_fold = 1.0
        if val_curve_docs:
            max_w_ev = 1 if (smoke_mode or device.type != "cuda") else 2
            cands = [("live", None, 0.0)]
            if pema_cnt_min >= 2:
                cands.append(("pema_0.75", "pema", 0.75))
                cands.append(("pema_1.00", "pema", 1.00))
            if swa_cnt_min >= 2:
                cands.append(("swa_1.00", "swa", 1.00))

            cand_grids = {}
            for c_name, c_mode, c_alpha in cands:
                if c_mode is None:
                    opt.restore_live_model(live_adam_backup)
                else:
                    opt.sync_avg_to_model(c_mode, c_alpha, live_adam_backup)
                cand_grids[c_name] = eval_static_val_bpb_grid(
                    model, ctok, toks, cats_mmap, offs, val_curve_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    inv_taus=tau_grid, max_windows=max_w_ev,
                )

            bpb_live_1 = cand_grids["live"][idx_tau_1]
            best_cand = ("live", None, 0.0)
            best_bpb_1 = bpb_live_1
            for c_name, c_mode, c_alpha in cands[1:]:
                bpb_c_1 = cand_grids[c_name][idx_tau_1]
                if bpb_c_1 < best_bpb_1 - 1e-4 and bpb_c_1 < bpb_live_1 - 1e-4:
                    best_cand = (c_name, c_mode, c_alpha)
                    best_bpb_1 = bpb_c_1

            winner_name, winner_mode, winner_alpha = best_cand
            if winner_mode is None:
                opt.restore_live_model(live_adam_backup)
            else:
                opt.sync_avg_to_model(winner_mode, winner_alpha, live_adam_backup)

            win_grid = cand_grids[winner_name]
            best_tau_i = int(np.argmin(np.asarray(win_grid, dtype=np.float64)))
            best_inv_tau = float(tau_grid[best_tau_i])
            best_bpb_cal = float(win_grid[best_tau_i])
            if best_bpb_1 - best_bpb_cal > 2e-4:
                inv_tau_fold = 1.0 + 0.75 * (best_inv_tau - 1.0)
            else:
                inv_tau_fold = 1.0
                best_bpb_cal = best_bpb_1

            # Broadcast rank-0 scalar choice as defense-in-depth against any float rounding skew
            cal_sync = [winner_name, float(inv_tau_fold), float(best_bpb_cal)]
            if use_ddp and world > 1:
                dist.broadcast_object_list(cal_sync, src=0)
            winner_name, inv_tau_fold, best_bpb_cal = cal_sync[0], float(cal_sync[1]), float(cal_sync[2])

            swa_info = {
                "enabled": (winner_name != "live") or (abs(inv_tau_fold - 1.0) > 1e-6),
                "winner": winner_name,
                "pema_snaps": pema_cnt_min,
                "swa_snaps": swa_cnt_min,
                "bpb_at_1.0": {k: round(v[idx_tau_1], 6) for k, v in cand_grids.items()},
                "best_inv_tau_raw": round(best_inv_tau, 4),
                "inv_tau_fold": round(inv_tau_fold, 5),
                "bpb_calibrated": round(best_bpb_cal, 6),
                "gain_total": round(bpb_live_1 - best_bpb_cal, 6),
            }
            if rank == 0:
                print(f"[post_cal] {swa_info}", flush=True)
            val_curve.append({
                "frac": 1.0,
                "step": int(step),
                "tokens_b": round(total_tokens / 1e9, 4),
                "clock_s": round(t_train_done, 1),
                "val_bpb": round(best_bpb_cal, 6),
                "winner": winner_name,
                "inv_tau": round(inv_tau_fold, 5),
            })

        opt.swa_free()
        del opt, live_adam_backup

        # 12. Exact algebraic save-time folding:
        #     (a) DualSurface -> `embed.weight` & `lm_head.weight`
        #     (b) non-persistent `head_prior` -> `lm_head.bias`
        #     (c) shrunk `inv_tau_fold` -> BOTH `lm_head.weight` & `lm_head.bias`
        with torch.no_grad():
            if model.surface_rows is not None:
                LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
                model.surface_rows = None
            if model.head_surface_rows is not None:
                LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
                model.head_surface_rows = None
            mcfg["use_dualsurf"] = False

            if getattr(model, "head_prior", None) is not None and model.lm_head.bias is not None:
                model.lm_head.bias.data.add_(
                    model.head_prior.to(device=model.lm_head.bias.device, dtype=model.lm_head.bias.dtype)
                )
                model.set_head_prior(None)

            if abs(inv_tau_fold - 1.0) > 1e-6:
                model.lm_head.weight.data.mul_(float(inv_tau_fold))
                if model.lm_head.bias is not None:
                    model.lm_head.bias.data.mul_(float(inv_tau_fold))

        # 13. Barrier + destroy_process_group across all 8 ranks BEFORE rank-0 checkpoint save & `/tmp` cleanup
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            cfg_out = {
                "model": mcfg,
                "tokenizer_path": tok_src_path,
                "train_summary": {
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "clock_s": round(t_train_done, 3),
                    "steps": int(step),
                    "total_tokens": int(total_tokens),
                    "mean_step_s": round(mean_step_s, 5),
                    "tokens_per_s": int(round(overall_tok_s)),
                    "tok_fit_s": round(t_tok_fit, 2),
                    "retok_s": round(float(retok_stats.get("retok_s", 0.0)), 2),
                    "sys_macros": int(len(ctok.system_bodies)),
                    "source_mode": str(retok_stats.get("source_mode", "tokens_bin")),
                    "meta_s": round(meta_s, 2),
                    "triton_attn": bool(M._HAS_TRITON),
                    "smem_ce": bool(smem_ok),
                    "zero1_padding": pad_summary,
                    "head_prior": head_prior_stats,
                    "extra_stream": extra_sched_str,
                    "extra_stats": extra_final_stats,
                    "conj_stats": conj_stats,
                    "selection": sel_stats,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                    "stages": stage_log,
                    "post_cal": swa_info,
                    "val_curve": val_curve,
                    "step_curve": step_curve,
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] Inkling2Mini steps={step} total_toks={total_tokens/1e9:.3f}B "
                f"clock={t_train_done:.1f}s wall={time.perf_counter()-t_wall0:.1f}s post_cal={swa_info}",
                flush=True,
            )
    finally:
        if meta_scanner is not None:
            meta_scanner.close()
        if loader is not None:
            loader.stop()
        if extra_stream is not None:
            extra_stream.stop()
        _cleanup_retok_dir(retok_tmp_dir, rank, keep_cached=keep_cached_dir)
        shutil.rmtree(_jit_root, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()
