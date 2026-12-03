"""Group A (`sr-52/inkling2-d3kernels-eq3349`): Scaled Full-Width Inkling 2 Mini (`D=1024`, 12L -> 24 visits) Static Trunk Trainer.

Equal-step (`3,349` steps, `1.038B` tokens) exact-equivalence H100 kernel + fast-setup port onto `sr-69/exp05` (`0.14905`):
  - Lossless `IsoHomoCopyTikTok` (`V=32,768`) fitted from scratch on `--data/train` ONLY + `PackedBytes` + `AtomicThinkMixin`
  - Pre-tagged 9-Category Role + Escape/Gutter-Canonicalized Copy/Synthesis Weights + `FusedDenseBF16CE`
  - Training-only `ToolCallMTPAdapter` (`k=2, 3`, annealed to 0 at 70% budget -> zero inference overhead)
  - Within-Repo PPS + Golden-Ratio Cross-Epoch Resampler + Constant-`N_loc` Eval-Aligned Serpentine FFD (`16Kx16 -> 32Kx8 -> 32Kx16`)
  - 8x ZeRO-1 `ShardedInklingMuonH` (Canonical-Bucket PolarExpress True-Axis NorMuonH + Sharded `lm_head` AdamH)
  - Group D H100 kernels: `inkling_attn_fused` (`1.44x`), `inkling_attnres` (`1.156x`), `inkling_sconv` (`3.68x` `_full_attn_pre`)
  - Zero external lookup bonuses or test-time-adaptation modules (`ASSIGNMENTS.md` Rule 1).
"""
import os
import tempfile

# Per-process, per-rank isolated /tmp JIT caches + TMPDIR (avoid overlayfs EPERM in Inductor cpp_builder)
if not os.environ.get("_NANOTB_JIT_INIT"):
    _local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
    _jit_root = f"/tmp/nanotb_jit_{os.getpid()}_r{_local_rank_env}"
    for _sub in ("tmp", "triton", "inductor", "torch_ext"):
        os.makedirs(f"{_jit_root}/{_sub}", mode=0o755, exist_ok=True)
    os.environ["TMPDIR"] = f"{_jit_root}/tmp"
    tempfile.tempdir = f"{_jit_root}/tmp"
    os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["_NANOTB_JIT_INIT"] = "1"

import argparse
import collections
from datetime import timedelta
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
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import inkling_cuda_kernels as CK
import extra_curated as EC
import lexical as LEX
import inkling_model as M
import inkling_optim as OZ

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


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=1.00)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    # Scaled Full-Width Inkling 2 Mini (`D=1024`, 1-pass default per 15:40 UTC directive)
    ap.add_argument("--layers", type=int, default=18)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=2560)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--sconv_kernel", type=int, default=4)
    ap.add_argument("--loop_passes", type=int, default=1)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=9)
    ap.add_argument("--attn_res_block", type=int, default=3)
    ap.add_argument("--ar_reset_boundary", type=int, default=1)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--split_checkpoint_loop", type=int, default=0)
    ap.add_argument("--ckpt_every", type=int, default=1)
    # NextTransformer Hydra / AttnRes-Canon / Smear / Logit-Softcap toggles
    ap.add_argument("--use_smear", type=int, default=0)
    ap.add_argument("--use_sublayer_scale", type=int, default=0)
    ap.add_argument("--attn_out_scale_init", type=float, default=1.0)
    ap.add_argument("--mlp_out_scale_init", type=float, default=1.0)
    ap.add_argument("--mlp_down_radius", type=float, default=1.0)
    ap.add_argument("--use_canon_q", type=int, default=0)
    ap.add_argument("--use_canon_mlp", type=int, default=0)
    ap.add_argument("--ngram_mem", type=int, default=0)
    ap.add_argument("--ngram_orders", type=str, default="2,3")
    ap.add_argument("--ngram_heads", type=int, default=2)
    ap.add_argument("--ngram_rows", type=int, default=32768)
    ap.add_argument("--ngram_dim", type=int, default=128)
    ap.add_argument("--ngram_inject", type=str, default="source", choices=("source", "embed"))
    ap.add_argument("--ngram_init_std", type=float, default=0.02)
    ap.add_argument("--ngram_prime_offset", type=int, default=0)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--lexmix_mode", type=str, default="none", choices=("none", "boundary8", "full", "all"))
    ap.add_argument("--lexmix_gate_dim", type=int, default=32)
    ap.add_argument("--lexmix_gate_bias", type=float, default=-1.5)
    ap.add_argument("--logit_softcap", type=str, default="none", choices=("none", "tanh30", "asym23"))
    # Constant-N_loc Progressive Schedule + Clock-WSD + MomCooldown (`[C][60m]` flagship defaults)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=1)
    ap.add_argument("--stage3_grad_accum", type=int, default=2)
    ap.add_argument("--stage1_end", type=float, default=0.16)
    ap.add_argument("--stage2_end", type=float, default=0.72)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.22)  # decay FRACTION (0.22 -> 78% peak LR plateau, 22% linear cooldown)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD + Orphan Copy Damping
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--win_mode", type=str, default="qmc_prop", choices=("qmc_prop", "argdense", "uniform"))
    ap.add_argument("--qmc_gamma", type=float, default=2.0)
    ap.add_argument("--qmc_alpha", type=float, default=0.02)
    ap.add_argument("--argdense_k", type=int, default=3)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--repo_norm_q", type=int, default=0)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`) + SystemBodyMacro
    ap.add_argument("--sys_macro", type=int, default=1)
    ap.add_argument("--extra_sys_macro", type=int, default=1)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # 9-Category + Orphan-Copy Weights + HomoConj-CE + Sync-Free TF-MTP-{2,3}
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
    ap.add_argument("--anneal_start", type=float, default=0.62)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--ctx_homo_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--synth_mtp", type=int, default=1)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_flat_end", type=float, default=0.78)
    ap.add_argument("--mtp_end", type=float, default=0.94)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # SMEM CE + Bilateral DualSurface + RowEq-AdamH + AdamC + Power-EMA + Sphere-SWA + Extra Curated + Temp Fold
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--use_head_bias", type=int, default=0)
    ap.add_argument("--head_bias_mass", type=float, default=8.0)
    ap.add_argument("--args_bias_repo_balance", type=int, default=1)
    ap.add_argument("--z_loss", type=float, default=0.0)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--zero_non_owner", type=int, default=1)
    ap.add_argument("--row_eq_beta", type=float, default=0.15)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--emb_wd", type=float, default=0.005)
    ap.add_argument("--wd_emb_anneal", type=int, default=2)
    ap.add_argument("--ema_enable", type=int, default=1)
    ap.add_argument("--ema_start", type=float, default=0.84)
    ap.add_argument("--ema_decay", type=float, default=0.985)
    ap.add_argument("--ema_swa", type=int, default=1)
    ap.add_argument("--ema_sphere", type=int, default=1)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=6.94)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--eval_curve", type=int, default=0)
    ap.add_argument("--cal_head_temp", type=int, default=1)
    ap.add_argument("--extra_curated", type=int, default=1)
    ap.add_argument("--keep_extra_cache", type=int, default=0)
    ap.add_argument("--extra_max_toks", type=int, default=2200000000)
    ap.add_argument("--extra_s2_f_base", type=float, default=0.45)
    ap.add_argument("--extra_s2_f_t0", type=float, default=0.33)
    ap.add_argument("--extra_s2_f_t1", type=float, default=0.22)
    ap.add_argument("--extra_s3_f_base", type=float, default=1.0)
    ap.add_argument("--extra_s3_f_t0", type=float, default=0.0)
    ap.add_argument("--extra_s3_f_t1", type=float, default=0.0)
    ap.add_argument("--holdout_docs", type=int, default=64)
    ap.add_argument("--holdout_seed", type=int, default=-1)
    ap.add_argument("--post_reserve_s", type=float, default=20.0)
    ap.add_argument("--target_train_wall", type=float, default=3465.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--step_wall_cap", type=float, default=8400.0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--preflight", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--keep_ddp_alive", type=int, default=0)
    ap.add_argument("--load_tok_path", type=str, default="")
    ap.add_argument("--weights_file", type=str, default="model.pt")
    ap.add_argument("--cfg_file", type=str, default="config.json")
    ap.add_argument("--save_cal_dir", type=str, default="")
    ap.add_argument("--save_holdout_path", type=str, default="")
    ap.add_argument("--save_retok_manifest", type=str, default="")
    ap.add_argument("--load_holdout_path", type=str, default="")
    ap.add_argument("--load_retok_manifest", type=str, default="")
    args = ap.parse_args(argv)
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

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 90.0):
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
        from source_bytes import PackedBytes
        self._packed = PackedBytes(pb)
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
        return self._packed.text(toks[lo:hi]), has_bos, has_eos


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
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
    slice_toks: int = 4096,
    max_mb: float = 48.0,
    tc_frac: float = 0.10,
    sys_macro: bool = True,
    extra_root: str = "",
) -> M.CopyTikTok:
    """Fits a lossless IsoHomoCopy-Aligned byte-level BPE tokenizer strictly on `--data/train`."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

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

    bodies = []
    if sys_macro and src_dec.eot_id is not None:
        counts = collections.Counter()
        for idx in cand_idxs[:128]:
            lo_s, hi_s = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[lo_s:min(hi_s, lo_s + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, lo_s, lo_s + int(ends[0]))
                if pref.startswith(M.SYSTEM_HEADER):
                    body = pref[len(M.SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        counts[body] += 1
        if extra_root and os.path.isdir(extra_root):
            import gzip as _gzip
            for _sub in ("b4", "b3", "a", "c8", "c12"):
                _p = os.path.join(extra_root, _sub, "sessions.jsonl.gz")
                if not os.path.isfile(_p):
                    continue
                try:
                    with _gzip.open(_p, "rt", encoding="utf-8", errors="ignore") as _fg:
                        for _li in range(16):
                            _ln = _fg.readline()
                            if not _ln:
                                break
                            _t = str(json.loads(_ln).get("text") or "")
                            if _t.startswith("<|begin_of_text|>"):
                                _t = _t[17:]
                            _e0 = _t.find("<|eot_id|>")
                            if 0 < _e0 < 36864:
                                _pref = _t[:_e0]
                                if _pref.startswith(M.SYSTEM_HEADER):
                                    _body = _pref[len(M.SYSTEM_HEADER):]
                                    if 128 <= len(_body) <= 32768 and all(st not in _body for st in specials):
                                        counts[_body] += 1
                except Exception:
                    pass
        bodies = [body for body, n in counts.most_common(4) if n >= 4]

    chunks = []
    for s in texts:
        sc = s
        for body in bodies:
            if body in sc:
                sc = sc.replace(body, "\n")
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
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
        system_bodies=system_bodies,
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
    # Host safety rule (`02:05 UTC`): never place multi-GB memmaps on RAM-backed tmpfs; use GPFS `/tmp` (`>30 TB`).
    need = int(est_bytes * 2.6) + (4 << 30)
    for base in (tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


def _cleanup_retok_dir(tmp_dir, rank: int):
    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)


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
            import traceback
            traceback.print_exc()
            meta = [None, 0, 0.0, f"{type(_rt_exc).__name__}:{_rt_exc}"]
    else:
        meta = [None, 0, 0.0, None]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[3] is not None or meta[0] is None:
        raise RuntimeError(f"retokenize_corpus_parallel rank-0 setup failed: {meta[3]}")
    tmp_dir, n_use, cal_mb_s = meta[0], int(meta[1]), float(meta[2])

    doc_indices = (
        np.linspace(0, n_total - 1, n_use, dtype=np.int64)
        if n_use < n_total
        else np.arange(n_total, dtype=np.int64)
    )
    if rank == 0:
        np.save(os.path.join(tmp_dir, "doc_indices.npy"), doc_indices)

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
from atomic_tagger import AtomicThinkMixin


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


def pretag_corpus_parallel(
    toks: np.ndarray,
    offs: np.ndarray,
    tagger: ToolArgsTokenTagger,
    eos_id: int,
    tmp_dir: str,
    rank: int,
    world: int,
    use_ddp: bool,
    cats_name: str = "merged_cats.u8",
):
    t0 = time.perf_counter()
    total_toks = int(len(toks))
    n_docs = len(offs)
    cats_path = os.path.join(tmp_dir, cats_name)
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
    n = len(offs)
    if k_holdout <= 0 or n < 8:
        return []
    if n < max(96, k_holdout * 8):
        k_holdout = min(k_holdout, max(2, n // 5))
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(64 if n < 96 else 512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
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


def build_arg_block_csum(cats_arr, blk: int = 256) -> np.ndarray:
    """O(1) block prefix sum of `<tool_args>` tokens (`cat in {6, 7}`) across memmap or DualCorpusView."""
    n = int(len(cats_arr))
    blk = max(1, int(blk))
    n_blks = (n + blk - 1) // blk
    csum = np.zeros(n_blks + 1, dtype=np.int32)
    if n <= 0:
        return csum
    chunk_blks = 65536  # 16M tokens per chunk (<32 MB temp RAM)
    chunk_toks = chunk_blks * blk
    acc = 0
    b_pos = 0
    for lo in range(0, n, chunk_toks):
        hi = min(n, lo + chunk_toks)
        sl = np.asarray(cats_arr[lo:hi], dtype=np.uint8)
        is_arg = (sl == 6) | (sl == 7)
        rem = len(is_arg) % blk
        if rem:
            is_arg = np.pad(is_arg, (0, blk - rem), constant_values=False)
        bc = is_arg.reshape(-1, blk).sum(axis=1, dtype=np.int32)
        c_bc = np.cumsum(bc, dtype=np.int32) + acc
        nb = len(bc)
        csum[b_pos + 1 : b_pos + 1 + nb] = c_bc
        acc = int(c_bc[-1])
        b_pos += nb
    return csum


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    arg_csum: np.ndarray = None,
    arg_blk: int = 256,
    argdense_k: int = 1,
    win_mode: str = "qmc_prop",
    qmc_gamma: float = 2.0,
    qmc_alpha: float = 0.02,
):
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    use_qmc = (str(win_mode) == "qmc_prop") and (arg_csum is not None)
    k_arg = int(argdense_k) if ((not use_qmc) and str(win_mode) == "argdense" and arg_csum is not None and int(argdense_k) > 1) else 1
    n_cs = (len(arg_csum) - 1) if arg_csum is not None else 0
    g_pow = float(qmc_gamma)
    a_flr = float(qmc_alpha)
    PHI_INV = 0.6180339887498949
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
            if n_win <= 1:
                w = 0
            elif use_qmc:
                # Golden-Ratio QMC Power-Proportional `<tool_args>` sampling over all n_win windows
                # (eliminates argdense_k=3 single-window collapse on n_win in {2,3}; raises both arg density & unique coverage)
                pow_sum = 0.0
                pow_list = [0.0] * n_win
                for cw in range(n_win):
                    if cw == 0:
                        c_lo, c_hi, c_sf = slo, slo + T, 0
                    elif cw == n_win - 1:
                        c_lo, c_hi, c_sf = shi - T, shi, warm
                    else:
                        c_lo = slo + cw * S
                        c_hi = c_lo + T
                        c_sf = warm
                    b0 = (c_lo + c_sf) // arg_blk
                    if b0 > n_cs:
                        b0 = n_cs
                    b1 = c_hi // arg_blk
                    if b1 > n_cs:
                        b1 = n_cs
                    cnt = int(arg_csum[b1]) - int(arg_csum[b0])
                    if cnt > 0:
                        pc = float(cnt * cnt) if g_pow == 2.0 else (float(cnt) if g_pow == 1.0 else (float(cnt) ** g_pow))
                    else:
                        pc = 0.0
                    pow_list[cw] = pc
                    pow_sum += pc
                floor_w = a_flr * ((pow_sum / n_win) if pow_sum > 0.0 else 1.0)
                if floor_w <= 0.0:
                    floor_w = 1e-6
                tot_w = pow_sum + n_win * floor_w
                u = ((hv / 2147483648.0) + float(epoch) * PHI_INV) % 1.0
                target = u * tot_w
                acc = 0.0
                w = n_win - 1
                for cw in range(n_win):
                    acc += pow_list[cw] + floor_w
                    if acc >= target:
                        w = cw
                        break
            elif k_arg <= 1:
                w = (int(epoch) + hv) % n_win
            else:
                best_w = (int(epoch) + hv) % n_win
                best_cnt = -1
                h0 = (hv ^ ((int(epoch) * 0x9E3779B1) & 0x7FFFFFFF)) & 0x7FFFFFFF
                for j in range(k_arg):
                    hj = ((h0 + j * 0x517CC1B7) * 0x27D4EB2D) & 0x7FFFFFFF
                    cw = (hj ^ (hj >> 15)) % n_win
                    if cw == 0:
                        c_lo, c_hi, c_sf = slo, slo + T, 0
                    elif cw == n_win - 1:
                        c_lo, c_hi, c_sf = shi - T, shi, warm
                    else:
                        c_lo = slo + cw * S
                        c_hi = c_lo + T
                        c_sf = warm
                    b0 = min(n_cs, (c_lo + c_sf) // arg_blk)
                    b1 = min(n_cs, c_hi // arg_blk)
                    cnt = int(arg_csum[b1]) - int(arg_csum[b0])
                    if cnt > best_cnt:
                        best_cnt = cnt
                        best_w = cw
                w = best_w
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
    arg_csum: np.ndarray = None,
    arg_blk: int = 256,
    argdense_k: int = 1,
    win_mode: str = "qmc_prop",
    qmc_gamma: float = 2.0,
    qmc_alpha: float = 0.02,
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
                arg_csum=arg_csum, arg_blk=arg_blk, argdense_k=argdense_k,
                win_mode=win_mode, qmc_gamma=qmc_gamma, qmc_alpha=qmc_alpha,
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
                        arg_csum=arg_csum, arg_blk=arg_blk, argdense_k=argdense_k,
                        win_mode=win_mode, qmc_gamma=qmc_gamma, qmc_alpha=qmc_alpha,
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
    orphan_damp: bool = True,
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
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` (cleanly stopped & joined before exit)."""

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


# sr-69: step mode reproduces the clock-fraction schedule of the GAU control auto/153 (sr-30/exp01-abl-noptr-900s) step
# by step. That run's stage switches at clock fractions 0.20 / 0.70 fell at ~24.5% / ~81.8% of its steps (sr-30 #4d468e5:
# S1 822, S2 1920, S3 612 steps; S3 steps hold 2x the tokens). Mapping step fractions through these knots puts every
# clock-fraction knob (stages, WSD, anneal, MTP fade, SWA) on the same step as in the control.
CONTROL_STEP_KNOTS = ((0.0, 0.0), (822 / 3354, 0.20), (2742 / 3354, 0.70), (1.0, 1.0))


def step_clock_frac(s_frac: float) -> float:
    s_frac = min(1.0, max(0.0, s_frac))
    for (s0, c0), (s1, c1) in zip(CONTROL_STEP_KNOTS, CONTROL_STEP_KNOTS[1:]):
        if s_frac <= s1:
            return c0 + (c1 - c0) * (s_frac - s0) / (s1 - s0)
    return 1.0


def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.22,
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


def _filter_docs_with_args(doc_ids, cats_mmap: np.ndarray, offs: np.ndarray, T_w: int, stride: int, max_windows: int = 2):
    kept = []
    for d in doc_ids:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        L = hi - lo
        if L < 8:
            continue
        lim = min(L, T_w + max(0, max_windows - 1) * stride)
        c = cats_mmap[lo:lo + lim]
        if int(np.sum((c == 6) | (c == 7))) >= 8:
            kept.append(int(d))
    return kept


def _softcap_mode_id(name: str) -> int:
    s = str(name or "none").lower()
    if s == "tanh30":
        return 1
    if s == "asym23":
        return 2
    return 0


def _apply_logit_softcap_f32(raw_f: torch.Tensor, mode_name: str, bias_f: torch.Tensor = None) -> torch.Tensor:
    s = str(mode_name or "none").lower()
    if s == "tanh30":
        z = 30.0 * torch.tanh(raw_f * (1.0 / 30.0))
    elif s == "asym23":
        z = 23.0 * torch.sigmoid((raw_f + 5.0) * (1.0 / 7.5))
    else:
        z = raw_f
    if bias_f is not None:
        z = z + bias_f
    return z


@torch.no_grad()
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
    """Evaluates unseen-repo `dev_bpb_tool_args` proxy at constant `fixed_N_loc` (zero `torch.compile` recompilations!)."""
    if not doc_ids_eval:
        return 0.0
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
    T_w = int(mdl.c["seq_len"])
    eval_len = max(T_w, int(fixed_N_loc))
    stride = max(1, T_w // 2)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)

    # KNOWN_FAILURES.md #2: build flat window list sorted longest-first and shard by WINDOW across DDP ranks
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
            if end >= L:
                break
            prev_end = end
            pos += stride
            w_cnt += 1
    all_windows.sort(key=lambda x: -x[0])
    local_windows = all_windows[rank::world]

    pad_np = np.empty(eval_len, dtype=np.int64)
    tot_nll = 0.0
    tot_bytes = 0
    dt_w = torch.bfloat16 if device.type == "cuda" else torch.float32
    W_eval = mdl.lm_head.weight.detach()
    if mdl.head_surface_rows is not None and mdl.head_surface_rows.numel() > 0:
        W_eval = LEX.compose_vocab(W_eval, mdl.head_surface_rows)
    W_bf16 = W_eval.to(dt_w)
    b_eval = mdl.head_bias.detach().float() if mdl.head_bias is not None else None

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
        logits_arg = _apply_logit_softcap_f32(
            F.linear(h_arg.to(dt_w), W_bf16).float(),
            str(mdl.c.get("logit_softcap", "none")),
            b_eval,
        )
        tot_nll += float(F.cross_entropy(logits_arg, tgt_t, reduction="sum").item())
        tot_bytes += int(pb_lens[tgt_np].sum())

    red_dev = device if (device.type == "cuda" or not use_ddp) else torch.device("cpu")
    t_vec = torch.tensor([tot_nll, float(tot_bytes)], dtype=torch.float64, device=red_dev)
    if use_ddp and world > 1:
        dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
    b_all = float(t_vec[1].item())
    return float(t_vec[0].item()) / (b_all * math.log(2.0)) if b_all > 0 else 99.0


@torch.no_grad()
def calibrate_head_temp_fast(
    mdl: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    doc_ids_cal,
    fixed_N_loc: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
) -> dict:
    """8-GPU distributed unseen-`/data/train` `lm_head` temperature `tau*` search (`1/tau*` folded into `lm_head.weight`)."""
    t0 = time.perf_counter()
    if not doc_ids_cal:
        return {"enabled": True, "applied": False, "reason": "no_cal_docs"}
    if str(mdl.c.get("logit_softcap", "none")).lower() != "none":
        return {"enabled": True, "applied": False, "reason": "logit_softcap_active"}
    mdl.eval()
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
    T_w = int(mdl.c["seq_len"])
    eval_len = max(T_w, int(fixed_N_loc))
    stride = max(1, T_w // 2)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    max_windows = 1 if smoke_mode else 2
    max_rows = 512 if smoke_mode else 8192

    all_windows = []
    for d in doc_ids_cal:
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
            if end >= L:
                break
            prev_end = end
            pos += stride
            w_cnt += 1
    all_windows.sort(key=lambda x: -x[0])
    local_windows = all_windows[rank::world]

    dt_w = torch.bfloat16 if device.type == "cuda" else torch.float32
    W_eval = mdl.lm_head.weight.detach()
    if mdl.head_surface_rows is not None and mdl.head_surface_rows.numel() > 0:
        W_eval = LEX.compose_vocab(W_eval, mdl.head_surface_rows)
    W_bf16 = W_eval.to(dt_w)
    b_eval = mdl.head_bias.detach().to(dt_w) if mdl.head_bias is not None else None

    pad_np = np.empty(eval_len, dtype=np.int64)
    z_parts, tgt_parts, bl_parts = [], [], []
    tot_rows = 0
    for w_len, a_lo, a_hi, arg_rel in local_windows:
        pad_np.fill(bos_id)
        pad_np[:w_len] = toks[a_lo:a_hi]
        _pad_tail_2048(pad_np, w_len, eval_len, eos_id)
        ids_1d = torch.from_numpy(pad_np).to(device=device, dtype=torch.long)
        cu, mx = M.doc_boundaries(ids_1d.view(1, eval_len), eos_id=eos_id)
        h = mdl.hidden(ids_1d, cu, mx)
        pred_idx = torch.from_numpy(arg_rel - 1).to(device=device, dtype=torch.long)
        tgt_np = np.asarray(toks[a_lo + arg_rel], dtype=np.int64)
        z_w = F.linear(h.index_select(0, pred_idx).to(dt_w), W_bf16)
        if b_eval is not None:
            z_w = z_w + b_eval
        z_parts.append(z_w.to(dt_w))
        tgt_parts.append(torch.from_numpy(tgt_np).to(device=device, dtype=torch.long))
        bl_parts.append(torch.from_numpy(pb_lens[tgt_np].astype(np.float64)).to(device=device))
        tot_rows += len(arg_rel)
        if tot_rows >= max_rows * 2:
            break

    tau_grid = (
        [0.96, 1.00, 1.06, 1.14, 1.24]
        if (smoke_mode and device.type != "cuda")
        else [0.92, 0.96, 1.00, 1.03, 1.06, 1.09, 1.12, 1.15, 1.18, 1.22, 1.26, 1.30, 1.35, 1.40]
    )
    n_t = len(tau_grid)
    red_dev = device if (device.type == "cuda" or not use_ddp) else torch.device("cpu")
    stats_vec = torch.zeros(2 + n_t, dtype=torch.float64, device=red_dev)

    if tot_rows > 0:
        Z = torch.cat(z_parts, dim=0)
        tgt = torch.cat(tgt_parts, dim=0)
        bl = torch.cat(bl_parts, dim=0)
        if Z.shape[0] > max_rows:
            s_idx = torch.linspace(0, Z.shape[0] - 1, steps=max_rows, device=device).round().long()
            Z = Z.index_select(0, s_idx)
            tgt = tgt.index_select(0, s_idx)
            bl = bl.index_select(0, s_idx)
        m_loc = int(Z.shape[0])
        stats_vec[0] = bl.sum().to(red_dev)
        stats_vec[1] = float(m_loc)
        chk = 2048
        for k_i, tau in enumerate(tau_grid):
            inv_t = 1.0 / float(tau)
            nll_sum = 0.0
            for s0 in range(0, m_loc, chk):
                s1 = min(m_loc, s0 + chk)
                lp = F.log_softmax(Z[s0:s1].float() * inv_t, dim=-1)
                nll_sum += float((-lp.gather(1, tgt[s0:s1, None])[:, 0]).double().sum().item())
            stats_vec[2 + k_i] = nll_sum
        del Z, tgt, bl

    if use_ddp and world > 1:
        dist.all_reduce(stats_vec, op=dist.ReduceOp.SUM)
    sv = stats_vec.cpu().numpy()
    tot_b = float(sv[0])
    all_rows = int(round(sv[1]))
    denom = max(1.0, tot_b * math.log(2.0))
    idx_1 = next((i for i, t in enumerate(tau_grid) if abs(t - 1.0) < 1e-6), 0)
    bpbs = [float(sv[2 + i]) / denom for i in range(n_t)]
    uncal_bpb = bpbs[idx_1]
    best_i = int(np.argmin(bpbs))
    best_tau = float(tau_grid[best_i])
    best_bpb = float(bpbs[best_i])
    applied = bool(tot_b > 0.0 and best_bpb < uncal_bpb - 1e-4 and abs(best_tau - 1.0) > 1e-6)
    if applied:
        mdl.lm_head.weight.data.mul_(1.0 / best_tau)
        if mdl.head_bias is not None:
            mdl.head_bias.data.mul_(1.0 / best_tau)
    eff_i = best_i if applied else idx_1
    info = {
        "enabled": True,
        "applied": applied,
        "best_tau": round(best_tau if applied else 1.0, 4),
        "grid_best_tau": round(best_tau, 4),
        "uncal_bpb": round(uncal_bpb, 6),
        "cal_bpb": round(bpbs[eff_i], 6),
        "delta_bpb": round(bpbs[eff_i] - uncal_bpb, 6),
        "rows": all_rows,
        "val_bytes": int(round(tot_b)),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[temp_cal] {info}", flush=True)
    return info


def _build_inkling_cfg(args, vocab_size: int, bos_id: int, eos_id: int, seq_len: int) -> dict:
    hd = int(args.head_dim)
    d_rel = int(args.d_rel)
    if int(args.ngram_mem) > 0:
        ngram_orders = tuple(int(x.strip()) for x in str(args.ngram_orders).split(",") if x.strip())
    else:
        ngram_orders = ()
    return dict(
        M.CONFIG,
        vocab=int(vocab_size),
        bos_id=int(bos_id),
        eos_id=int(eos_id),
        hidden=int(args.hidden),
        inter=int(args.mlp_dim),
        layers=int(args.layers),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=hd,
        seq_len=int(seq_len),
        sliding_window_size=int(args.sliding_window),
        d_rel=d_rel,
        rel_extent=int(args.rel_extent),
        fourier_rel_near=int(args.fourier_rel_near),
        fourier_rel_freqs=int(args.fourier_rel_freqs),
        qk_l2_clip_threshold=round(2.0 * math.sqrt(hd), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(d_rel), 6),
        sconv_kernel_size=int(args.sconv_kernel),
        loop_num_passes=int(args.loop_passes),
        loop_start=int(args.loop_start),
        loop_end=int(args.loop_end),
        n_layers_per_attn_res_block=int(args.attn_res_block),
        ar_reset_boundary=bool(int(args.ar_reset_boundary)),
        loop_gate_rank=int(args.loop_gate_rank),
        checkpoint_loop=bool(args.checkpoint_loop),
        split_checkpoint_loop=bool(args.split_checkpoint_loop),
        ckpt_every=int(args.ckpt_every),
        emb_drop=float(args.emb_drop),
        use_head_bias=bool(args.use_head_bias),
        use_smear=bool(args.use_smear),
        use_sublayer_scale=bool(args.use_sublayer_scale),
        attn_out_scale_init=float(args.attn_out_scale_init),
        mlp_out_scale_init=float(args.mlp_out_scale_init),
        mlp_down_radius=float(args.mlp_down_radius),
        use_canon_q=bool(args.use_canon_q),
        use_canon_mlp=bool(args.use_canon_mlp),
        ngram_orders=ngram_orders,
        ngram_heads=int(args.ngram_heads),
        ngram_rows=int(args.ngram_rows),
        ngram_dim=int(args.ngram_dim),
        ngram_inject=str(args.ngram_inject),
        ngram_init_std=float(args.ngram_init_std),
        ngram_prime_offset=int(args.ngram_prime_offset),
        full_attn_offset=int(args.full_attn_offset),
        lexmix_mode=str(args.lexmix_mode),
        lexmix_gate_dim=int(args.lexmix_gate_dim),
        lexmix_gate_bias=float(args.lexmix_gate_bias),
        logit_softcap=str(args.logit_softcap),
    )


def _build_norm_swa_state_dict(plain_swa_sd: dict, raw_final_sd: dict) -> dict:
    """Projects 2D non-embedding matrices of `plain_swa_sd` back onto their `raw_final_sd` Frobenius spheres."""
    out = {}
    for k, v_avg in plain_swa_sd.items():
        v_fin = raw_final_sd[k]
        if v_avg.ndim == 2 and k != "embed.weight":
            fin_norm = float(torch.linalg.matrix_norm(v_fin.float()).item())
            avg_norm = float(torch.linalg.matrix_norm(v_avg.float()).item())
            if avg_norm > 1e-12 and fin_norm > 0.0:
                out[k] = v_avg * (fin_norm / avg_norm)
            else:
                out[k] = v_avg.clone()
        else:
            out[k] = v_avg.clone()
    return out


def _fit_args_lse0_head_bias(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    holdout_set: set,
    vocab_size: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    mass_per_tok: float = 8.0,
    repo_ids: np.ndarray | None = None,
    repo_balance: bool = True,
):
    """Fit non-holdout `<tool_args>` (`cat in {6, 7}`) log-marginal prior (`logsumexp(b) == 0`) strictly on `/data/train`.

    When `repo_balance=True` and `repo_ids` is provided, weights each repo's token counts by `1 / sqrt(N_repo)`
    (`Sqrt-Repo-Balanced`, matching `nanotb/386`) so large mono-repos do not dominate the prior.
    """
    t0 = time.perf_counter()
    n_docs = len(offs)
    bounds = np.linspace(0, n_docs, world + 1, dtype=np.int64)
    d0, d1 = int(bounds[rank]), int(bounds[rank + 1])

    use_rb = bool(repo_balance and repo_ids is not None and len(repo_ids) == n_docs)
    max_rid = int(np.max(repo_ids)) if (use_rb and n_docs > 0) else -1
    if max_rid < 0:
        use_rb = False

    repo_w = None
    if use_rb:
        loc_repo_toks = np.zeros(max_rid + 1, dtype=np.float64)
        for di in range(d0, d1):
            if di in holdout_set:
                continue
            r = int(repo_ids[di])
            if r < 0:
                continue
            slo, shi = int(offs[di, 0]), int(offs[di, 1])
            if shi - slo < 2:
                continue
            tgt = np.asarray(toks[slo + 1 : shi], dtype=np.int64)
            c = np.asarray(cats_mmap[slo + 1 : shi], dtype=np.uint8)
            m = ((c == 6) | (c == 7)) & (tgt != eos_id) & (tgt < vocab_size)
            n_m = int(np.count_nonzero(m))
            if n_m > 0:
                loc_repo_toks[r] += float(n_m)
        rt_t = torch.from_numpy(loc_repo_toks).to(device=device, dtype=torch.float64)
        if use_ddp and world > 1:
            dist.all_reduce(rt_t, op=dist.ReduceOp.SUM)
        glob_rt = rt_t.cpu().numpy()
        repo_w = np.where(glob_rt > 0.0, 1.0 / np.sqrt(np.maximum(1.0, glob_rt)), 1.0)

    local_counts = np.zeros(vocab_size, dtype=np.float64)
    raw_arg_toks = 0
    n_fit_docs = 0
    for di in range(d0, d1):
        if di in holdout_set:
            continue
        slo, shi = int(offs[di, 0]), int(offs[di, 1])
        if shi - slo < 2:
            continue
        tgt = np.asarray(toks[slo + 1 : shi], dtype=np.int64)
        c = np.asarray(cats_mmap[slo + 1 : shi], dtype=np.uint8)
        m = ((c == 6) | (c == 7)) & (tgt != eos_id) & (tgt < vocab_size)
        if np.any(m):
            tm = tgt[m]
            n_m = int(tm.shape[0])
            raw_arg_toks += n_m
            bc = np.bincount(tm, minlength=vocab_size).astype(np.float64)
            if use_rb:
                r = int(repo_ids[di])
                w_d = float(repo_w[r]) if r >= 0 else (1.0 / math.sqrt(max(1.0, float(n_m))))
                local_counts += bc * w_d
            else:
                local_counts += bc
        n_fit_docs += 1
    cnt_t = torch.from_numpy(local_counts).to(device=device, dtype=torch.float64)
    meta_t = torch.tensor([float(n_fit_docs), float(raw_arg_toks)], device=device, dtype=torch.float64)
    if use_ddp and world > 1:
        dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(meta_t, op=dist.ReduceOp.SUM)
    tot = float(cnt_t.sum().item())
    V = float(vocab_size)
    if tot > 0.0:
        q = cnt_t / tot
        p = (1.0 + float(mass_per_tok) * V * q) / ((1.0 + float(mass_per_tok)) * V)
        b = torch.log(p.clamp(min=1e-30))
        b = b - torch.logsumexp(b, dim=0)
        b_f32 = b.to(dtype=torch.float32)
    else:
        b_f32 = torch.full((vocab_size,), -math.log(max(1.0, V)), dtype=torch.float32, device=device)
    info = {
        "tot_arg_toks": int(meta_t[1].item()),
        "eff_mass_sum": round(tot, 2),
        "repo_balanced": bool(use_rb),
        "fit_docs": int(meta_t[0].item()),
        "mass": float(mass_per_tok),
        "min": round(float(b_f32.min().item()), 4),
        "max": round(float(b_f32.max().item()), 4),
        "lse": round(float(torch.logsumexp(b_f32, dim=0).item()), 6),
        "s": round(time.perf_counter() - t0, 3),
    }
    return b_f32, info


def run_peak_gpu_preflight(args, max_local_toks: int, T_final: int, device: torch.device, rank: int, world: int, use_ddp: bool):
    """KNOWN_FAILURES.md #6: runs a peak-shape `(N_loc = max_local_toks)` fwd+CE+bwd BEFORE CPU BPE/retok setup,
    both verifying HBM headroom in `<10s` and pre-compiling Inductor/Triton graphs outside `clock`.
    """
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    V_pf = int(args.target_vocab)
    bos_pf, eos_pf = V_pf - 12, V_pf - 11
    pf_cfg = _build_inkling_cfg(args, V_pf, bos_pf, eos_pf, T_final)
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

    h_pf = pf_model.hidden(ids_pf.reshape(-1), cu_pf, mx_pf)
    sc_mode_pf = _softcap_mode_id(args.logit_softcap)
    loss_pf = CK.FusedDenseBF16CE.apply(
        h_pf, W_pf, tgt_pf, w_pf, am_pf, w_sum_pf, None, 1.0, ce_ws_pf, None, None, None, None, 0.0, True,
        pf_model.head_bias, float(args.z_loss), 1.0, False, True, sc_mode_pf,
    )
    loss_pf.backward()
    torch.cuda.synchronize(device)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    res_gb = torch.cuda.max_memory_reserved(device) / (1024.0 ** 3)

    del loss_pf, h_pf, W_pf, ce_ws_pf, ids_pf, cu_pf, tgt_pf, w_pf, am_pf, pf_model
    torch.cuda.empty_cache()
    dt = time.perf_counter() - t0
    if rank == 0:
        print(
            f"[preflight] peak N_loc={N_loc} (B_loc={B_loc}xT={T_final}, ckpt={int(bool(args.checkpoint_loop))}, "
            f"split_ckpt={int(bool(args.split_checkpoint_loop))}, every={int(args.ckpt_every)}) "
            f"fwd+bwd OK in {dt:.2f}s | peak_alloc={peak_gb:.2f}GiB reserved={res_gb:.2f}GiB",
            flush=True,
        )
    return peak_gb, res_gb


def _run_main(argv=None):
    t_wall0 = time.perf_counter()
    args = parse(argv)
    use_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if use_ddp:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            backend = "nccl"
            if not dist.is_initialized():
                dist.init_process_group(backend=backend, timeout=timedelta(seconds=900), device_id=device)
        else:
            device = torch.device("cpu")
            backend = "gloo"
            if not dist.is_initialized():
                dist.init_process_group(backend=backend, timeout=timedelta(seconds=900))
        rank = dist.get_rank()
        world = dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    retok_tmp_dir = None
    reused_retok_dir = False
    retok_manifest_saved = False
    loader = None
    extra_builder = None
    meta_scanner = None
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        smoke_mode = 0 < args.max_steps <= 16
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 256 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            T2 = T_final
            B2 = B_final
            if int(args.stage3_double_batch) > 0:
                ga3 = max(1, int(args.stage3_grad_accum))
                if ga3 >= 2:
                    B3 = B_final
                else:
                    B3 = B_final * 2
            else:
                B3 = B_final
                ga3 = 1
            stages = [
                (T1, B1, 1, float(args.stage1_end)),
                (T2, B2, 1, float(args.stage2_end)),
                (T_final, B3, ga3, 2.0),
            ]
        else:
            stages = [(T_final, B_final, 1, 2.0)]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _, _) in stages)
        sc_mode = _softcap_mode_id(args.logit_softcap)

        if not args.smem_ce and device.type == "cuda":
            cur_dev = torch.cuda.current_device()
            for _sm in (0, 1, 2):
                CK._CE_KERNEL_CACHE[(cur_dev, int(args.target_vocab), _sm)] = None
        def _fallback_to_eager_triton(reason_str: str):
            if rank == 0:
                print(
                    f"[warn] torch.compile fallback to eager+Triton ({reason_str})",
                    flush=True,
                )
            M.uncompile_blocks()
            OZ.uncompile_optim_helpers()
            try:
                torch._dynamo.reset()
            except Exception:
                pass
            args.compile = 0
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        # 0. Peak-shape GPU preflight + Inductor/Triton kernel pre-compilation BEFORE CPU BPE/retok setup
        if device.type == "cuda" and args.preflight and not smoke_mode:
            PF_SAFE_GB = 66.0

            def _try_pf():
                _oom, _comp_err, _peak = 0, 0, 0.0
                _err_msg = ""
                try:
                    _peak, _ = run_peak_gpu_preflight(args, max_local_toks, T_final, device, rank, world, use_ddp)
                except torch.cuda.OutOfMemoryError:
                    traceback.print_exc()
                    _oom = 1
                    gc.collect()
                    torch.cuda.empty_cache()
                except Exception as _pf_e:
                    if args.compile:
                        traceback.print_exc()
                        _comp_err = 1
                        _err_msg = repr(_pf_e)
                        gc.collect()
                        torch.cuda.empty_cache()
                    else:
                        raise
                if use_ddp:
                    _t = torch.tensor(
                        [float(_oom), float(_comp_err), float(_peak)],
                        device=device,
                        dtype=torch.float32,
                    )
                    dist.all_reduce(_t, op=dist.ReduceOp.MAX)
                    _oom = int(_t[0].item() > 0.5)
                    _comp_err = int(_t[1].item() > 0.5)
                    _peak = float(_t[2].item())
                if _comp_err and args.compile:
                    _fallback_to_eager_triton(_err_msg or "peer compile failure")
                    return _try_pf()
                return _oom, _peak

            pf_oom, pf_peak = _try_pf()
            if (pf_oom or pf_peak > PF_SAFE_GB) and int(args.checkpoint_loop) == 0:
                torch.cuda.empty_cache()
                args.checkpoint_loop = 1
                args.split_checkpoint_loop = 1
                args.ckpt_every = 2 if int(args.loop_passes) <= 1 else 1
                if rank == 0:
                    print(
                        f"[warn] preflight fallback ckpt 0 -> 1 (split=1, every={args.ckpt_every}, "
                        f"oom={pf_oom}, peak={pf_peak:.2f}GiB > {PF_SAFE_GB:.0f}GiB); stages={stages}",
                        flush=True,
                    )
                pf_oom, pf_peak = _try_pf()
            if (pf_oom or pf_peak > PF_SAFE_GB) and int(args.checkpoint_loop) > 0 and int(args.ckpt_every) > 1:
                torch.cuda.empty_cache()
                args.ckpt_every = 1
                if rank == 0:
                    print(
                        f"[warn] preflight fallback ckpt_every -> 1 (split={args.split_checkpoint_loop}, "
                        f"oom={pf_oom}, peak={pf_peak:.2f}GiB > {PF_SAFE_GB:.0f}GiB); stages={stages}",
                        flush=True,
                    )
                pf_oom, pf_peak = _try_pf()
            if (pf_oom or pf_peak > PF_SAFE_GB) and int(args.split_checkpoint_loop) > 0:
                torch.cuda.empty_cache()
                args.split_checkpoint_loop = 0
                if rank == 0:
                    print(
                        f"[warn] preflight fallback split_ckpt -> 0 (oom={pf_oom}, peak={pf_peak:.2f}GiB); "
                        f"stages={stages}",
                        flush=True,
                    )
                pf_oom, pf_peak = _try_pf()
            if pf_oom and len(stages) != 3:
                raise RuntimeError("GPU preflight OOM on single-stage schedule")
            if pf_oom:   # retried outside the except block, so the failed attempt's tensors are freed first
                torch.cuda.empty_cache()
                stages = [stages[0], stages[1], (T2, B2, 2 if int(args.stage3_double_batch) > 0 else 1, 2.0)]
                max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _, _) in stages)
                if rank == 0:
                    print(f"[warn] S3 OOM at 2x microbatch; stages -> {stages}", flush=True)
                pf_oom_fb, _ = _try_pf()
                if pf_oom_fb:
                    raise RuntimeError("GPU preflight OOM even after S3 microbatch fallback")
                if use_ddp:
                    dist.barrier()

        train_dir = os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(
            os.path.join(args.data, "tokenizer", "tokenizer.json"),
            os.path.join(args.data, "tokenizer.json"),
        )
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)

        # 1. Reuse cached session metadata if available from Member 0/1; else start async streaming metadata scan on rank 0
        cached_raw_meta = None
        t_meta_cache_s = 0.0
        if rank == 0 and args.load_retok_manifest:
            try:
                if os.path.isfile(args.load_retok_manifest):
                    with open(args.load_retok_manifest, "r", encoding="utf-8") as _mf0:
                        _rdir0 = str(json.load(_mf0).get("retok_tmp_dir") or "")
                    _mc_p = os.path.join(_rdir0, "meta_cache.json") if _rdir0 else ""
                    if _mc_p and os.path.isfile(_mc_p):
                        _tmc0 = time.perf_counter()
                        with open(_mc_p, "r", encoding="utf-8") as _mcf:
                            _mc = json.load(_mcf)
                        if (
                            isinstance(_mc, dict)
                            and len(_mc.get("res", ())) == len(src_offs)
                            and len(_mc.get("repos", ())) == len(src_offs)
                            and len(_mc.get("insts", ())) == len(src_offs)
                        ):
                            cached_raw_meta = (
                                np.asarray(_mc["res"], dtype=np.int8),
                                list(_mc["repos"]),
                                list(_mc["insts"]),
                            )
                            t_meta_cache_s = time.perf_counter() - _tmc0
                            print(f"[meta_cache] reused {_mc_p} ({len(src_offs)} docs, {t_meta_cache_s:.2f}s)", flush=True)
            except Exception:
                import traceback
                traceback.print_exc()
                cached_raw_meta = None
        meta_scanner = (
            AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)
            if (rank == 0 and cached_raw_meta is None)
            else None
        )

        # 2. Fit IsoHomoCopyTikTok BPE (`V=32,768`) strictly on `--data/train`
        t_tok0 = time.perf_counter()
        tok_fit_err = None
        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
                tok_out_tmp = os.path.join(args.out, "custom_tok.json")
                if args.load_tok_path and os.path.isfile(args.load_tok_path):
                    ctok = M.CopyTikTok.load(args.load_tok_path)
                    if os.path.abspath(args.load_tok_path) != os.path.abspath(tok_out_tmp):
                        ctok.save(tok_out_tmp)
                else:
                    ctok = fit_copy_tokenizer(
                        src_toks, src_offs, src_dec,
                        target_vocab=args.target_vocab,
                        fit_docs=args.tok_fit_docs,
                        seed=args.seed,
                        slice_toks=args.tok_fit_slice_toks,
                        max_mb=args.tok_fit_max_mb,
                        tc_frac=args.tok_fit_tc_frac,
                        sys_macro=bool(args.sys_macro),
                        extra_root=(EC.resolve_extra_root(args.data) if int(args.extra_sys_macro) > 0 else ""),
                    )
                    ctok.save(tok_out_tmp)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                tok_fit_err = repr(exc)
        if use_ddp:
            err_box = [tok_fit_err]
            dist.broadcast_object_list(err_box, src=0)
            tok_fit_err = err_box[0]
        if tok_fit_err is not None:
            raise RuntimeError(f"rank-0 fit_copy_tokenizer failed: {tok_fit_err}")
        if rank != 0:
            ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Multi-rank parallel corpus re-tokenization + 9-category transducer-canonicalized pre-tagging
        reused_retok_dir = False
        _manifest_info = None
        if args.load_retok_manifest:
            if rank == 0:
                try:
                    if os.path.isfile(args.load_retok_manifest):
                        with open(args.load_retok_manifest, "r", encoding="utf-8") as _mf:
                            _cand = json.load(_mf)
                        _rdir = str(_cand.get("retok_tmp_dir") or "")
                        _rtoks = int(_cand.get("total_toks", -1))
                        _u16 = os.path.join(_rdir, "merged.u16")
                        _offs_p = os.path.join(_rdir, "offs.npy")
                        _didx_p = os.path.join(_rdir, "doc_indices.npy")
                        if (
                            _rdir
                            and _rtoks > 0
                            and os.path.isfile(_u16)
                            and os.path.getsize(_u16) == 2 * _rtoks
                            and os.path.isfile(_offs_p)
                            and os.path.isfile(_didx_p)
                        ):
                            _ink_cats = os.path.join(_rdir, "ink_cats.u8")
                            _ink_ready = os.path.join(_rdir, "ink_cats.ready")
                            _has_ink_cats = (
                                os.path.isfile(_ink_ready)
                                and os.path.isfile(_ink_cats)
                                and os.path.getsize(_ink_cats) == _rtoks
                            )
                            _manifest_info = {
                                "retok_tmp_dir": _rdir,
                                "total_toks": _rtoks,
                                "retok_stats": dict(_cand.get("retok_stats") or {}),
                                "has_ink_cats": bool(_has_ink_cats),
                            }
                except Exception:
                    import traceback
                    traceback.print_exc()
                    _manifest_info = None
            if use_ddp:
                _mbox = [_manifest_info]
                dist.broadcast_object_list(_mbox, src=0)
                _manifest_info = _mbox[0]

        tagger = ToolArgsTokenTagger(ctok)
        if _manifest_info is not None:
            reused_retok_dir = True
            retok_tmp_dir = _manifest_info["retok_tmp_dir"]
            _rtoks = int(_manifest_info["total_toks"])
            toks = np.memmap(os.path.join(retok_tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(_rtoks,))
            offs = np.load(os.path.join(retok_tmp_dir, "offs.npy"))
            doc_indices = np.load(os.path.join(retok_tmp_dir, "doc_indices.npy"))
            retok_stats = dict(_manifest_info["retok_stats"])
            retok_stats["reused"] = True
            if _manifest_info["has_ink_cats"]:
                cats_mmap = np.memmap(os.path.join(retok_tmp_dir, "ink_cats.u8"), dtype=np.uint8, mode="r", shape=(_rtoks,))
                pretag_s = 0.0
            else:
                cats_mmap, pretag_s = pretag_corpus_parallel(
                    toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp, cats_name="ink_cats.u8"
                )
                if rank == 0:
                    try:
                        with open(os.path.join(retok_tmp_dir, "ink_cats.ready"), "w", encoding="utf-8") as _rf:
                            _rf.write(str(_rtoks))
                    except Exception:
                        pass
                if use_ddp:
                    dist.barrier()
            if rank == 0:
                print(
                    f"[retok_reuse] reused {retok_tmp_dir} ({len(offs)} docs, {_rtoks/1e9:.4f}B toks) "
                    f"ink_cats_reused={_manifest_info['has_ink_cats']} pretag={pretag_s:.2f}s",
                    flush=True,
                )
        else:
            toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
                src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
            )
            _cats_fname = "ink_cats.u8" if args.save_retok_manifest else "merged_cats.u8"
            cats_mmap, pretag_s = pretag_corpus_parallel(
                toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp, cats_name=_cats_fname
            )
            if args.save_retok_manifest and retok_tmp_dir:
                if rank == 0:
                    try:
                        np.save(os.path.join(retok_tmp_dir, "offs.npy"), offs)
                        np.save(os.path.join(retok_tmp_dir, "doc_indices.npy"), np.asarray(doc_indices, dtype=np.int64))
                        with open(os.path.join(retok_tmp_dir, "ink_cats.ready"), "w", encoding="utf-8") as _rf:
                            _rf.write(str(int(len(toks))))
                        os.makedirs(os.path.dirname(os.path.abspath(args.save_retok_manifest)), exist_ok=True)
                        _rm_tmp = args.save_retok_manifest + f".tmp.{os.getpid()}"
                        with open(_rm_tmp, "w", encoding="utf-8") as _rmf:
                            json.dump({
                                "retok_tmp_dir": retok_tmp_dir,
                                "total_toks": int(len(toks)),
                                "n_docs": int(len(offs)),
                                "retok_stats": retok_stats,
                            }, _rmf)
                        os.replace(_rm_tmp, args.save_retok_manifest)
                        retok_manifest_saved = True
                    except Exception:
                        import traceback
                        traceback.print_exc()
                else:
                    retok_manifest_saved = True
                if use_ddp:
                    dist.barrier()
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join overlapped metadata scan + Within-Repo PPS + Unseen-Repo Holdout Split + Launch AsyncExtraCuratedBuilder
        if rank == 0:
            try:
                if cached_raw_meta is not None:
                    raw_meta, meta_s, meta_err = cached_raw_meta, t_meta_cache_s, None
                else:
                    raw_meta, meta_s, meta_err = meta_scanner.join()
                    if raw_meta is not None and (reused_retok_dir or retok_manifest_saved) and retok_tmp_dir:
                        try:
                            _mc_w = os.path.join(retok_tmp_dir, "meta_cache.json")
                            if not os.path.isfile(_mc_w):
                                _mc_wt = _mc_w + f".tmp.{os.getpid()}"
                                with open(_mc_wt, "w", encoding="utf-8") as _mcfw:
                                    json.dump({
                                        "res": [int(v) for v in raw_meta[0].tolist()],
                                        "repos": list(raw_meta[1]),
                                        "insts": list(raw_meta[2]),
                                    }, _mcfw)
                                os.replace(_mc_wt, _mc_w)
                                print(f"[meta_cache] saved {_mc_w} ({len(raw_meta[1])} docs)", flush=True)
                        except Exception:
                            import traceback
                            traceback.print_exc()
                if raw_meta is not None and len(doc_indices) != len(src_offs):
                    res_full, repos_full, insts_full = raw_meta
                    idx_np = np.asarray(doc_indices, dtype=np.int64)
                    meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
                else:
                    meta = raw_meta
                prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                    toks, offs, tagger, args.stratify_shards, args.seed + 1000
                )
                np.save(os.path.join(retok_tmp_dir, "prompt_hashes.npy"), prompt_hashes)
                np.save(os.path.join(retok_tmp_dir, "sess_hashes.npy"), sess_hashes)
                if rank == 0 and int(args.extra_curated) >= 1:
                    smoke_extra = smoke_mode or (len(offs) < 1024)
                    _extra_ref = os.path.join(retok_tmp_dir, "extra_curated_ref.json") if retok_tmp_dir else ""
                    extra_builder = EC.AsyncExtraCuratedBuilder(
                        args.data,
                        os.path.join(args.out, "custom_tok.json"),
                        retok_tmp_dir,
                        args.out,
                        args.target_train_wall,
                        args.extra_max_toks,
                        smoke_small=smoke_extra,
                        is_k2=False,
                        cache_ref_path=_extra_ref,
                        keep_cache=bool(int(args.keep_extra_cache)),
                    )
                    if extra_builder.reused_cache:
                        print(f"[extra_cache] reused pre-built curated extra from {extra_builder.extra_dir} (0.0s)", flush=True)
                k_hold = int(args.holdout_docs) if int(args.holdout_docs) > 0 else 0
                if smoke_mode and k_hold > 0:
                    k_hold = min(12, max(6, len(offs) // 10))
                h_seed = int(args.seed) if int(args.holdout_seed) < 0 else int(args.holdout_seed)
                synced_holdout = False
                synced_canon_repos = set()
                if args.load_holdout_path and os.path.isfile(args.load_holdout_path):
                    with open(args.load_holdout_path, "r", encoding="utf-8") as _hf:
                        _sh = json.load(_hf)
                    _src_to_loc = {int(s): int(loc) for loc, s in enumerate(doc_indices)}
                    _v_loc = [_src_to_loc[int(s)] for s in _sh.get("val_src_docs", []) if int(s) in _src_to_loc]
                    _e_loc = {_src_to_loc[int(s)] for s in _sh.get("excl_src_docs", []) if int(s) in _src_to_loc}
                    _e_loc.update(_v_loc)
                    synced_canon_repos = {EC.canon_repo_key(r) for r in _sh.get("holdout_canon_repos", []) if r}
                    synced_canon_repos.discard("")
                    if meta is not None and synced_canon_repos:
                        for _li, _rk in enumerate(meta[1]):
                            if _rk and EC.canon_repo_key(_rk) in synced_canon_repos:
                                _e_loc.add(int(_li))
                    if _v_loc:
                        _v_phashes = {int(prompt_hashes[int(d)]) for d in _v_loc if 0 <= int(d) < len(prompt_hashes)}
                        for _li in range(len(prompt_hashes)):
                            if int(prompt_hashes[_li]) in _v_phashes:
                                _e_loc.add(int(_li))
                    if len(_v_loc) >= 2:
                        val_doc_ids = list(_v_loc)
                        holdout_set = set(_e_loc)
                        holdout_docs = sorted(holdout_set)
                        synced_holdout = True
                        print(
                            f"[holdout_sync] loaded {args.load_holdout_path}: val={len(val_doc_ids)} excl={len(holdout_set)} canon_repos={len(synced_canon_repos)}",
                            flush=True,
                        )
                if not synced_holdout:
                    holdout_docs = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold, h_seed, args.seq_len)
                    holdout_set = set(holdout_docs)
                    val_doc_ids = list(holdout_docs)
                    if args.save_holdout_path and val_doc_ids:
                        try:
                            os.makedirs(os.path.dirname(os.path.abspath(args.save_holdout_path)), exist_ok=True)
                            _hc_repos = set()
                            for _di in holdout_set:
                                if meta is not None and 0 <= int(_di) < len(meta[1]) and meta[1][int(_di)]:
                                    _ck = EC.canon_repo_key(meta[1][int(_di)])
                                    if _ck:
                                        _hc_repos.add(_ck)
                            _sh_tmp = args.save_holdout_path + f".tmp.{os.getpid()}"
                            with open(_sh_tmp, "w", encoding="utf-8") as _shf:
                                json.dump({
                                    "val_src_docs": [int(doc_indices[int(d)]) for d in val_doc_ids if 0 <= int(d) < len(doc_indices)],
                                    "excl_src_docs": [int(doc_indices[int(d)]) for d in sorted(holdout_set) if 0 <= int(d) < len(doc_indices)],
                                    "holdout_canon_repos": sorted(_hc_repos),
                                }, _shf)
                            os.replace(_sh_tmp, args.save_holdout_path)
                        except Exception:
                            import traceback
                            traceback.print_exc()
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
                sel_stats["synced_holdout"] = bool(synced_holdout)
                _hrh = {EC.hash_repo_key(r) for r in synced_canon_repos if r}
                for i in holdout_set:
                    if meta is not None and 0 <= int(i) < len(meta[1]) and meta[1][int(i)]:
                        _hrh.add(EC.hash_repo_key(meta[1][int(i)]))
                holdout_repo_hashes = sorted(_hrh)
                plan_pkg = (
                    prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards,
                    holdout_docs, val_doc_ids, p_inc, repo_ids, sel_stats, meta_s, meta_err, holdout_repo_hashes,
                )
            except Exception as exc:
                import traceback
                traceback.print_exc()
                n_d = len(offs)
                prompt_hashes = np.arange(1, n_d + 1, dtype=np.uint64)
                sess_hashes = np.arange(1, n_d + 1, dtype=np.uint64)
                shard_of = np.zeros(n_d, dtype=np.int32)
                holdout_docs = []
                val_doc_ids = []
                p_inc = np.ones(n_d, dtype=np.float32)
                repo_ids = np.zeros(n_d, dtype=np.int32)
                plan_pkg = (
                    prompt_hashes, sess_hashes, shard_of, 1, 1,
                    holdout_docs, val_doc_ids, p_inc, repo_ids,
                    {"fallback": True}, 0.0, f"plan_fallback:{exc!r}", [],
                )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards,
            holdout_docs, val_doc_ids, p_inc, repo_ids, sel_stats, meta_s, meta_err, holdout_repo_hashes_l,
        ) = plan_pkg
        holdout_set = set(holdout_docs)
        holdout_repo_hashes = set(holdout_repo_hashes_l)

        # Primary-corpus anchors (`[0 .. N_base)`) preserved across zero-copy `extra/` hot-mount & WSD cooldown anneal
        base_toks, base_cats, base_offs = toks, cats_mmap, offs
        base_prompt_hashes, base_sess_hashes, base_shard_of = prompt_hashes, sess_hashes, shard_of
        base_p_inc, base_repo_ids = p_inc, repo_ids
        N_base = len(base_offs)
        extra_pending = bool(int(args.extra_curated) >= 1)
        extra_mounted = False
        extra_tiers_arr = None
        extra_rh_arr = None
        extra_summary_log = {"enabled": bool(extra_pending), "mounted": False}

        # 5. Build logical 24-visit attention-area cost model (`5:1` sliding-1024 : full-32K) + StageLoader cache
        mcfg = _build_inkling_cfg(args, ctok.vocab_size, ctok.bos_id, ctok.eos_id, T_final)
        logical_windows = []
        sw = int(mcfg["sliding_window_size"])
        ls_i, le_i, n_lp = int(mcfg["loop_start"]), int(mcfg["loop_end"]), int(mcfg["loop_num_passes"])
        full_off = int(mcfg.get("full_attn_offset", 5)) % 6
        if n_lp <= 1:
            for l_i in range(int(mcfg["layers"])):
                logical_windows.append(-1 if ((l_i % 6) == full_off) else sw)
        else:
            for l_i in range(ls_i):
                logical_windows.append(-1 if ((l_i % 6) == full_off) else sw)
            for _ in range(n_lp):
                for l_i in range(ls_i, le_i):
                    logical_windows.append(-1 if ((l_i % 6) == full_off) else sw)
            for l_i in range(le_i, int(mcfg["layers"])):
                logical_windows.append(-1 if ((l_i % 6) == full_off) else sw)

        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)]

        def _apply_extra_stage_plan(stg_idx: int) -> bool:
            nonlocal p_inc, repo_ids
            if not extra_mounted or extra_tiers_arr is None:
                return False
            if stg_idx >= 2:
                fb_t, f0_t, f1_t = float(args.extra_s3_f_base), float(args.extra_s3_f_t0), float(args.extra_s3_f_t1)
                phase_lbl = "s3_cooldown_exact_gen"
            else:
                fb_t, f0_t, f1_t = float(args.extra_s2_f_base), float(args.extra_s2_f_t0), float(args.extra_s2_f_t1)
                phase_lbl = f"s{stg_idx+1}_curated_mix"
            if rank == 0:
                try:
                    p_mix, r_mix, st_mix = EC.compute_tiered_extra_plan(
                        offs, N_base, base_p_inc, base_repo_ids, extra_tiers_arr, extra_rh_arr,
                        holdout_set, T=args.seq_len, one_win_per_sess=bool(args.one_win_per_sess),
                        f_base=fb_t, f_t0=f0_t, f_t1=f1_t, holdout_repo_hashes=holdout_repo_hashes,
                    )
                    st_mix["phase"] = phase_lbl
                    mix_pkg = ("ok", p_mix, r_mix, st_mix)
                except Exception as _mx_exc:
                    import traceback
                    traceback.print_exc()
                    mix_pkg = ("err", None, None, {"phase": phase_lbl, "err": f"{type(_mx_exc).__name__}:{_mx_exc}"})
            else:
                mix_pkg = None
            if use_ddp:
                mx_list = [mix_pkg]
                dist.broadcast_object_list(mx_list, src=0)
                mix_pkg = mx_list[0]
            if mix_pkg[0] == "ok":
                _, p_inc, repo_ids, st_mix = mix_pkg
                resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)
                extra_summary_log[phase_lbl] = st_mix
                if rank == 0:
                    print(f"[extra_plan] {st_mix}", flush=True)
                return True
            if rank == 0:
                print(f"[extra_plan_err] {mix_pkg[3]}", flush=True)
            return False

        arg_blk = 256
        need_arg_csum = (str(args.win_mode) == "qmc_prop") or (str(args.win_mode) == "argdense" and int(args.argdense_k) > 1)
        base_arg_csum = build_arg_block_csum(base_cats, blk=arg_blk) if need_arg_csum else None
        arg_csum_box = [base_arg_csum]

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=logical_windows,
                arg_csum=arg_csum_box[0],
                arg_blk=arg_blk,
                argdense_k=int(args.argdense_k),
                win_mode=str(args.win_mode),
                qmc_gamma=float(args.qmc_gamma),
                qmc_alpha=float(args.qmc_alpha),
            )

        epoch_cache = {}
        if stages:
            T0 = stages[0][0]
            epoch_cache[(T0, 0)] = pack_fn(T0, 0)

        # 6. Shared 10-Category LUTs (`0..8` + `9:args_copy_orphan`) + Bilateral DualSurface + ZeRO-1 `ShardedInklingMuonH`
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
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w], dtype=torch.float32, device=device
        )
        if int(args.synth_mtp) >= 1:
            mtp_pri_lut = torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 4.0, 1.0, 3.0, 1.0],
                dtype=torch.float32, device=device,
            )
            mtp_cat_lut = torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 0.60, 0.50, 2.00, 0.15, 0.75, 0.15],
                dtype=torch.float32, device=device,
            )
        else:
            mtp_pri_lut = None
            mtp_cat_lut = torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w],
                dtype=torch.float32, device=device,
            )
        mtp_rng = torch.Generator(device=device)
        mtp_rng.manual_seed(int(args.seed) * 10007 + int(rank) * 997 + 424242)
        if args.ctx_homo_conj:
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
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else max(0.25, float(anneal_min))
        anneal_min_src = 1.0 if anneal_min >= 0.999 else max(0.50, float(anneal_min))

        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)
        if args.use_surface_emb or args.use_surf_head:
            spec_ids = list(ctok.special_tokens.values()) + list(ctok.system_bodies.values())
            surf_rows_gpu = LEX.surface_rows(ctok.pb, tagger.canon_lut, spec_ids).to(device=device, dtype=torch.long)
            emb_surf = surf_rows_gpu if args.use_surface_emb else None
            head_surf = surf_rows_gpu.clone() if args.use_surf_head else None
            model.set_surface_rows(emb_surf, zero_non_owner=bool(args.zero_non_owner), head_rows=head_surf)
        head_bias_info = {"enabled": False}
        if args.use_head_bias:
            model.enable_head_bias()
            hb_vec, head_bias_info = _fit_args_lse0_head_bias(
                base_toks, base_cats, base_offs, holdout_set,
                ctok.vocab_size, ctok.eos_id, device, rank, world, use_ddp,
                mass_per_tok=float(args.head_bias_mass),
                repo_ids=base_repo_ids,
                repo_balance=bool(args.args_bias_repo_balance),
            )
            head_bias_info["enabled"] = True
            model.head_bias.copy_(hb_vec)
            if rank == 0:
                print(f"[head_bias] args_lse0 fitted: {head_bias_info}", flush=True)

        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, int(args.hidden), device) if args.smem_ce else False

        opt = OZ.ShardedInklingMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            emb_wd=float(args.emb_wd),
            row_eq_beta=float(args.row_eq_beta),
        )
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

            conj_end_eff = float(args.conj_end) if float(args.conj_end) > 0.0 else float(args.stage2_end)
            if t_frac >= conj_end_eff:
                stg12_scale = 0.0
            elif t_frac <= args.stage1_end:
                stg12_scale = 1.0
            else:
                stg12_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, conj_end_eff - args.stage1_end)

            mtp_end_eff = float(args.mtp_end) if float(args.mtp_end) > 0.0 else float(args.stage2_end)
            mtp_flat_eff = float(args.mtp_flat_end) if float(args.mtp_flat_end) > 0.0 else float(args.stage1_end)
            mtp_flat_eff = min(mtp_flat_eff, mtp_end_eff - 0.02)
            if t_frac >= mtp_end_eff:
                mtp_scale = 0.0
            elif t_frac <= mtp_flat_eff:
                mtp_scale = 1.0
            else:
                mtp_scale = 1.0 - (t_frac - mtp_flat_eff) / max(1e-6, mtp_end_eff - mtp_flat_eff)

            beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
            lam2_cur = (args.mtp2_weight * mtp_scale) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * mtp_scale) if use_mtp else 0.0
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

        def run_step(
            batches, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None, wd_emb_scale_cur: float = 1.0,
        ):
            if not isinstance(batches, (list, tuple)) or (len(batches) == 6 and torch.is_tensor(batches[0])):
                batches = [batches]
            n_micro = len(batches)
            grad_scale = 1.0 / float(max(1, n_micro))
            do_prof = (prof_tag is not None) and (rank == 0) and (device.type == "cuda")
            if do_prof:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev2 = torch.cuda.Event(enable_timing=True)
                ev3 = torch.cuda.Event(enable_timing=True)
                ev4 = torch.cuda.Event(enable_timing=True)
                ev0.record()

            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur, af_cur)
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

            loss_main_sum = torch.zeros((), dtype=torch.float32, device=device)
            for m_i, batch_tuple in enumerate(batches):
                ids, cu, mx, tgt, cat_tgt, valid = batch_tuple
                vf = valid.to(torch.float32)
                cat_idx = cat_tgt.long()
                w_tot = w_lut_cur.index_select(0, cat_idx) * vf
                a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf

                if beta_conj_cur > 0.0:
                    raw_phi = phi_lut_gpu.index_select(0, tgt)
                    use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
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
                        c2_sub = cat_idx[1:]
                        k2 = min(mtp_cap, N_loc - 1)
                        if mtp_pri_lut is not None:
                            pri2 = mtp_pri_lut.index_select(0, c2_sub)
                            jit2 = torch.rand(pri2.shape, dtype=torch.float32, device=device, generator=mtp_rng)
                            sel2 = torch.where((pri2 > 0.0) & valid2, pri2 + 0.25 * jit2, torch.zeros_like(pri2))
                            _, idx2 = torch.topk(sel2, k=k2, largest=True, sorted=False)
                            w2_sel = (
                                mtp_cat_lut.index_select(0, c2_sub.index_select(0, idx2))
                                * valid2.index_select(0, idx2).to(torch.float32)
                            )
                        else:
                            w2_cand = mtp_cat_lut.index_select(0, c2_sub) * valid2.to(torch.float32)
                            w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                        w2_sum = w2_sel.sum()
                    if lam3_cur > 0.0 and N_loc >= 3:
                        valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                        c3_sub = cat_idx[2:]
                        k3 = min(mtp_cap, N_loc - 2)
                        if mtp_pri_lut is not None:
                            pri3 = mtp_pri_lut.index_select(0, c3_sub)
                            jit3 = torch.rand(pri3.shape, dtype=torch.float32, device=device, generator=mtp_rng)
                            sel3 = torch.where((pri3 > 0.0) & valid3, pri3 + 0.25 * jit3, torch.zeros_like(pri3))
                            _, idx3 = torch.topk(sel3, k=k3, largest=True, sorted=False)
                            w3_sel = (
                                mtp_cat_lut.index_select(0, c3_sub.index_select(0, idx3))
                                * valid3.index_select(0, idx3).to(torch.float32)
                            )
                        else:
                            w3_cand = mtp_cat_lut.index_select(0, c3_sub) * valid3.to(torch.float32)
                            w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                        w3_sum = w3_sel.sum()

                w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
                w_work = (
                    dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True)
                    if (use_ddp and world > 1)
                    else None
                )

                h = model.hidden(ids, cu, mx)
                if args.head_drop > 0.0 and model.training:
                    h = F.dropout(h, p=float(args.head_drop), training=True)
                if do_prof and m_i == 0:
                    ev1.record()

                loss_main = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True, model.head_bias, float(args.z_loss),
                    grad_scale, (m_i > 0), (m_i == n_micro - 1), sc_mode,
                )
                loss_main_sum = loss_main_sum + loss_main.detach()

                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
                    b_det = model.head_bias.detach() if model.head_bias is not None else None
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        with torch.no_grad():
                            e1_2 = model.embed_tokens(tgt.index_select(0, idx2)).detach().to(h.dtype)
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt.index_select(0, idx2 + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, b_det, 0.0,
                            grad_scale, False, False, sc_mode,
                        )
                        total_loss = total_loss + lam2_cur * loss2
                    if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                        m3 = idx3.numel()
                        h3_in = h.index_select(0, idx3)
                        with torch.no_grad():
                            e1_3 = model.embed_tokens(tgt.index_select(0, idx3)).detach().to(h.dtype)
                            e2_3 = model.embed_tokens(tgt.index_select(0, idx3 + 1)).detach().to(h.dtype)
                        z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                        tgt3 = tgt.index_select(0, idx3 + 2)
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                            w_stats[2], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, b_det, 0.0,
                            grad_scale, False, False, sc_mode,
                        )
                        total_loss = total_loss + lam3_cur * loss3
                if do_prof and m_i == 0:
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

            # Strictly norm-preserving MuonH (`r_mult = 1.0`, NO AIR, NO MuonC per `10:00 UTC` directive); AdamC on `embed` only
            st = opt.step(
                lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
                wd_emb_scale=wd_emb_scale_cur,
            )
            if args.ema_enable and lr_cur > 0.0 and t_frac_cur >= float(args.ema_start):
                opt.update_ema(float(args.ema_decay), swa_mode=bool(args.ema_swa))
            if (
                args.pema_enable
                and lr_cur > 0.0
                and t_frac_cur >= float(args.pema_start)
                and (opt.t % max(1, int(args.pema_every)) == 0)
            ):
                u_pema = max(0.04, (t_frac_cur - float(args.pema_start)) / max(1e-6, 1.0 - float(args.pema_start)))
                opt.update_pema(u_pema, gamma=float(args.pema_gamma))

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                        grp["weight_decay"] = 0.01 * wd_emb_scale_cur
                    mtp_opt.step()

            if do_prof:
                ev4.record()
                ev4.synchronize()
                print(
                    f"[prof_cuda_events {prof_tag} ga={n_micro}] fwd_trunk0={ev0.elapsed_time(ev1):.2f}ms "
                    f"ce_mtp0={ev1.elapsed_time(ev2):.2f}ms bwd_all={ev2.elapsed_time(ev3):.2f}ms "
                    f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                    flush=True,
                )
            return loss_main_sum, st

        # 7. Unclocked warmup across distinct `N_loc` shapes BEFORE `clock.init()`
        # Keep `init_sd` on CPU (~1.4 GiB less peak HBM during warmup/Inductor compile).
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        seen_nloc = set()
        for s_i, (T_s, B_s, _ga_s, _) in enumerate(stages):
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
            _w_comp_err = 0
            _w_err_msg = ""
            try:
                run_step([b_warm], 0.0, 0.0, 1.0, 0.0, t_frac_cur=0.05)
            except Exception as _w_exc:
                if args.compile and not isinstance(_w_exc, torch.cuda.OutOfMemoryError):
                    traceback.print_exc()
                    _w_comp_err = 1
                    _w_err_msg = repr(_w_exc)
                else:
                    warm_loader.stop()
                    raise
            if use_ddp and args.compile:
                _wt = torch.tensor([float(_w_comp_err)], device=device, dtype=torch.float32)
                dist.all_reduce(_wt, op=dist.ReduceOp.MAX)
                _w_comp_err = int(_wt.item() > 0.5)
            if _w_comp_err and args.compile:
                _fallback_to_eager_triton(f"stage warmup: {_w_err_msg or 'peer compile failure'}")
                opt.zero_grads()
                run_step([b_warm], 0.0, 0.0, 1.0, 0.0, t_frac_cur=0.05)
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
        cur_T, cur_B, cur_ga, cur_end_frac = stages[0]
        cur_eff_B = cur_B * cur_ga
        base_bt = float(max(1, cur_T * cur_eff_B))
        cur_batch_mult = 1.0
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            start_ep=0, start_frac=0.0,
        )
        first_batches = [loader.next(device) for _ in range(cur_ga)]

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
            n_visits = len(logical_windows)
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s Inkling2Mini "
                f"L={args.layers}->{n_visits}v(lp={args.loop_passes}) D={args.hidden} I={args.mlp_dim} H={args.heads}/{args.kv_heads}x{args.head_dim} "
                f"params={n_params/1e6:.2f}M(non_emb={n_non_emb/1e6:.2f}M,+mtp={n_mtp_p/1e6:.2f}M) "
                f"muon_buckets={[(k, len(v)) for k, v in opt.groups.items()]} "
                f"surf=(emb={args.use_surface_emb},head={args.use_surf_head}) row_eq={args.row_eq_beta} "
                f"hydra=(ngram={args.ngram_mem}:{args.ngram_inject},cq={args.use_canon_q},cm={args.use_canon_mlp},smear={args.use_smear},sc={args.logit_softcap}) "
                f"emb_wd={args.emb_wd}(anneal={args.wd_emb_anneal}) pema=(en={args.pema_enable},st={args.pema_start},g={args.pema_gamma}) "
                f"ema=(en={args.ema_enable},st={args.ema_start}) extra={args.extra_curated} "
                f"train_budget={m_budget_s:.1f}s smem_ce={smem_ok} stages={stages}",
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
        stage_micro_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        stage_log = []
        step_curve = []
        elapsed_s = 0.0
        avg_dt = 0.18
        last_sync_step = 0
        last_sync_tot = 0.0

        all_val_docs_args = (
            _filter_docs_with_args(
                val_doc_ids, base_cats, base_offs, T_final, max(1, T_final // 2), max_windows=1 if smoke_mode else 2
            )
            if val_doc_ids else []
        )
        if not all_val_docs_args and val_doc_ids:
            all_val_docs_args = list(val_doc_ids)
        if len(all_val_docs_args) >= 4:
            if smoke_mode:
                mid_v = max(2, len(all_val_docs_args) // 2)
                val_tourney_docs = all_val_docs_args[:mid_v][:4]
                val_temp_docs = all_val_docs_args[mid_v:][:4]
            else:
                mid_v = min(32, max(2, len(all_val_docs_args) // 3))
                val_tourney_docs = all_val_docs_args[:mid_v]
                val_temp_docs = all_val_docs_args[mid_v:][:80]
        else:
            val_tourney_docs = list(all_val_docs_args[: (4 if smoke_mode else 16)])
            val_temp_docs = list(all_val_docs_args[: (4 if smoke_mode else 16)])
        val_curve_docs = val_tourney_docs[: (4 if smoke_mode else 16)]
        curve_milestones = [0.25, 0.50, 0.75] if (int(args.eval_curve) > 0 and not smoke_mode and bool(val_curve_docs)) else []
        curve_next_i = 0
        val_curve = []

        # 9. Timed training loop
        while True:
            step += 1
            stage_steps += 1
            stage_micro_steps += cur_ga
            total_tokens += cur_eff_B * cur_T
            if step == 1:
                batch_cur = first_batches
                first_batches = None
            else:
                batch_cur = [loader.next(device) for _ in range(cur_ga)]

            clock.start()

            if args.max_steps > 0:
                t_frac_sched = step_clock_frac((step - 0.5) / float(max(1, args.max_steps)))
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
            )
            ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * ratio
            if int(args.wd_emb_anneal) == 2:
                wd_emb_scale_cur = max(0.05, float(ratio))
            elif int(args.wd_emb_anneal) == 1:
                stable_end_wd = max(0.0, 1.0 - float(args.wsd_decay))
                wd_emb_scale_cur = (
                    1.0
                    if t_frac_sched <= stable_end_wd
                    else max(0.05, 1.0 - (t_frac_sched - stable_end_wd) / max(1e-6, float(args.wsd_decay)))
                )
            else:
                wd_emb_scale_cur = 1.0

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}x{cur_ga}" if stage_steps == 20 else None
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                wd_emb_scale_cur=wd_emb_scale_cur,
            )

            go = clock.stop()

            next_curve_frac = curve_milestones[curve_next_i] if curve_next_i < len(curve_milestones) else 2.0
            near_boundary = (
                step <= 4
                or (stage_steps == 1)
                or (step % 8 == 0)
                or (not go)
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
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
                if curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i] and val_curve_docs:
                    t_ev0 = time.perf_counter()
                    opt.sync_fp32_to_model(use_ema=False)
                    model.eval()
                    vbpb_c = eval_static_val_bpb(
                        model, ctok, base_toks, base_cats, base_offs, val_curve_docs,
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
                stg_tok_s = (stage_steps * cur_eff_B * cur_T) / stg_dt
                step_curve.append({
                    "step": int(step),
                    "tokens_b": round(total_tokens / 1e9, 4),
                    "clock_s": round(tot_r0, 2),
                    "loss": round(float(loss.item()), 5),
                    "args_nll": round(args_nll, 5),
                })
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}Kx{cur_B}x{cur_ga}) "
                    f"toks={total_tokens/1e9:.3f}B t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                    flush=True,
                )

            stop_wall = (args.max_steps == 0 and elapsed_s >= m_budget_s)
            if not go or stop_wall or cap_hit or (args.max_steps > 0 and step >= args.max_steps):
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stage_log.append({
                    "stage": cur_stage_idx + 1,
                    "T": cur_T,
                    "B": cur_B,
                    "ga": cur_ga,
                    "steps": stage_steps,
                    "end_s": round(elapsed_s, 2),
                    "step_s": round(stg_dt / max(1, stage_steps), 5),
                    "tokens_per_s": int(round((stage_steps * cur_eff_B * cur_T) / stg_dt)),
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
                    ep_next, frac_next = loader.cursor_state(stage_micro_steps)
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1,
                        "T": cur_T,
                        "B": cur_B,
                        "ga": cur_ga,
                        "steps": stage_steps,
                        "end_s": round(elapsed_s, 2),
                        "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_steps * cur_eff_B * cur_T) / stg_dt)),
                        "handoff": (int(ep_next), round(float(frac_next), 4)),
                    })
                    loader.stop()
                    cur_stage_idx += 1
                    cur_T, cur_B, cur_ga, cur_end_frac = stages[cur_stage_idx]
                    cur_eff_B = cur_B * cur_ga
                    cur_batch_mult = float(cur_T * cur_eff_B) / base_bt
                    stage_steps = 0
                    stage_micro_steps = 0
                    stage_start_s = elapsed_s

                    # Hot-mount zero-copy `extra_curated` at `S1->S2` or anneal `(1.0, 0.0, 0.0)` at `S2->S3`
                    if extra_pending and not extra_mounted:
                        if rank == 0:
                            try:
                                if extra_builder is None:
                                    ext_pkg = ("failed", "no_builder")
                                else:
                                    ext_res, ext_s, ext_err = extra_builder.try_join(
                                        max_wait_s=(15.0 if smoke_mode else 2.5), force_kill=False
                                    )
                                    if (
                                        ext_res is not None
                                        and int(ext_res.get("total_docs", 0)) > 0
                                        and int(ext_res.get("total_toks", 0)) > 0
                                    ):
                                        em = np.load(ext_res["meta_path"])
                                        ext_pkg = (
                                            "mounted",
                                            str(ext_res["u16_path"]),
                                            str(ext_res["u8_path"]),
                                            int(ext_res["total_toks"]),
                                            em["rel_offs"],
                                            em["prompt_hashes"],
                                            em["sess_hashes"],
                                            em["repo_hashes"],
                                            em["tiers"],
                                            ext_res,
                                        )
                                    elif ext_err == "running":
                                        ext_pkg = ("running", round(ext_s, 2))
                                    else:
                                        ext_pkg = ("failed", f"{ext_err or 'empty_extra'}@{ext_s:.1f}s")
                            except Exception as _ej_exc:
                                traceback.print_exc()
                                ext_pkg = ("failed", f"mount_exc:{type(_ej_exc).__name__}:{_ej_exc}")
                        else:
                            ext_pkg = None
                        if use_ddp:
                            ej_box = [ext_pkg]
                            dist.broadcast_object_list(ej_box, src=0)
                            ext_pkg = ej_box[0]
                        if ext_pkg[0] == "mounted":
                            try:
                                _, ex_u16_p, ex_u8_p, ex_tot_toks, ex_rel_offs, ex_ph, ex_sh, ex_rh, ex_tiers, ex_info = ext_pkg
                                ext_toks_mm = np.memmap(ex_u16_p, dtype=np.uint16, mode="r", shape=(int(ex_tot_toks),))
                                ext_cats_mm = np.memmap(ex_u8_p, dtype=np.uint8, mode="r", shape=(int(ex_tot_toks),))
                                toks = EC.DualCorpusView(base_toks, ext_toks_mm)
                                cats_mmap = EC.DualCorpusView(base_cats, ext_cats_mm)
                                if need_arg_csum:
                                    arg_csum_box[0] = build_arg_block_csum(cats_mmap, blk=arg_blk)
                                offs = np.concatenate([base_offs, ex_rel_offs + len(base_toks)], axis=0)
                                prompt_hashes = np.concatenate([base_prompt_hashes, ex_ph])
                                sess_hashes = np.concatenate([base_sess_hashes, ex_sh])
                                if rank == 0:
                                    rng_sh = np.random.default_rng(args.seed + 31337)
                                    ex_shards = rng_sh.integers(0, max(1, eff_shards), size=len(ex_rel_offs), dtype=np.int32)
                                else:
                                    ex_shards = None
                                if use_ddp:
                                    sh_box = [ex_shards]
                                    dist.broadcast_object_list(sh_box, src=0)
                                    ex_shards = sh_box[0]
                                shard_of = np.concatenate([base_shard_of, ex_shards], axis=0)
                                extra_tiers_arr = np.asarray(ex_tiers)
                                extra_rh_arr = np.asarray(ex_rh)
                                extra_mounted = True
                                extra_pending = False
                                extra_summary_log = {
                                    "enabled": True,
                                    "mounted": True,
                                    "builder": {
                                        k: v for k, v in ex_info.items()
                                        if k not in ("u16_path", "u8_path", "meta_path", "out_dir")
                                    },
                                }
                                if rank == 0:
                                    print(f"[extra_mount] {extra_summary_log['builder']}", flush=True)
                                if _apply_extra_stage_plan(cur_stage_idx):
                                    epoch_cache.clear()
                                    ep_next, frac_next = 0, 0.0
                            except Exception as _mnt_exc:
                                traceback.print_exc()
                                toks, cats_mmap, offs = base_toks, base_cats, base_offs
                                arg_csum_box[0] = base_arg_csum
                                prompt_hashes, sess_hashes, shard_of = base_prompt_hashes, base_sess_hashes, base_shard_of
                                extra_mounted = False
                                extra_pending = False
                                extra_summary_log = {"enabled": True, "mounted": False, "mount_err": repr(_mnt_exc)}
                        elif ext_pkg[0] == "running":
                            if rank == 0:
                                print(f"[extra_mount] still_running elapsed={ext_pkg[1]}s", flush=True)
                        else:
                            extra_pending = False
                            extra_summary_log = {"enabled": True, "mounted": False, "error": ext_pkg[1]}
                            if rank == 0:
                                print(f"[extra_mount] fallback_primary reason={ext_pkg[1]}", flush=True)
                    elif extra_mounted:
                        if _apply_extra_stage_plan(cur_stage_idx):
                            epoch_cache.clear()
                            ep_next, frac_next = 0, 0.0

                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                        start_ep=ep_next, start_frac=frac_next,
                    )
                    if rank == 0:
                        print(
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} ga={cur_ga} "
                            f"bm={cur_batch_mult:.2f} extra_mounted={extra_mounted} (cursor ep={ep_next}, frac={frac_next:.3f})",
                            flush=True,
                        )

        # 10. Cleanly stop background loader + free training CE/MTP workspaces before OOS tournament
        loader.stop()
        loader = None
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train_done = max(0.0, float(clock.total()) - member_clock0) if rank == 0 else elapsed_s

        del ce_ws
        if mtp_ws is not None:
            del mtp_ws
        if mtp_mod is not None:
            del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 11. ZeRO-1 `{raw_final, swa_*, pema_*}` OOS tournament on disjoint unseen-repo `val_tourney_docs`
        model.eval()
        opt.sync_fp32_to_model(use_ema=False)
        ema_steps_n = int(getattr(opt, "_ema_steps", 0))
        pema_steps_n = int(getattr(opt, "_pema_steps", 0))
        swa_info = {
            "enabled": False,
            "winner": "raw_final",
            "ema_updates": ema_steps_n,
            "pema_updates": pema_steps_n,
        }
        if val_tourney_docs:
            t_sw0 = time.perf_counter()
            max_w_ev = 1 if smoke_mode else 2
            bpb_final = eval_static_val_bpb(
                model, ctok, base_toks, base_cats, base_offs, val_tourney_docs,
                fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                max_windows=max_w_ev,
            )
            cand_scores = {"raw_final": round(bpb_final, 6)}
            best_bpb = bpb_final
            winner = "raw_final"
            win_spec = (False, 0.0, 0.0, "swa")

            cands = []
            if args.ema_enable and ema_steps_n > 0:
                cands.append(("swa_chord", (True, 0.0, 0.0, "swa")))
                if args.ema_sphere:
                    cands.extend([
                        ("swa_half_sphere", (True, 0.5, 0.0, "swa")),
                        ("swa_sphere", (True, 1.0, 0.0, "swa")),
                        ("swa_blend50", (True, 1.0, 0.5, "swa")),
                    ])
            if args.pema_enable and pema_steps_n > 0:
                cands.append(("pema_chord", (True, 0.0, 0.0, "pema")))
                if args.ema_sphere:
                    cands.extend([
                        ("pema_sphere70", (True, 0.7, 0.0, "pema")),
                        ("pema_sphere100", (True, 1.0, 0.0, "pema")),
                    ])

            for c_name, c_spec in cands:
                u_ema, s_frac, b_raw, e_src = c_spec
                opt.sync_fp32_to_model(
                    use_ema=u_ema, sphere_reproject=s_frac, blend_final=b_raw, ema_source=e_src
                )
                c_bpb = eval_static_val_bpb(
                    model, ctok, base_toks, base_cats, base_offs, val_tourney_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev,
                )
                cand_scores[c_name] = round(c_bpb, 6)
                if c_bpb < best_bpb and c_bpb < bpb_final - 1e-4:
                    best_bpb = c_bpb
                    winner = c_name
                    win_spec = c_spec

            # Synchronize winning weights across all ranks
            opt.sync_fp32_to_model(
                use_ema=win_spec[0], sphere_reproject=win_spec[1], blend_final=win_spec[2], ema_source=win_spec[3]
            )
            swa_info = {
                "enabled": winner != "raw_final",
                "winner": winner,
                "ema_updates": ema_steps_n,
                "pema_updates": pema_steps_n,
                "bpb_final": round(bpb_final, 6),
                "best_bpb": round(best_bpb, 6),
                "gain": round(bpb_final - best_bpb, 6),
                "candidates": cand_scores,
                "tourney_s": round(time.perf_counter() - t_sw0, 2),
            }
            if rank == 0:
                print(f"[swa_tourney] {swa_info}", flush=True)
            val_curve.append({
                "frac": 1.0,
                "step": int(step),
                "tokens_b": round(total_tokens / 1e9, 4),
                "clock_s": round(t_train_done, 1),
                "val_bpb": round(best_bpb, 6),
                "winner": winner,
            })

        del opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Fold Bilateral DualSurface composition into `embed.weight` & `lm_head.weight` (`0` inference overhead)
        model.fold_surface_rows()

        # Disjoint unseen-repo `lm_head` temperature `tau*` calibration (`1/tau*` folded into `lm_head.weight`)
        temp_cal_info = {"enabled": False}
        if args.cal_head_temp and val_temp_docs:
            temp_cal_info = calibrate_head_temp_fast(
                model, ctok, base_toks, base_cats, base_offs, val_temp_docs,
                fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                smoke_mode=smoke_mode,
            )

        # Optional unseen-repo holdout window export for cross-family ensemble OOS calibration (strictly `/data/train`!)
        if args.save_cal_dir and val_temp_docs:
            try:
                os.makedirs(args.save_cal_dir, exist_ok=True)
                if rank == 0:
                    cal_docs = []
                    for d_i in val_temp_docs:
                        slo, shi = int(base_offs[d_i, 0]), int(base_offs[d_i, 1])
                        if shi > slo + 2:
                            rid = int(repo_ids[d_i]) if (repo_ids is not None and d_i < len(repo_ids)) else int(d_i)
                            cal_docs.append((
                                np.asarray(base_toks[slo:shi], dtype=np.int32).copy(),
                                np.asarray(base_cats[slo:shi], dtype=np.uint8).copy(),
                                rid,
                            ))
                    torch.save({"docs": cal_docs, "seq_len": int(T_final), "bos_id": int(ctok.bos_id), "eos_id": int(ctok.eos_id)}, os.path.join(args.save_cal_dir, "cal_holdout.pt"))
            except Exception:
                import traceback as _tb
                _tb.print_exc()

        # 12. KNOWN_FAILURES.md #2: Barrier + destroy_process_group BEFORE rank-0 checkpoint save & tmpfs cleanup!
        if use_ddp and dist.is_initialized():
            dist.barrier()
            if not args.keep_ddp_alive:
                dist.destroy_process_group()

        save_err = None
        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(args.out, str(args.weights_file)))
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
                        "retok_s": round(retok_stats["retok_s"], 2),
                        "pretag_s": round(pretag_s, 2),
                        "meta_s": round(meta_s, 2),
                        "triton_attn": bool(M._HAS_TRITON),
                        "smem_ce": bool(smem_ok),
                        "conj_stats": conj_stats,
                        "selection": sel_stats,
                        "extra_curated": extra_summary_log,
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                        "stages": stage_log,
                        "swa": swa_info,
                        "temp_cal": temp_cal_info,
                        "val_curve": val_curve,
                        "step_curve": step_curve,
                    },
                }
                with open(os.path.join(args.out, str(args.cfg_file)), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                print(
                    f"[done] Inkling2Mini steps={step} total_toks={total_tokens/1e9:.3f}B "
                    f"clock={t_train_done:.1f}s wall={time.perf_counter()-t_wall0:.1f}s "
                    f"swa={swa_info.get('winner')} temp_cal={temp_cal_info.get('best_tau', 1.0)}",
                    flush=True,
                )
            except Exception as _se:
                traceback.print_exc()
                save_err = repr(_se)
        if args.keep_ddp_alive and use_ddp and dist.is_initialized():
            _se_box = [save_err]
            dist.broadcast_object_list(_se_box, src=0)
            save_err = _se_box[0]
        if save_err is not None:
            raise RuntimeError(f"rank-0 Inkling2 save failed: {save_err}")
    finally:
        if loader is not None:
            loader.stop()
        if extra_builder is not None:
            try:
                extra_builder.close(rank=rank)
            except Exception:
                pass
        if meta_scanner is not None:
            try:
                meta_scanner.close()
            except Exception:
                pass
        if (not reused_retok_dir) and (not retok_manifest_saved):
            _cleanup_retok_dir(retok_tmp_dir, rank)
        if (not args.keep_ddp_alive) and use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()


