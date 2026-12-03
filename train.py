"""[A][60m] Wide Unlooped 1-Pass Inkling 2 Mini (`12L x 1536D, I=4608, H=24/KV=4, block=3, ar_reset=0`) + `BoundFull[L3, L9]` + `HoloDual` (`4`-Rate `<eos>`-Isolated Causal EMA Carrier) + Orthonormal DCT-II Split-Band Hopper FA3 (`near=64, freqs=32`) + Fused `x0_mlp_gate(0.08)` + Zero-Copy Strided `Canon-D SwiGLU` + Learnable `SublayerScale(2.0, 0.5)` + `BurstClamp` `lm_head.bias` + `ArgsOnly-LSE0` + Dynamic 9-Subset `ExtraCurated` + Power-2 QMC `<tool_args>` Windowing + Re-Origined `PEMA(3.50)` / `Tilt-SWA` + 2-Fold Blind OOF `Post-ID Tau` Calibration (`sr-12/exp10-a60m-inkling2-wide12-holo-qmcwin-posttau`).
"""
import os
import tempfile

# Force per-rank /tmp JIT + temp dirs BEFORE `import torch` / `triton` (`nanotb/394` overlay EPERM fix)
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
_jit_tmp = f"{_jit_root}/tmp"
for _d in (_jit_root, _jit_tmp, f"{_jit_root}/triton", f"{_jit_root}/inductor", f"{_jit_root}/torch_ext"):
    os.makedirs(_d, mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = _jit_tmp
os.environ["TEMP"] = _jit_tmp
os.environ["TMP"] = _jit_tmp
tempfile.tempdir = _jit_tmp
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import collections
import datetime
import glob
import gzip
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

import numpy as np
import torch
import torch._dynamo
import torch.distributed as dist
import torch.nn.functional as F

torch._dynamo.config.recompile_limit = 64

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
import extra_curated as EC
from fast_prep import AtomicThinkMixin, PackedDecodeMixin, encode_array
import lexical as LEX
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
    rm_flags := re.MULTILINE,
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
    ap.add_argument("--lr_mult", type=float, default=0.86)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)

    # Wide-12L Unlooped 1-Pass Inkling 2 Mini Trunk (`12L x 1536D, I=4608, H=24, KV=4, block=3, ar_reset=0`)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1536)
    ap.add_argument("--inter", type=int, default=4608)
    ap.add_argument("--heads", type=int, default=24)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--full_attn_every", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--sconv_kernel_size", type=int, default=4)
    ap.add_argument("--mlp_gate_cap", type=float, default=4.0)
    ap.add_argument("--mlp_up_cap", type=float, default=25.0)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=9)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=3)
    ap.add_argument("--ar_reset_boundary", type=int, default=0)
    ap.add_argument("--msar_every", type=int, default=0)
    ap.add_argument("--grad_ckpt", type=int, default=0)
    ap.add_argument("--unckpt_full_loop", type=int, default=1)
    ap.add_argument("--emb_sqrtD", type=int, default=1)
    ap.add_argument("--embed_init_std", type=float, default=0.0)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--ve_layers", type=str, default="")
    ap.add_argument("--ve_init_scale", type=float, default=0.0)
    ap.add_argument("--ve_gate_init_bias", type=float, default=-1.5)
    ap.add_argument("--ve_complementary", type=int, default=1)
    ap.add_argument("--lexmix_mode", type=str, default="none")
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--use_holo_dual", type=int, default=1)
    ap.add_argument("--use_x0_mlp_gate", type=int, default=1)
    ap.add_argument("--x0_mlp_gate_init", type=float, default=0.08)
    ap.add_argument("--use_hydra_source", type=int, default=0)
    ap.add_argument("--use_boundary_msar", type=int, default=0)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--canon_d_gain", type=float, default=3.0)
    ap.add_argument("--use_xsa_full", type=int, default=0)
    ap.add_argument("--attn_sub_scale", type=float, default=2.0)
    ap.add_argument("--mlp_sub_scale", type=float, default=0.5)
    ap.add_argument("--learnable_sub_scale", type=int, default=1)
    ap.add_argument("--use_split_band_attn", type=int, default=1)
    ap.add_argument("--use_fourier_attn", type=int, default=1)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--logit_softcap", type=int, default=0)
    ap.add_argument("--use_head_bias", type=int, default=1)
    ap.add_argument("--head_bias_wd", type=float, default=0.02)
    ap.add_argument("--head_bias_lr_scale", type=float, default=1.0)
    ap.add_argument("--disp_mode", type=str, default="pos_excess")
    ap.add_argument("--disp_d0", type=float, default=2.0)
    ap.add_argument("--disp_kappa", type=float, default=3.0)
    ap.add_argument("--use_logit_bias", type=int, default=1)
    ap.add_argument("--logit_bias_rb", type=float, default=0.50)
    ap.add_argument("--logit_bias_mass_per_tok", type=float, default=8.0)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--fast_adam_lr_scale", type=float, default=2.0)

    # Constant-`N_loc` Progressive Context + Runtime 9-Subset `<data>/train/extra` Schedule + Linear WSD
    ap.add_argument("--prog_2stage", type=int, default=1)
    ap.add_argument("--prog_3stage", type=int, default=0)
    ap.add_argument("--use_extra", type=int, default=1)
    ap.add_argument("--extra_min_primary_pass", type=float, default=0.0)
    ap.add_argument("--extra_max_toks", type=int, default=650_000_000)
    ap.add_argument("--extra_f_base", type=float, default=0.48)
    ap.add_argument("--extra_f_t0", type=float, default=0.32)
    ap.add_argument("--extra_f_t1", type=float, default=0.20)
    ap.add_argument("--extra_repo_alpha", type=float, default=0.25)
    ap.add_argument("--stage1_end", type=float, default=0.18)
    ap.add_argument("--stage2_end", type=float, default=0.75)
    ap.add_argument("--aux_ramp_start", type=float, default=0.18)
    ap.add_argument("--aux_ramp_end", type=float, default=0.72)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--embed_wd", type=float, default=0.04)
    ap.add_argument("--adamc_wd", type=int, default=1)

    # Repo-Stratified PPS + Golden-Ratio QMC Power-2 `<tool_args>` Windowing + Orphan Damping
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--win_arg_gamma", type=float, default=2.0)
    ap.add_argument("--win_arg_alpha", type=float, default=0.02)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.80)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.18)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=360.0)

    # MacroTikTok Repo-Stratified Fast BPE Tokenizer (`V=32,768`) + SystemBodyMacro
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=3400)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=56.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--sys_body_macros", type=int, default=64)
    ap.add_argument("--retok_max_s", type=float, default=200.0)

    # 9-Category Loss Weights + HomoConj-CE (TF-MTP disabled by default: `mtp2_weight=0.0, mtp3_weight=0.0`)
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_rep", type=float, default=0.96)
    ap.add_argument("--w_ant_src", type=float, default=0.42)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--ctx_homo_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.76)
    ap.add_argument("--mtp2_weight", type=float, default=0.0)
    ap.add_argument("--mtp3_weight", type=float, default=0.0)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--unbiased_mtp", type=int, default=1)

    # 396-CTA BF16 SMEM CE + Post-Extra PEMA(3.50) / Frobenius-Sphere SWA + 2-Fold OOF Post-ID Tau
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_wide_start", type=float, default=0.78)
    ap.add_argument("--swa_tail_start", type=float, default=0.89)
    ap.add_argument("--swa_tilt_start", type=float, default=0.78)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gamma", type=float, default=3.50)
    ap.add_argument("--swa_every", type=int, default=2)
    ap.add_argument("--temp_calib", type=int, default=1)
    ap.add_argument("--post_id_tau", type=int, default=1)
    ap.add_argument("--val_docs", type=int, default=32)
    ap.add_argument("--curve_every_steps", type=int, default=0)
    ap.add_argument("--test_extra_pass", type=int, default=0)
    ap.add_argument("--target_train_wall", type=float, default=3485.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)

    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    args.ema_enable = int(args.swa_enable)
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


# ----------------------------------------------------------------------- runtime-adaptive MacroTikTok fitting & retok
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


class _BaseSourceDecoder:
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


class SourceDecoder(PackedDecodeMixin, _BaseSourceDecoder):
    pass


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


def fit_macro_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = M.MACRO_BPE_PAT,
    exclude_src_set=None,
    slice_toks: int = 4096,
    max_mb: float = 76.0,
    tc_frac: float = 0.10,
    sys_body_macros: int = 0,
    extra_root: str = "",
) -> M.MacroTikTok:
    """Fits a lossless MacroTikTok byte-level BPE tokenizer across full repo breadth on `--data/train` ONLY.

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

    max_sys = max(0, int(sys_body_macros))
    n_bpe = max(256, int(target_vocab) - len(specials) - max_sys)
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

    sys_list = []
    if max_sys > 0:
        sys_counts = collections.Counter()
        n_sys_scan = min(len(avail), 1024)
        scan_idxs = [avail[int(i)] for i in np.linspace(0, len(avail) - 1, n_sys_scan, dtype=np.int64)]
        for idx in scan_idxs:
            slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            if shi - slo <= 16:
                continue
            head_s, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 4096))
            if not head_s:
                continue
            bos_str = "<|begin_of_text|>"
            st = len(bos_str) if head_s.startswith(bos_str) else 0
            if head_s.startswith(M.SYSTEM_HEADER, st):
                sb = st + len(M.SYSTEM_HEADER)
                end_e = head_s.find("<|eot_id|>", sb, sb + 32780)
                if end_e >= 0:
                    body = head_s[sb:end_e]
                    if 128 <= len(body) <= 32768 and all(sp not in body for sp in specials):
                        sys_counts[body] += 1
        min_sys_cnt = max(3, n_sys_scan // 128)
        if extra_root and os.path.isdir(extra_root):
            try:
                for ent in sorted(os.listdir(extra_root)):
                    sub_p = os.path.join(extra_root, ent)
                    if not os.path.isdir(sub_p):
                        continue
                    gz_files = sorted(fn for fn in os.listdir(sub_p) if fn.endswith(".jsonl.gz"))
                    if not gz_files:
                        continue
                    sub_counts = collections.Counter()
                    with gzip.open(os.path.join(sub_p, gz_files[0]), "rt", encoding="utf-8", errors="replace") as gz_f:
                        for l_idx, line in enumerate(gz_f):
                            if l_idx >= 24:
                                break
                            try:
                                obj = json.loads(line)
                            except Exception:
                                continue
                            txt = obj.get("text") if isinstance(obj, dict) else None
                            if not isinstance(txt, str):
                                msgs = obj.get("messages") if isinstance(obj, dict) else None
                                if isinstance(msgs, list) and msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
                                    sb_txt = msgs[0].get("content")
                                    if isinstance(sb_txt, str) and 128 <= len(sb_txt) <= 32768 and all(sp not in sb_txt for sp in specials):
                                        sub_counts[sb_txt] += 1
                                continue
                            bos_str = "<|begin_of_text|>"
                            st = len(bos_str) if txt.startswith(bos_str) else 0
                            if txt.startswith(M.SYSTEM_HEADER, st):
                                sb = st + len(M.SYSTEM_HEADER)
                                end_e = txt.find("<|eot_id|>", sb, sb + 32780)
                                if end_e >= 0:
                                    body = txt[sb:end_e]
                                    if 128 <= len(body) <= 32768 and all(sp not in body for sp in specials):
                                        sub_counts[body] += 1
                    for body, cnt in sub_counts.items():
                        if cnt >= 3:
                            sys_counts[body] += max(min_sys_cnt, cnt * 4)
            except OSError:
                pass
        for body, cnt in sys_counts.most_common(max_sys):
            if cnt >= min_sys_cnt and nxt < int(target_vocab):
                sys_list.append((nxt, body))
                nxt += 1

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    bos_id = special_map["<|begin_of_text|>"]
    eos_id = special_map["<|end_of_text|>"]
    ctok = M.MacroTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
        system_bodies=sys_list,
    )

    for s in texts[:min(8, len(texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "MacroTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "MacroTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "MacroTikTok token_offsets boundary mismatch!"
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
    ctok: M.MacroTikTok,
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


# --------- exact 9-category escape-aware prequential + hindsight antecedent tagger (`merged_cats.u8`)
class _BaseToolArgsTokenTagger:
    """Exact byte-level + escape-aware 2-gram 9-category classifier operating on MacroTikTok uint16 slices.

    Categories (`0..8`):
      0: `tool_dead`  (<tool_response> tokens never reused in later tool_args)
      1: `sys`        (system header/prompt)
      2: `user`       (user prompt)
      3: `think_dead` (<think> tokens never reused in later tool_args)
      4: `reply`      (assistant natural-language reply outside <think>/<tool_call>)
      5: `tc_shell`   (<tool_call> JSON envelope outside arguments payload)
      6: `args_synth` (novel tool_args token whose 2-gram was NOT seen earlier raw or RFC-8259-escaped)
      7: `args_rep`   (repeated tool_args token whose 2-gram WAS seen earlier raw or RFC-8259-escaped)
      8: `ant_src`    (<tool_response> or <think> antecedent token matched by a strictly later tool_args 2-gram)
    """

    def __init__(self, tok: M.MacroTikTok):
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

    # Preserve both repo-power balance AND intra-repo resolved/primary weighting (`GROUP_B.md` §4.1):
    # dividing by `mean_q[repo_ids]` inverted `res0_rel` across repos of unequal resolve rate.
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

    exp_kept_toks = float(np.sum(p_inc.astype(np.float64) * eff_L_train))
    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(exp_kept_toks / 1e9, 4),
        "exp_kept_toks": int(round(exp_kept_toks)),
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


def build_arg_win_cdf_cache(
    cats,
    offs: np.ndarray,
    T: int,
    ctx_warmup: int = 128,
    gamma: float = 2.0,
    alpha: float = 0.02,
    stride: int = 8,
) -> dict[int, np.ndarray]:
    """Precomputes per-session `>T` window CDFs proportional to `(f_args(w) + alpha)^gamma` in ~40ms (`O(n/stride)`)."""
    if cats is None or float(gamma) <= 0.0 or len(offs) == 0:
        return {}
    S = max(1, int(T) // 2)
    warm = min(max(0, int(ctx_warmup)), int(T) // 4)
    st = max(1, int(stride))
    gam = float(gamma)
    alp = max(1e-6, float(alpha))
    out: dict[int, np.ndarray] = {}
    lens = offs[:, 1] - offs[:, 0]
    long_idxs = np.flatnonzero(lens > int(T))
    for s_idx in long_idxs:
        si = int(s_idx)
        slo = int(offs[si, 0])
        shi = int(offs[si, 1])
        n = shi - slo
        n_win = (n - int(T) + S - 1) // S + 1
        if n_win <= 1:
            continue
        sub = np.asarray(cats[slo:shi][::st], dtype=np.uint8)
        m = len(sub)
        if m <= 0:
            continue
        ps = np.empty(m + 1, dtype=np.int32)
        ps[0] = 0
        np.cumsum(((sub == 6) | (sub == 7)).astype(np.int32), out=ps[1:])
        wts = np.empty(n_win, dtype=np.float64)
        for w in range(n_win):
            if w == 0:
                w_lo, w_hi = 0, int(T)
            elif w == n_win - 1:
                w_lo, w_hi = (n - int(T)) + warm, n
            else:
                base_lo = w * S
                w_lo, w_hi = base_lo + warm, base_lo + int(T)
            i0 = min(m, (w_lo + st - 1) // st)
            i1 = min(m, max(i0, (w_hi + st - 1) // st))
            denom = max(1, i1 - i0)
            f_w = float(ps[i1] - ps[i0]) / float(denom)
            wts[w] = (f_w + alp) ** gam
        tot_w = float(wts.sum())
        if tot_w > 0.0:
            cdf = np.cumsum(wts) / tot_w
            cdf[-1] = 1.0
            out[si] = cdf
    return out


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    win_cdf_map: dict[int, np.ndarray] | None = None,
):
    """Packs `<=T` sessions intact and `>T` sessions via Golden-Ratio QMC Power-2 `<tool_args>` 1-Window FFD (`L=T, S=T//2`)."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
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
        elif one_win_per_sess:
            n_win = (n - T + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            cdf_s = win_cdf_map.get(s_idx) if win_cdf_map is not None else None
            if cdf_s is not None and len(cdf_s) == n_win:
                u0 = ((hv & 0xFFFFFFFF) + 0.5) / 4294967296.0
                u = (u0 + float(epoch) * PHI) % 1.0
                w = min(n_win - 1, int(np.searchsorted(cdf_s, u, side="right")))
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
    win_cdf_map: dict[int, np.ndarray] | None = None,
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
                win_cdf_map=win_cdf_map,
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
                        win_cdf_map=win_cdf_map,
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


# --------------------- Clock-Fraction Linear WSD + SDE Critical-Batch Scaling + Target Annealing
def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 40,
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
    """Continuous clock-fraction linear WSD + smooth SDE critical-batch compensation + target annealing + MomCooldown."""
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
            ids_body = encode_array(ctok, s) if s else ()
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
    k_aux_fit: int,
    k_val: int,
    seed: int,
    seq_len: int,
    prev_fit=None,
    prev_val=None,
):
    """Selects (or refines on metadata hot-swap) strictly repo-disjoint `aux_fit_docs`, `val_eval_docs`, and `train_excl`."""
    n = len(offs)
    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)

    if prev_fit is None and prev_val is None:
        k_tot = max(0, int(k_aux_fit) + int(k_val))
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
        fit_docs = sorted(fit_cands[:int(k_aux_fit)])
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
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU/RAM (`static-root-source`)."""
    global _FUSED_SETUP_CTX
    sub_train = os.path.join(args.data, "train")
    train_dir = sub_train if os.path.isfile(os.path.join(sub_train, "tokens.bin")) else args.data
    tok_src_path = M.resolve_tokenizer_path(os.path.join(train_dir, "tokenizer.json"), train_dir)
    ready_flag = os.path.join(args.out, "_setup_ready.json")

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        if os.path.exists(ready_flag):
            try:
                os.unlink(ready_flag)
            except OSError:
                pass
        try:
            src_toks, src_offs = load_source_tokens(train_dir)
            src_dec = SourceDecoder(tok_src_path)
            # 1. Launch `/usr/bin/gzip -dc` streaming metadata scanner IMMEDIATELY in background
            meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)

            # 2. Fit MacroTikTok BPE + SystemBodyMacro across all 96 CPU cores (scanning primary + extra system bodies)
            t_tok0 = time.perf_counter()
            pre_hold_src = set()
            if args.ema_enable and len(src_offs) >= 128:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(len(src_offs), size=min(128, len(src_offs) // 8), replace=False)
                pre_hold_src = set(int(x) for x in cand_pool)
            extra_root_disc = EC.resolve_extra_root(args.data) if int(args.use_extra) else ""
            ctok = fit_macro_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=args.target_vocab,
                fit_docs=args.tok_fit_docs,
                seed=args.seed,
                exclude_src_set=pre_hold_src,
                slice_toks=args.tok_fit_slice_toks,
                max_mb=args.tok_fit_max_mb,
                tc_frac=args.tok_fit_tc_frac,
                sys_body_macros=args.sys_body_macros,
                extra_root=extra_root_disc,
            )
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            t_tok_fit = time.perf_counter() - t_tok0

            # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 9-cat pretag + hashes`
            t_retok0 = time.perf_counter()
            tagger = ToolArgsTokenTagger(ctok)
            n_total = len(src_offs)
            n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
            max_w_env = int(os.environ.get("NANOTB_MAX_WORKERS", "64"))
            n_workers = min(max_w_env, max(1, n_cpu - 2))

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
                    encode_array(ctok, s_cal)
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
        except BaseException as exc:
            traceback.print_exc()
            try:
                err_flag = ready_flag + f".tmp.{os.getpid()}"
                with open(err_flag, "w", encoding="utf-8") as f_rf:
                    json.dump({"ts": time.time(), "error": repr(exc)}, f_rf)
                os.replace(err_flag, ready_flag)
            except Exception:
                pass
            raise
    else:
        src_toks = src_offs = src_dec = None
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
        t_tok_fit = float(ready_info["tok_fit_s"])
        ctok = M.MacroTikTok.load(os.path.join(args.out, "custom_tok.json"))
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
                        self.q.put(item, timeout=0.2)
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


def pick_seen_eval_docs(offs: np.ndarray, train_excl_set: set, k_seen: int, seed: int, seq_len: int) -> list[int]:
    """Selects `k_seen` stratified in-training sessions (never in `train_excl_set`, capped at `<= 2*seq_len` so eval is fast)
    for live `train_seen_bpb` vs `val_unseen_bpb` generalization-gap tracking.
    """
    if k_seen <= 0 or len(offs) == 0:
        return []
    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    cands = [
        i for i in range(len(offs))
        if (i not in train_excl_set) and (256 <= int(lens[i]) <= max(2048, 2 * int(seq_len)))
    ]
    if len(cands) < k_seen:
        cands = [i for i in range(len(offs)) if (i not in train_excl_set) and int(lens[i]) >= 64]
    if not cands:
        return []
    rng = np.random.default_rng((int(seed), 654321))
    if len(cands) <= k_seen:
        return sorted(int(x) for x in cands)
    cands_sorted = sorted(cands, key=lambda i: int(lens[i]))
    picks = []
    for b_i in range(k_seen):
        lo = (b_i * len(cands_sorted)) // k_seen
        hi = max(lo + 1, ((b_i + 1) * len(cands_sorted)) // k_seen)
        picks.append(int(cands_sorted[int(rng.integers(lo, hi))]))
    return sorted(set(picks))


@torch.no_grad()
def eval_trunk_bpb(
    model,
    ctok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    eval_docs,
    rank: int,
    world: int,
    pad_len: int,
    W_head: torch.Tensor | None = None,
    num_passes: int | None = None,
    inv_temps: tuple[float, ...] | None = None,
    alpha_bs: tuple[float, ...] | None = None,
    split_oof: bool = False,
):
    """Window-balanced, exact-unpadded distributed `tool_args` BPB (`cats in {6, 7}`) under `M.uncompiled_blocks()`.
    - Shards individual `(doc, lo, hi)` windows across ranks via longest-first min-heap.
    - Runs unpadded `[0 : L_w]` windows inside `M.uncompiled_blocks()` (preserving warm Inductor training graphs with
      zero variable-shape recompiles and zero dummy-`eos_id` `cu_seqlens` bloat; SM90 Triton/FA3/cuBLAS kernels still run directly).
    - Optionally evaluates a 2D `(inv_temp, alpha_b)` decoupled-prior readout grid in a single `model.hidden` pass with
      2-fold OOF (`even` vs `odd` holdout doc index) split statistics (`split_oof=True`).
    """
    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    use_softcap = bool(model.c.get("logit_softcap", False))
    if W_head is not None:
        W = W_head
    elif getattr(model, "head_surface_rows", None) is not None and model.head_surface_rows.numel() > 0:
        W = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
    else:
        W = model.lm_head.weight

    sorted_unique_docs = sorted(set(int(d) for d in eval_docs))
    doc_fold = {d: (idx & 1) for idx, d in enumerate(sorted_unique_docs)}

    # 1. Enumerate all windows across `eval_docs` deterministically on all ranks & balance by window length
    windows = []
    for doc in eval_docs:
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
            cats_win = cats[slo + lo + score_from : slo + hi]
            if np.any((cats_win == 6) | (cats_win == 7)):
                L_w = hi - lo
                windows.append((L_w, int(doc), slo + lo, slo + hi, score_from))
            if hi >= n:
                break
            prev_hi = hi
            lo += S

    windows.sort(key=lambda x: (-x[0], x[1], x[2]))
    if device.type == "cpu" and len(windows) > max(2, 2 * world):
        w_f0 = [w for w in windows if doc_fold.get(int(w[1]), 0) == 0][: max(1, world)]
        w_f1 = [w for w in windows if doc_fold.get(int(w[1]), 0) == 1][: max(1, world)]
        windows = w_f0 + w_f1
    heap = [(0, r_i) for r_i in range(max(1, world))]
    heapq.heapify(heap)
    my_windows = []
    for item in windows:
        cost_r, r_i = heapq.heappop(heap)
        if r_i == rank:
            my_windows.append(item)
        L_w = item[0]
        heapq.heappush(heap, (cost_r + L_w * L_w, r_i))

    was_training = model.training
    model.eval()
    t_grid = tuple(float(x) for x in inv_temps) if inv_temps is not None else (1.0,)
    eff_b_raw = model.effective_logit_bias()
    lb_prior = (
        model.logit_bias.to(device=device, dtype=torch.float32)
        if (getattr(model, "logit_bias", None) is not None and model.logit_bias.numel() > 0)
        else None
    )
    eff_b_eval = eff_b_raw.detach().to(device=device, dtype=torch.float32) if eff_b_raw is not None else None
    b_res_eval = (eff_b_eval - lb_prior) if (eff_b_eval is not None and lb_prior is not None) else eff_b_eval
    pit_eval = (
        model.post_id_inv_tau.detach().to(device=device, dtype=torch.float32)
        if (getattr(model, "post_id_inv_tau", None) is not None and model.post_id_inv_tau.numel() > 0)
        else None
    )
    a_grid = tuple(float(x) for x in alpha_bs) if (alpha_bs is not None and (lb_prior is not None or eff_b_eval is not None)) else (1.0,)
    grid_pairs = [(iv, ab) for iv in t_grid for ab in a_grid]
    n_g = len(grid_pairs)
    nlls_f0 = [0.0] * n_g
    nlls_f1 = [0.0] * n_g
    bytes_f0 = 0
    bytes_f1 = 0

    with torch.no_grad(), M.uncompiled_blocks():
        for L_w, doc_id, a_lo, a_hi, score_from in my_windows:
            ids_np = np.asarray(toks[a_lo:a_hi], dtype=np.int64)
            cats_np = np.asarray(cats[a_lo:a_hi], dtype=np.uint8)
            arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
            if not np.any(arg_mask):
                continue
            q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)

            ids = torch.from_numpy(ids_np.copy()).to(device)
            cu, mx = M.doc_boundaries(ids[None], eos_id=eos_id)
            h = model.hidden(ids, cu, mx, num_passes=num_passes)[:L_w]

            q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
            prev_ids = torch.from_numpy(ids_np[q_pos_np]).to(device=device, dtype=torch.long)
            tgt = torch.from_numpy(ids_np[q_pos_np + 1]).to(device=device, dtype=torch.long)
            W_dt = W.to(h.dtype)
            fold = doc_fold.get(int(doc_id), 0)
            tgt_nlls = nlls_f0 if fold == 0 else nlls_f1
            for c0 in range(0, len(q_ix), 1024):
                qc = q_ix[c0 : c0 + 1024]
                pc = prev_ids[c0 : c0 + 1024]
                tc = tgt[c0 : c0 + 1024]
                raw_z = (h.index_select(0, qc) @ W_dt.t()).float()
                if pit_eval is not None:
                    raw_z = raw_z * pit_eval.index_select(0, pc)[:, None]
                g_i = 0
                for iv in t_grid:
                    z_scaled = raw_z * iv if iv != 1.0 else raw_z
                    if use_softcap:
                        z_scaled = M.softcap_logits(z_scaled)
                    for ab in a_grid:
                        if lb_prior is not None:
                            b_cur = lb_prior * ab if ab != 1.0 else lb_prior
                            if b_res_eval is not None:
                                b_cur = b_res_eval + b_cur
                            logits = z_scaled + b_cur
                        elif eff_b_eval is not None:
                            logits = z_scaled + (eff_b_eval * ab if ab != 1.0 else eff_b_eval)
                        else:
                            logits = z_scaled
                        lse = torch.logsumexp(logits, dim=-1)
                        nll = lse - logits.gather(1, tc[:, None])[:, 0]
                        tgt_nlls[g_i] += float(nll.sum().item())
                        g_i += 1
            w_bytes = int(pb_lens[ids_np[q_pos_np + 1]].sum())
            if fold == 0:
                bytes_f0 += w_bytes
            else:
                bytes_f1 += w_bytes

    if was_training:
        model.train()

    stats = torch.tensor(nlls_f0 + nlls_f1 + [float(bytes_f0), float(bytes_f1)], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    b0 = int(round(float(stats[2 * n_g].item())))
    b1 = int(round(float(stats[2 * n_g + 1].item())))
    all_bytes = b0 + b1
    if all_bytes <= 0:
        if split_oof:
            return (grid_pairs, [99.0] * n_g, [99.0] * n_g, [99.0] * n_g), 0
        return ([99.0] * n_g if inv_temps is not None else 99.0), 0
    ln2 = math.log(2.0)
    bpbs_all = [((float(stats[i].item()) + float(stats[n_g + i].item())) / ln2) / float(all_bytes) for i in range(n_g)]
    if split_oof:
        bpbs_f0 = [(float(stats[i].item()) / ln2) / float(b0) if b0 > 0 else bpbs_all[i] for i in range(n_g)]
        bpbs_f1 = [(float(stats[n_g + i].item()) / ln2) / float(b1) if b1 > 0 else bpbs_all[i] for i in range(n_g)]
        return (grid_pairs, bpbs_all, bpbs_f0, bpbs_f1), all_bytes
    return (bpbs_all if inv_temps is not None else bpbs_all[0]), all_bytes


def compute_repo_balanced_args_lse0_prior(
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    repo_ids: np.ndarray,
    excl_set: set,
    vocab_size: int,
    eos_id: int,
    rb_exp: float = 0.50,
    mass_per_tok: float = 8.0,
) -> tuple[np.ndarray, dict]:
    """Computes strictly non-holdout `<data>/train` repo-balanced `<tool_args>` (`cats in {6, 7}`) LSE=0 log-marginal prior."""
    t0 = time.perf_counter()
    V = max(1, int(vocab_size))
    n_docs = int(len(offs))
    n_repos = max(1, int(repo_ids.max()) + 1) if len(repo_ids) else 1
    doc_arg_cnt = np.zeros(n_docs, dtype=np.int64)
    for d_i in range(n_docs):
        if d_i in excl_set:
            continue
        slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        if shi_ne - slo < 2:
            continue
        c_s = cats[slo + 1 : shi_ne]
        doc_arg_cnt[d_i] = int(np.count_nonzero((c_s == 6) | (c_s == 7)))

    tot_raw = int(doc_arg_cnt.sum())
    if tot_raw <= 0:
        b_unif = np.full(V, -math.log(float(V)), dtype=np.float32)
        b_t = torch.from_numpy(b_unif)
        b_t = b_t - torch.logsumexp(b_t, dim=0)
        return b_t.numpy(), {"tot_args_toks": 0, "sec": round(time.perf_counter() - t0, 3)}

    repo_mass = np.bincount(repo_ids, weights=doc_arg_cnt.astype(np.float64), minlength=n_repos)
    if float(rb_exp) > 0.0:
        repo_w = np.power(np.maximum(1.0, repo_mass), -float(rb_exp))
    else:
        repo_w = np.ones(n_repos, dtype=np.float64)

    rb_counts = np.zeros(V, dtype=np.float64)
    buf_t, buf_w = [], []
    buf_n = 0
    for d_i in np.flatnonzero(doc_arg_cnt > 0):
        d_i = int(d_i)
        slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        c_s = cats[slo + 1 : shi_ne]
        m_a = (c_s == 6) | (c_s == 7)
        a_toks = np.asarray(toks[slo + 1 : shi_ne][m_a], dtype=np.int64)
        valid = (a_toks >= 0) & (a_toks < V) & (a_toks != eos_id)
        if not np.all(valid):
            a_toks = a_toks[valid]
        if len(a_toks) == 0:
            continue
        w_d = float(repo_w[int(repo_ids[d_i])])
        buf_t.append(a_toks)
        buf_w.append(np.full(len(a_toks), w_d, dtype=np.float64))
        buf_n += len(a_toks)
        if buf_n >= 1_500_000:
            rb_counts += np.bincount(np.concatenate(buf_t), weights=np.concatenate(buf_w), minlength=V)
            buf_t.clear()
            buf_w.clear()
            buf_n = 0
    if buf_t:
        rb_counts += np.bincount(np.concatenate(buf_t), weights=np.concatenate(buf_w), minlength=V)
        buf_t.clear()
        buf_w.clear()

    rb_sum = float(rb_counts.sum())
    if rb_sum > 0.0:
        rb_counts *= float(tot_raw) / rb_sum
    alpha = float(tot_raw) / (float(V) * max(0.5, float(mass_per_tok)))
    p = (rb_counts + alpha) / (float(rb_counts.sum()) + float(V) * alpha)
    b_t = torch.from_numpy(np.log(np.maximum(p, 1e-30)).astype(np.float32))
    b_t = b_t - torch.logsumexp(b_t, dim=0)
    b_np = b_t.numpy()
    stats = {
        "tot_args_toks": tot_raw,
        "rb_exp": round(float(rb_exp), 3),
        "mass_per_tok": round(float(mass_per_tok), 2),
        "min_b": round(float(b_np.min()), 4),
        "max_b": round(float(b_np.max()), 4),
        "lse": round(float(torch.logsumexp(b_t, dim=0).item()), 7),
        "sec": round(time.perf_counter() - t0, 3),
    }
    return b_np, stats


def compute_repo_disp_gate(
    toks: np.ndarray,
    offs: np.ndarray,
    repo_ids: np.ndarray,
    train_excl_set: set[int],
    vocab_size: int,
    rank: int,
    world: int,
    device: torch.device,
    use_ddp: bool,
    d0: float = 2.0,
    kappa: float = 3.0,
) -> tuple[torch.Tensor, dict]:
    """Computes sharded repository document-frequency gate `g_disp[v]` (`BurstClamp-Affine`) in `< 0.15s`."""
    t0 = time.perf_counter()
    V = int(vocab_size)
    df_local = np.zeros(V, dtype=np.int32)
    n_repos = 0
    try:
        repo_groups: dict[int, list[int]] = {}
        for d_i in range(len(offs)):
            if d_i in train_excl_set:
                continue
            r_id = int(repo_ids[d_i]) if d_i < len(repo_ids) else d_i
            lst = repo_groups.get(r_id)
            if lst is None:
                repo_groups[r_id] = [d_i]
            else:
                lst.append(d_i)
        sorted_rids = sorted(repo_groups.keys())
        n_repos = len(sorted_rids)
        my_rids = sorted_rids[rank::max(1, world)]
        seen = np.zeros(V, dtype=bool)
        for r_id in my_rids:
            seen.fill(False)
            for d_i in repo_groups[r_id]:
                slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
                if shi > slo:
                    seen[toks[slo:shi]] = True
            df_local += seen
    except Exception:
        traceback.print_exc(file=sys.stderr)

    df_t = torch.from_numpy(df_local).to(device=device, dtype=torch.int32)
    if use_ddp and world > 1:
        dist.all_reduce(df_t, op=dist.ReduceOp.SUM)
    df_f = df_t.to(dtype=torch.float32)
    if n_repos < 20:
        scale = max(0.05, float(n_repos) / 20.0)
        d0_eff = float(d0) * scale
        kappa_eff = max(0.25, float(kappa) * scale)
    else:
        d0_eff = float(d0)
        kappa_eff = max(0.25, float(kappa))
    excess = torch.clamp(df_f - d0_eff, min=0.0)
    g_disp = excess / (excess + kappa_eff)
    stats = {
        "n_train_repos": int(n_repos),
        "d0_eff": round(d0_eff, 3),
        "kappa_eff": round(kappa_eff, 3),
        "n_zero": int((g_disp <= 1e-6).sum().item()),
        "n_half": int((g_disp >= 0.5).sum().item()),
        "sec": round(time.perf_counter() - t0, 3),
    }
    return g_disp, stats


def _build_token_syntax_classes(ctok) -> np.ndarray:
    """Partitions `0..V-1` into 8 coarse byte-morphology classes for hierarchical Empirical-Bayes `post_id_tau`."""
    V = int(ctok.vocab_size)
    cls = np.full(V, 7, dtype=np.int32)
    spec_ids = set(int(x) for x in ctok.special_tokens.values())
    sys_ids = set(int(mid) for mid, _ in getattr(ctok, "system_bodies", ()))
    json_punct = set(b'{}[]":,<>')
    op_punct = set(b"()+-*/=&|!~%^.;\\'`@#$?")
    for v in range(V):
        if v in spec_ids:
            cls[v] = 0
            continue
        if v in sys_ids:
            cls[v] = 1
            continue
        b = ctok.pb[v] if v < len(ctok.pb) else b""
        if not b:
            cls[v] = 7
            continue
        if all(ch in (9, 10, 13, 32) for ch in b):
            cls[v] = 2
        elif any(ch in json_punct for ch in b):
            cls[v] = 3
        elif all(ch in op_punct or ch in (9, 10, 13, 32) for ch in b):
            cls[v] = 4
        elif (65 <= b[0] <= 90) or (97 <= b[0] <= 122) or b[0] == 95:
            cls[v] = 5
        elif b[0] == 32 and len(b) > 1 and ((65 <= b[1] <= 90) or (97 <= b[1] <= 122) or b[1] == 95):
            cls[v] = 6
        else:
            cls[v] = 7
    return cls


@torch.no_grad()
def calibrate_post_id_tau_oof(
    model,
    ctok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    eval_docs,
    rank: int,
    world: int,
    pad_len: int,
    W_head: torch.Tensor | None = None,
    num_passes: int | None = None,
) -> tuple[torch.Tensor | None, dict]:
    """2-Fold Blind OOF-Gated Hierarchical Empirical-Bayes `post_id_inv_tau[ids[t]]` (`< 1.0s` on 8xH100).

    Collects exact additive sufficient statistics `NLL[fold, prev_id, g]` over `r_grid`, cross-fits
    8-class + per-token shrinkage strictly out-of-fold (`Fold 0 -> Fold 1` and `Fold 1 -> Fold 0`), and
    accepts `post_id_inv_tau` ONLY if BOTH blind OOF folds AND an exact `eval_trunk_bpb` forward pass win.
    """
    t0 = time.perf_counter()
    if len(eval_docs) < 6:
        return None, {"enabled": True, "accepted": False, "reason": "too_few_val_docs"}

    device = model.embed.weight.device
    V = int(ctok.vocab_size)
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens
    use_softcap = bool(model.c.get("logit_softcap", False))
    W = W_head if W_head is not None else (
        LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        if (getattr(model, "head_surface_rows", None) is not None and model.head_surface_rows.numel() > 0)
        else model.lm_head.weight
    )
    eff_b_raw = model.effective_logit_bias()
    eff_b = eff_b_raw.detach().to(device=device, dtype=torch.float32) if eff_b_raw is not None else None

    r_grid = (0.94, 0.97, 1.00, 1.03, 1.06, 1.09)
    G = len(r_grid)
    g_unit = 2  # r_grid[2] == 1.00

    sorted_unique_docs = sorted(set(int(d) for d in eval_docs))
    doc_fold = {d: (idx & 1) for idx, d in enumerate(sorted_unique_docs)}

    windows = []
    for doc in eval_docs:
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
            cats_win = cats[slo + lo + score_from : slo + hi]
            if np.any((cats_win == 6) | (cats_win == 7)):
                windows.append((hi - lo, int(doc), slo + lo, slo + hi, score_from))
            if hi >= n:
                break
            prev_hi = hi
            lo += S

    windows.sort(key=lambda x: (-x[0], x[1], x[2]))
    if device.type == "cpu" and len(windows) > max(2, 2 * world):
        w_f0 = [w for w in windows if doc_fold.get(int(w[1]), 0) == 0][: max(1, world)]
        w_f1 = [w for w in windows if doc_fold.get(int(w[1]), 0) == 1][: max(1, world)]
        windows = w_f0 + w_f1
    heap = [(0, r_i) for r_i in range(max(1, world))]
    heapq.heapify(heap)
    my_windows = []
    for item in windows:
        cost_r, r_i = heapq.heappop(heap)
        if r_i == rank:
            my_windows.append(item)
        L_w = item[0]
        heapq.heappush(heap, (cost_r + L_w * L_w, r_i))

    nll_tok = torch.zeros((2, V, G), dtype=torch.float64, device=device)
    cnt_tok = torch.zeros((2, V), dtype=torch.float64, device=device)
    bytes_fold = torch.zeros((2,), dtype=torch.float64, device=device)

    was_training = model.training
    model.eval()
    with torch.no_grad(), M.uncompiled_blocks():
        for L_w, doc_id, a_lo, a_hi, score_from in my_windows:
            ids_np = np.asarray(toks[a_lo:a_hi], dtype=np.int64)
            cats_np = np.asarray(cats[a_lo:a_hi], dtype=np.uint8)
            arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
            if not np.any(arg_mask):
                continue
            q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
            ids = torch.from_numpy(ids_np.copy()).to(device)
            cu, mx = M.doc_boundaries(ids[None], eos_id=eos_id)
            h = model.hidden(ids, cu, mx, num_passes=num_passes)[:L_w]

            q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
            prev_ids = torch.from_numpy(ids_np[q_pos_np]).to(device=device, dtype=torch.long)
            tgt = torch.from_numpy(ids_np[q_pos_np + 1]).to(device=device, dtype=torch.long)
            W_dt = W.to(h.dtype)
            fold = doc_fold.get(int(doc_id), 0)
            ones_buf = None
            for c0 in range(0, len(q_ix), 1024):
                qc = q_ix[c0 : c0 + 1024]
                pc = prev_ids[c0 : c0 + 1024]
                tc = tgt[c0 : c0 + 1024]
                raw_z = (h.index_select(0, qc) @ W_dt.t()).float()
                m_c = len(qc)
                nll_chunk = torch.empty((m_c, G), dtype=torch.float64, device=device)
                for g_i, r_val in enumerate(r_grid):
                    zs = raw_z * r_val if r_val != 1.0 else raw_z
                    if use_softcap:
                        zs = M.softcap_logits(zs)
                    logits = zs + eff_b if eff_b is not None else zs
                    lse = torch.logsumexp(logits, dim=-1)
                    nll_chunk[:, g_i] = (lse - logits.gather(1, tc[:, None])[:, 0]).double()
                nll_tok[fold].index_add_(0, pc, nll_chunk)
                if ones_buf is None or ones_buf.shape[0] != m_c:
                    ones_buf = torch.ones((m_c,), dtype=torch.float64, device=device)
                cnt_tok[fold].index_add_(0, pc, ones_buf)
            bytes_fold[fold] += float(int(pb_lens[ids_np[q_pos_np + 1]].sum()))

    if world > 1 and dist.is_initialized():
        dist.all_reduce(nll_tok, op=dist.ReduceOp.SUM)
        dist.all_reduce(cnt_tok, op=dist.ReduceOp.SUM)
        dist.all_reduce(bytes_fold, op=dist.ReduceOp.SUM)

    b0 = float(bytes_fold[0].item())
    b1 = float(bytes_fold[1].item())
    if b0 <= 0.0 or b1 <= 0.0:
        if was_training:
            model.train()
        return None, {"enabled": True, "accepted": False, "reason": "empty_fold_bytes"}

    nll_np = nll_tok.cpu().numpy()  # (2, V, G)
    cnt_np = cnt_tok.cpu().numpy()  # (2, V)
    r_arr = np.asarray(r_grid, dtype=np.float64)
    cls_of = _build_token_syntax_classes(ctok)
    n_cls = int(cls_of.max()) + 1
    ln2 = math.log(2.0)

    def _interp_nll_sum(nll_fold: np.ndarray, r_vec: np.ndarray) -> float:
        r_clip = np.clip(r_vec, r_arr[0], r_arr[-1])
        pos = (r_clip - r_arr[0]) / (r_arr[1] - r_arr[0])
        i0 = np.clip(np.floor(pos).astype(np.int64), 0, G - 2)
        frac = pos - i0.astype(np.float64)
        rows = np.arange(V, dtype=np.int64)
        v0 = nll_fold[rows, i0]
        v1 = nll_fold[rows, i0 + 1]
        return float(np.sum((1.0 - frac) * v0 + frac * v1))

    def _fit_shrunk_r(nll_fit: np.ndarray, cnt_fit: np.ndarray, lam_cls: float, kappa_tok: float) -> np.ndarray:
        r_cls = np.ones(n_cls, dtype=np.float64)
        pen_grid = (r_arr - 1.0) ** 2
        for c_i in range(n_cls):
            m_c = (cls_of == c_i)
            cnt_c = float(cnt_fit[m_c].sum())
            if cnt_c < 8.0:
                continue
            obj_c = nll_fit[m_c].sum(axis=0) + float(lam_cls) * cnt_c * pen_grid
            g_best = int(np.argmin(obj_c))
            if 0 < g_best < G - 1:
                y_m, y_0, y_p = obj_c[g_best - 1], obj_c[g_best], obj_c[g_best + 1]
                denom = y_m - 2.0 * y_0 + y_p
                shift = 0.5 * (y_m - y_p) / denom if denom > 1e-12 else 0.0
                shift = max(-0.5, min(0.5, shift))
                r_cls[c_i] = r_arr[g_best] + shift * (r_arr[1] - r_arr[0])
            else:
                r_cls[c_i] = r_arr[g_best]

        r_prior = r_cls[cls_of]
        if kappa_tok >= 1e8:
            return r_prior
        # Per-token quadratic penalized argmin around `r_prior[v]`
        diff_prior = (r_arr[None, :] - r_prior[:, None]) ** 2
        # NLL curvature scale ~ 0.5 * cnt_v, so prior weight `0.5 * kappa_tok * (r - r_prior)^2` shrinks low-count tokens cleanly
        obj_tok = nll_fit + 0.5 * float(kappa_tok) * diff_prior
        g_tok = np.argmin(obj_tok, axis=1)
        r_hat = r_arr[g_tok].copy()
        mid = (g_tok > 0) & (g_tok < G - 1) & (cnt_fit >= 4.0)
        if np.any(mid):
            idx_m = np.flatnonzero(mid)
            gm = g_tok[idx_m]
            ym = obj_tok[idx_m, gm - 1]
            y0 = obj_tok[idx_m, gm]
            yp = obj_tok[idx_m, gm + 1]
            den = ym - 2.0 * y0 + yp
            sh = np.where(den > 1e-12, 0.5 * (ym - yp) / np.maximum(den, 1e-12), 0.0)
            sh = np.clip(sh, -0.5, 0.5)
            r_hat[idx_m] = r_arr[gm] + sh * (r_arr[1] - r_arr[0])
        w_v = cnt_fit / (cnt_fit + float(kappa_tok))
        return np.clip(w_v * r_hat + (1.0 - w_v) * r_prior, r_arr[0], r_arr[-1])

    base_f0 = (float(nll_np[0, :, g_unit].sum()) / ln2) / b0
    base_f1 = (float(nll_np[1, :, g_unit].sum()) / ln2) / b1
    base_all = ((float(nll_np[0, :, g_unit].sum()) + float(nll_np[1, :, g_unit].sum())) / ln2) / (b0 + b1)

    hp_grid = [
        (0.5, 1e9),
        (2.0, 1e9),
        (0.5, 500.0),
        (1.0, 250.0),
        (0.5, 120.0),
        (2.0, 250.0),
    ]
    best_hp = None
    best_oof_bpb = base_all
    oof_candidates = {}
    for lam_c, kap_t in hp_grid:
        r_on_0 = _fit_shrunk_r(nll_np[0], cnt_np[0], lam_c, kap_t)
        r_on_1 = _fit_shrunk_r(nll_np[1], cnt_np[1], lam_c, kap_t)
        blind_nll_1 = _interp_nll_sum(nll_np[1], r_on_0)
        blind_nll_0 = _interp_nll_sum(nll_np[0], r_on_1)
        bpb_blind_0 = (blind_nll_0 / ln2) / b0
        bpb_blind_1 = (blind_nll_1 / ln2) / b1
        bpb_blind_all = ((blind_nll_0 + blind_nll_1) / ln2) / (b0 + b1)
        tag_hp = f"lc{lam_c}_kt{'inf' if kap_t >= 1e8 else int(kap_t)}"
        oof_candidates[tag_hp] = round(bpb_blind_all, 6)
        if (
            bpb_blind_0 <= base_f0 - 1.5e-5
            and bpb_blind_1 <= base_f1 - 1.5e-5
            and bpb_blind_all < best_oof_bpb - 3e-5
        ):
            best_oof_bpb = bpb_blind_all
            best_hp = (lam_c, kap_t, bpb_blind_0, bpb_blind_1)

    if best_hp is None:
        if was_training:
            model.train()
        return None, {
            "enabled": True,
            "accepted": False,
            "reason": "no_both_fold_oof_win",
            "base_bpb": round(base_all, 6),
            "oof_candidates": oof_candidates,
            "sec": round(time.perf_counter() - t0, 2),
        }

    lam_win, kap_win, oof_f0_win, oof_f1_win = best_hp
    # Full-val refit scales `kappa_tok` by 2x (since `cnt_all ~ 2 * cnt_fold`) to preserve identical shrinkage strength!
    kap_full = kap_win if kap_win >= 1e8 else (2.0 * kap_win)
    r_full_np = _fit_shrunk_r(nll_np[0] + nll_np[1], cnt_np[0] + cnt_np[1], lam_win, kap_full).astype(np.float32)
    r_full_t = torch.from_numpy(r_full_np).to(device=device, dtype=torch.float32)
    if world > 1 and dist.is_initialized():
        dist.broadcast(r_full_t, src=0)

    # Exact forward verification via `eval_trunk_bpb` (`split_oof=True`) before accepting!
    prev_pit = model.post_id_inv_tau.clone() if getattr(model, "post_id_inv_tau", None) is not None else None
    model.set_post_id_inv_tau(r_full_t)
    (_, ver_all, ver_f0, ver_f1), _ = eval_trunk_bpb(
        model, ctok, toks, cats, offs, eval_docs, rank, world,
        pad_len=pad_len, W_head=W, num_passes=num_passes,
        inv_temps=(1.0,), alpha_bs=(1.0,), split_oof=True,
    )
    exact_bpb = float(ver_all[0])
    exact_f0 = float(ver_f0[0])
    exact_f1 = float(ver_f1[0])
    if exact_bpb < base_all - 3e-5 and exact_f0 <= base_f0 + 1e-6 and exact_f1 <= base_f1 + 1e-6:
        if was_training:
            model.train()
        return r_full_t, {
            "enabled": True,
            "accepted": True,
            "hp": (lam_win, None if kap_win >= 1e8 else kap_win),
            "base_bpb": round(base_all, 6),
            "oof_blind_bpb": round(best_oof_bpb, 6),
            "exact_bpb": round(exact_bpb, 6),
            "delta_bpb": round(exact_bpb - base_all, 6),
            "min_r": round(float(r_full_t.min().item()), 4),
            "max_r": round(float(r_full_t.max().item()), 4),
            "oof_candidates": oof_candidates,
            "sec": round(time.perf_counter() - t0, 2),
        }

    # Revert cleanly if exact forward verification didn't win
    if prev_pit is not None:
        model.set_post_id_inv_tau(prev_pit)
    else:
        model.c["use_post_id_tau"] = False
        model.register_buffer("post_id_inv_tau", None, persistent=False)
    if was_training:
        model.train()
    return None, {
        "enabled": True,
        "accepted": False,
        "reason": "exact_verify_guard",
        "base_bpb": round(base_all, 6),
        "oof_blind_bpb": round(best_oof_bpb, 6),
        "exact_bpb": round(exact_bpb, 6),
        "oof_candidates": oof_candidates,
        "sec": round(time.perf_counter() - t0, 2),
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
    extra_builder = None
    extra_u16 = None
    extra_u8 = None
    loader = None
    _run_ok = False
    try:
        # 1-3. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
        ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        t_tok_fit = float(retok_stats["tok_fit_s"])
        n_src_docs = int(retok_stats["n_total_docs"])
        # Release source decoder / raw token arrays across all ranks immediately (`RECENT_FAILURES.md` N3(b) & N8)
        src_toks = src_offs = src_dec = None

        # Initialize CUDA + NCCL AFTER forked CPU workers have cleanly exited (300s timeout, GROUP_A.md §3.2)
        pg_timeout = datetime.timedelta(seconds=300)
        if use_ddp:
            if torch.cuda.is_available():
                local_rank = int(os.environ["LOCAL_RANK"])
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                dist.init_process_group("nccl", device_id=device, timeout=pg_timeout)
            else:
                dist.init_process_group("gloo", timeout=pg_timeout)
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

        # 4. Zero-wait metadata poll + Unseen-Repo Holdout Split (`val_eval_docs`) + Seen-Train Split + Selection Plan
        smoke_small = (0 < args.max_steps <= 16) or (len(offs) < 1024)
        k_val_eval = min(int(args.val_docs), min(4, max(2, len(offs) // 32))) if smoke_small else int(args.val_docs)

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != n_src_docs:
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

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
                    active_meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))

                _, val_eval_docs, train_excl_set = split_and_guard_holdout_docs(
                    offs, active_meta, prompt_hashes, 0, k_val_eval, args.seed, args.seq_len
                )
                seen_eval_docs = pick_seen_eval_docs(offs, train_excl_set, k_val_eval, args.seed, args.seq_len)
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
                sel_stats["n_val_eval"] = len(val_eval_docs)
                sel_stats["n_seen_eval"] = len(seen_eval_docs)
                holdout_repo_hashes = []
                known_res1_hashes = []
                if active_meta is not None:
                    seen_hrh = set()
                    for d_i in train_excl_set:
                        rk_d = active_meta[1][int(d_i)] if int(d_i) < len(active_meta[1]) else ""
                        if rk_d:
                            rk_clean = rk_d[5:] if rk_d.startswith("path:") else rk_d
                            hv_d = EC.hash_repo_key(rk_clean)
                            if hv_d not in seen_hrh:
                                seen_hrh.add(hv_d)
                                holdout_repo_hashes.append(int(hv_d))
                    if not meta_pending:
                        res_m, repos_m = active_meta[0], active_meta[1]
                        seen_r1h = set()
                        for m_i in np.flatnonzero(res_m == 1):
                            rk_m = repos_m[int(m_i)] if int(m_i) < len(repos_m) else ""
                            if rk_m:
                                rk_clean = rk_m[5:] if rk_m.startswith("path:") else rk_m
                                hv_m = int(EC.hash_repo_key(rk_clean))
                                if hv_m not in seen_r1h:
                                    seen_r1h.add(hv_m)
                                    known_res1_hashes.append(hv_m)
                if bool(args.use_logit_bias):
                    logit_bias_np, lb_stats = compute_repo_balanced_args_lse0_prior(
                        toks=toks,
                        cats=cats_mmap,
                        offs=offs,
                        repo_ids=repo_ids,
                        excl_set=train_excl_set,
                        vocab_size=ctok.vocab_size,
                        eos_id=ctok.eos_id,
                        rb_exp=float(args.logit_bias_rb),
                        mass_per_tok=float(args.logit_bias_mass_per_tok),
                    )
                    sel_stats["logit_bias"] = lb_stats
                else:
                    logit_bias_np = None
                plan_pkg = (
                    shard_of, n_prompts, eff_shards, val_eval_docs, seen_eval_docs, sorted(train_excl_set),
                    p_inc, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending),
                    holdout_repo_hashes, known_res1_hashes, logit_bias_np,
                )
            except BaseException as exc:
                traceback.print_exc()
                plan_pkg = ("__rank0_error__", repr(exc))
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if isinstance(plan_pkg, tuple) and len(plan_pkg) == 2 and plan_pkg[0] == "__rank0_error__":
            raise RuntimeError(f"Rank-0 selection plan setup failed: {plan_pkg[1]}")
        (
            shard_of, n_prompts, eff_shards, val_eval_docs, seen_eval_docs, train_excl_list,
            p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending,
            holdout_repo_hashes, known_res1_hashes, logit_bias_np,
        ) = plan_pkg
        repo_fb_list = None
        train_excl_set = set(train_excl_list)
        holdout_repo_hash_set = set(int(x) for x in holdout_repo_hashes)

        toks_base = toks
        cats_base = cats_mmap
        offs_base = offs
        shard_of_base = shard_of
        eff_shards_base = eff_shards
        sess_hashes_base = sess_hashes
        resampler_base = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)

        extra_root_avail = EC.resolve_extra_root(args.data) if int(args.use_extra) else ""
        has_extra_dir = bool(extra_root_avail)

        def _ensure_extra_builder():
            nonlocal extra_builder
            if rank == 0 and has_extra_dir and extra_builder is None:
                extra_builder = EC.AsyncExtraCuratedBuilder(
                    data_dir=args.data,
                    tok_json_path=os.path.join(args.out, "custom_tok.json"),
                    prefer_tmp_dir=retok_tmp_dir,
                    fallback_dir=args.out,
                    target_train_wall=float(args.target_train_wall),
                    max_toks=int(args.extra_max_toks),
                    smoke_small=smoke_small,
                    holdout_repo_hashes=list(holdout_repo_hash_set),
                    known_res1_hashes=known_res1_hashes,
                )

        if has_extra_dir:
            _ensure_extra_builder()

        # 5. Build Constant-`N_loc` Progressive Context + ExtraCurated Schedule:
        #    S1 [0.00, 0.22): 16384x16 primary -> S2 [0.22, 0.76): 32768x8 primary (until >=0.85 pass) -> extra -> S3 [0.76, 1.00]: 32768x8 primary
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            B3 = B_final * 2
            stages = [
                (T1, B1, float(args.stage1_end), "base"),
                (T_final, B_final, float(args.stage2_end), "extra" if has_extra_dir else "base"),
                (T_final, B3, 2.0, "base"),
            ]
        elif has_extra_dir and args.prog_2stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            stages = [
                (T1, B1, float(args.stage1_end), "base"),
                (T_final, B_final, float(args.stage2_end), "extra"),
                (T_final, B_final, 2.0, "base"),
            ]
        elif args.prog_2stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 4):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            stages = [
                (T1, B1, float(args.stage1_end), "base"),
                (T_final, B_final, 2.0, "base"),
            ]
        else:
            stages = [(T_final, B_final, 2.0, "base")]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _, _) in stages)
        eval_pad_toks = max(T_final, (B_final // world) * T_final)
        full_every = max(1, int(args.full_attn_every))
        full_off_cfg = int(args.full_attn_offset)
        full_offset = (full_every - 1) if full_off_cfg < 0 else (full_off_cfg % full_every)
        phys_win = [
            -1 if ((l_i % full_every) == full_offset) else int(args.sliding_window_size)
            for l_i in range(int(args.layers))
        ]
        ls_w, le_w, lp_w = int(args.loop_start), int(args.loop_end), max(1, int(args.loop_num_passes))
        if 0 <= ls_w < le_w <= int(args.layers):
            layer_windows = phys_win[:ls_w] + (phys_win[ls_w:le_w] * lp_w) + phys_win[le_w:]
        else:
            layer_windows = phys_win

        active_view = {
            "mode": "base",
            "toks": toks_base,
            "cats": cats_base,
            "offs": offs_base,
            "shard_of": shard_of_base,
            "eff_shards": eff_shards_base,
            "resampler": resampler_base,
            "sess_hashes": sess_hashes_base,
        }
        extra_view = None
        extra_info = {"enabled": bool(has_extra_dir), "status": "pending" if has_extra_dir else "no_extra_dir"}

        def make_pack_fn(view_dict: dict):
            win_cdf_by_T: dict[int, dict[int, np.ndarray]] = {}

            def _pack(T_stage: int, ep: int):
                cw = min(int(args.ctx_warmup), T_stage // 4)
                if T_stage not in win_cdf_by_T:
                    if bool(args.one_win_per_sess) and float(args.win_arg_gamma) > 0.0:
                        win_cdf_by_T[T_stage] = build_arg_win_cdf_cache(
                            view_dict["cats"],
                            view_dict["offs"],
                            T_stage,
                            ctx_warmup=cw,
                            gamma=float(args.win_arg_gamma),
                            alpha=float(args.win_arg_alpha),
                        )
                    else:
                        win_cdf_by_T[T_stage] = {}
                return pack_epoch_sharded_bins(
                    view_dict["offs"], T_stage, view_dict["shard_of"], view_dict["eff_shards"],
                    view_dict["resampler"], view_dict["sess_hashes"],
                    one_win_per_sess=bool(args.one_win_per_sess),
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=layer_windows,
                    win_cdf_map=win_cdf_by_T[T_stage],
                )
            return _pack

        pack_fn_base = make_pack_fn(active_view)
        epoch_cache_base = {}
        for (T_s, _, _, m_s) in stages:
            if (T_s, 0) not in epoch_cache_base:
                epoch_cache_base[(T_s, 0)] = pack_fn_base(T_s, 0)
        epoch_cache_extra = {}

        # 6. Build Wide-12L Unlooped `1-Pass` `Inkling 2 Mini` Trunk + Group D SM90 Kernels + `GenericZeRO1MuonH`
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        mcfg = dict(
            M.CONFIG,
            vocab=ctok.vocab_size,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            eot_id=eot_id,
            seq_len=T_final,
            layers=args.layers,
            hidden=args.hidden,
            inter=args.inter,
            heads=args.heads,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            d_rel=args.d_rel,
            rel_extent=args.rel_extent,
            sliding_window_size=args.sliding_window_size,
            full_attn_every=args.full_attn_every,
            full_attn_offset=args.full_attn_offset,
            sconv_kernel_size=args.sconv_kernel_size,
            qk_l2_clip_threshold=2.0 * math.sqrt(float(args.head_dim)),
            rel_l2_clip_threshold=2.0 * math.sqrt(float(args.d_rel)),
            mlp_gate_softcap=args.mlp_gate_cap,
            mlp_up_softcap=args.mlp_up_cap,
            loop_start=args.loop_start,
            loop_end=args.loop_end,
            loop_num_passes=args.loop_num_passes,
            loop_gate_rank=args.loop_gate_rank,
            n_layers_per_attn_res_block=args.n_layers_per_attn_res_block,
            ar_reset_boundary=bool(args.ar_reset_boundary),
            msar_every=args.msar_every,
            checkpoint_loop=bool(args.grad_ckpt),
            split_checkpoint_loop=False,
            unckpt_full_loop=bool(args.unckpt_full_loop),
            emb_sqrtD=bool(args.emb_sqrtD),
            embed_init_std=args.embed_init_std,
            indep_head=bool(args.indep_head),
            ve_layers=args.ve_layers,
            ve_init_scale=args.ve_init_scale,
            ve_gate_init_bias=args.ve_gate_init_bias,
            ve_complementary=bool(args.ve_complementary),
            lexmix_mode=str(args.lexmix_mode),
            use_smear=bool(args.use_smear),
            use_holo_dual=bool(args.use_holo_dual),
            use_x0_mlp_gate=bool(args.use_x0_mlp_gate),
            x0_mlp_gate_init=float(args.x0_mlp_gate_init),
            use_hydra_source=bool(args.use_hydra_source),
            use_boundary_msar=bool(args.use_boundary_msar),
            use_canon_d=bool(args.use_canon_d),
            canon_d_gain=float(args.canon_d_gain),
            use_xsa_full=bool(args.use_xsa_full),
            attn_sub_scale=float(args.attn_sub_scale),
            mlp_sub_scale=float(args.mlp_sub_scale),
            learnable_sub_scale=bool(args.learnable_sub_scale),
            use_split_band_attn=bool(args.use_split_band_attn),
            use_fourier_attn=bool(args.use_fourier_attn),
            fourier_rel_near=int(args.fourier_rel_near),
            fourier_rel_freqs=int(args.fourier_rel_freqs),
            logit_softcap=bool(args.logit_softcap),
            use_head_bias=bool(args.use_head_bias),
            disp_mode=str(args.disp_mode),
            use_logit_bias=bool(args.use_logit_bias),
            learnable_logit_bias=False,
            eval_num_passes=args.loop_num_passes,
        )
        model = M.Inkling2Mini(mcfg).to(device)
        model.reset_parameters(args.seed)
        if logit_bias_np is not None:
            model.set_logit_bias(torch.from_numpy(logit_bias_np))
        disp_stats = {"enabled": False, "mode": str(args.disp_mode)}
        if bool(args.use_head_bias) and str(args.disp_mode) in ("pos_excess", "full_center"):
            g_disp, disp_stats = compute_repo_disp_gate(
                toks_base, offs_base, repo_ids, train_excl_set, ctok.vocab_size,
                rank=rank, world=world, device=device, use_ddp=use_ddp,
                d0=float(args.disp_d0), kappa=float(args.disp_kappa),
            )
            disp_stats["enabled"] = True
            disp_stats["mode"] = str(args.disp_mode)
            model.disp_gate = g_disp
            model.disp_mode = str(args.disp_mode)
        sel_stats["disp_gate"] = disp_stats

        # Compile-away 4-channel subword DualSurface (`InSurface` + `SurfHead` + Composed MTP, `0.000 s` eval cost)
        # Mark both canonical specials AND `SystemBodyMacro` IDs as self-owned so macro rows never collide!
        n_surf_owners = (0, 0, 0)
        if args.use_in_surface or args.use_surf_head:
            self_owned_ids = list(ctok.special_tokens.values()) + [int(mid) for mid, _ in ctok.system_bodies]
            surf_rows_cpu = LEX.surface_rows(
                ctok.pb,
                tagger.canon_lut,
                specials=self_owned_ids,
            )
            n_surf_owners = tuple(int(surf_rows_cpu[:, c_i].unique().numel()) for c_i in range(3))
            surf_rows_dev = surf_rows_cpu.to(device=device, dtype=torch.long)
            if args.use_in_surface:
                model.surface_rows = surf_rows_dev
                LEX.zero_non_owner_(model.embed.weight.data, surf_rows_dev)
            if args.use_surf_head:
                model.head_surface_rows = surf_rows_dev
                LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_dev)

        pc = model.param_counts()

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if args.smem_ce else False

        # Collective Triton self-checks across all ranks BEFORE `M.compile_blocks()`
        triton_sc = M.run_triton_self_checks(device)
        if use_ddp and world > 1:
            sc_keys = sorted(triton_sc.keys())
            sc_vec = torch.tensor([1 if triton_sc[k] else 0 for k in sc_keys], dtype=torch.int32, device=device)
            dist.all_reduce(sc_vec, op=dist.ReduceOp.MIN)
            for k_i, k_name in enumerate(sc_keys):
                triton_sc[k_name] = bool(int(sc_vec[k_i].item()))
            M.apply_collective_self_checks(triton_sc)
        sel_stats["triton_self_checks"] = triton_sc

        run_compile = (device.type == "cuda") or (os.environ.get("NANOTB_CPU_COMPILE_TEST") == "1")
        if args.compile and run_compile:
            compile_kw = {} if device.type == "cuda" else {"backend": "aot_eager"}
            M.compile_blocks(**compile_kw)
            OZ.compile_optim_helpers(**compile_kw)

        opt = OZ.GenericZeRO1MuonH(
            model,
            rank=rank,
            world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            embed_wd=float(args.embed_wd),
            head_row_eq=float(args.head_row_eq),
            adamc_wd=bool(args.adamc_wd),
            fast_adam_lr_scale=float(args.fast_adam_lr_scale),
            head_bias_lr_scale=float(args.head_bias_lr_scale),
            head_bias_wd=float(args.head_bias_wd),
        )
        if args.compile and run_compile:
            opt.warmup_compiled_helpers(force=True)

        # Training-only Detached-Head `<tool_call>` TF-MTP-{2,3} with ZERO-COPY flat grad buffer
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
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_ant_src, 0.0],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_rep_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w],
            dtype=torch.float32, device=device,
        )
        ctx_c = bool(args.ctx_homo_conj)
        conj_cat_lut = torch.tensor(
            [ctx_c, False, ctx_c, ctx_c, False, False, True, True, ctx_c, True],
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
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

        def compute_aux_schedules(t_frac: float, af_cur: float):
            if t_frac <= args.anneal_start:
                af_dead = 1.0
                af_src = 1.0
            else:
                a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
                af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

            p_cal = min(1.0, max(0.0, (t_frac - args.aux_ramp_end) / 0.20))
            w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
            w7_cur = (1.0 - p_cal) * args.w_args_rep + p_cal * args.w_args

            if t_frac >= args.aux_ramp_end:
                stg12_scale = 0.0
            elif t_frac <= args.aux_ramp_start:
                stg12_scale = 1.0
            else:
                stg12_scale = 1.0 - (t_frac - args.aux_ramp_start) / max(1e-6, args.aux_ramp_end - args.aux_ramp_start)

            conj_end_eff = float(args.conj_end)
            if t_frac >= conj_end_eff:
                conj_scale = 0.0
            elif t_frac <= args.aux_ramp_start:
                conj_scale = 1.0
            else:
                conj_scale = 1.0 - (t_frac - args.aux_ramp_start) / max(1e-6, conj_end_eff - args.aux_ramp_start)

            beta_conj_cur = (args.beta_conj_max * conj_scale) if has_conj_vocab else 0.0
            lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

        use_softcap = bool(args.logit_softcap)

        def run_step(
            batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, wd_mult: float = 1.0,
            prof_tag=None,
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
                + w7_cur * w_rep_lut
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

            ce_dt = ce_ws.buf_bf16.dtype
            h_ce = h if h.dtype == ce_dt else h.to(ce_dt)
            w_ce = opt.head_act if opt.head_act.dtype == ce_dt else opt.head_act.to(ce_dt)
            eff_bias = model.effective_logit_bias()
            eff_bias_det = eff_bias.detach() if eff_bias is not None else None
            loss_main = CK.FusedDenseBF16CE.apply(
                h_ce, w_ce, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True, use_softcap, model.head_surface_rows, eff_bias,
            )

            total_loss = loss_main
            if mtp_active:
                W_det = w_ce.detach()
                emb_det = model.embed.weight.detach()
                surf_in = model.surface_rows
                mtp_sc = 1.0 if (use_softcap or args.unbiased_mtp) else 8.0
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h_ce.index_select(0, idx2)
                    t_c1 = tgt.index_select(0, idx2)
                    e1_2 = LEX.embed(t_c1, emb_det, surf_in) if surf_in is not None else emb_det.index_select(0, t_c1)
                    z2 = mtp_mod.head2(h2_in, e1_2)
                    z2 = z2 if z2.dtype == ce_dt else z2.to(ce_dt)
                    tgt2 = tgt.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, mtp_sc, mtp_ws, None, None, None,
                        None, 0.0, False, use_softcap, None, eff_bias_det,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    h3_in = h_ce.index_select(0, idx3)
                    t_c1_3 = tgt.index_select(0, idx3)
                    t_c2_3 = tgt.index_select(0, idx3 + 1)
                    e1_3 = LEX.embed(t_c1_3, emb_det, surf_in) if surf_in is not None else emb_det.index_select(0, t_c1_3)
                    e2_3 = LEX.embed(t_c2_3, emb_det, surf_in) if surf_in is not None else emb_det.index_select(0, t_c2_3)
                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                    z3 = z3 if z3.dtype == ce_dt else z3.to(ce_dt)
                    tgt3 = tgt.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, mtp_sc, mtp_ws, None, None, None,
                        None, 0.0, False, use_softcap, None, eff_bias_det,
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

            st = opt.step(
                lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, wd_mult=wd_mult,
            )

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    mtp_wd = 0.01 * (mtp_lr / max(1e-12, peak_mtp_lr)) if args.adamc_wd else 0.01
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                        grp["weight_decay"] = mtp_wd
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

        # 7. Unclocked kernel/allocator warmup (BOTH train grad=True AND eval no_grad=False, with collective OOM guard!)
        t_warm0 = time.perf_counter()
        # Keep warmup restore snapshots on CPU (`RECENT_FAILURES.md` N2) to save GPU HBM
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        unique_warm_shapes = []
        for (T_s, B_s, _, _) in stages:
            if (T_s, B_s) not in unique_warm_shapes:
                unique_warm_shapes.append((T_s, B_s))
        s_i = 0
        while s_i < len(unique_warm_shapes):
            T_s, B_s = unique_warm_shapes[s_i]
            if device.type != "cuda" and s_i > 0:
                break
            n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
            warm_tf = 0.05 if s_i == 0 else 0.80
            if (T_s, 0) not in epoch_cache_base:
                epoch_cache_base[(T_s, 0)] = pack_fn_base(T_s, 0)
            warm_loader = StageLoader(
                toks_base, cats_base, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache_base, pack_fn_base,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            )
            oom_hit = 0
            try:
                for w_k in range(n_warm):
                    b_warm = warm_loader.next(device)
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
            except torch.cuda.OutOfMemoryError:
                oom_hit = 1
            finally:
                warm_loader.stop()
            if use_ddp and device.type == "cuda":
                oom_t = torch.tensor([oom_hit], dtype=torch.int64, device=device)
                dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                oom_hit = int(oom_t.item())
            if oom_hit:
                opt.zero_grads()
                torch.cuda.empty_cache()
                if not bool(model.c.get("checkpoint_loop", False)):
                    model.c["checkpoint_loop"] = True
                    mcfg["checkpoint_loop"] = True
                    if rank == 0:
                        print(f"[warmup_oom_guard] enabled checkpoint_loop at shape {s_i+1} ({T_s}x{B_s})", flush=True)
                    continue
                elif bool(model.c.get("unckpt_full_loop", False)):
                    model.c["unckpt_full_loop"] = False
                    mcfg["unckpt_full_loop"] = False
                    if rank == 0:
                        print(f"[warmup_oom_guard] disabled unckpt_full_loop at shape {s_i+1} ({T_s}x{B_s})", flush=True)
                    continue
                elif args.prog_3stage and len(stages) == 3 and s_i == len(unique_warm_shapes) - 1:
                    stages = [
                        (stages[0][0], stages[0][1], stages[0][2], stages[0][3]),
                        (stages[1][0], stages[1][1], 2.0, stages[1][3]),
                    ]
                    if rank == 0:
                        print(f"[warmup_oom_guard] dropped 3rd stage ({T_s}x{B_s}) -> 2-stage {stages}", flush=True)
                    break
                else:
                    raise RuntimeError(f"CUDA OOM during warmup at shape {s_i+1} ({T_s}x{B_s})")
            s_i += 1

        model.load_state_dict(init_sd)
        del init_sd
        if use_mtp and init_mtp_sd is not None:
            mtp_mod.load_state_dict(init_mtp_sd)
            del init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        model.train()
        t_warm_s = time.perf_counter() - t_warm0

        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac, cur_mode = stages[0]
        base_bt = float(max(1, cur_T * cur_B))
        cur_batch_mult = 1.0
        base_cursor = [0, 0.0]
        loader = StageLoader(
            toks_base, cats_base, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache_base, pack_fn_base,
            start_ep=0, start_frac=0.0,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
        )
        first_batch = loader.next(device)

        if rank == 0:
            n_mtp_p = sum(p.numel() for p in mtp_params)
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                f"retok={retok_stats['retok_s']:.1f}s warm={t_warm_s:.1f}s "
                f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size}(sys={len(ctok.system_bodies)}) conj={conj_stats} "
                f"surf=(in={args.use_in_surface},hd={args.use_surf_head},own={n_surf_owners},row_eq={args.head_row_eq}) "
                f"inkling=(L={args.layers},passes={args.loop_num_passes},blk={args.n_layers_per_attn_res_block},"
                f"lexmix='{args.lexmix_mode}'({pc.get('lexmix_params', 0)/1e6:.3f}M),smear={bool(args.use_smear)},"
                f"sband={bool(args.use_split_band_attn)},ckpt={bool(model.c.get('checkpoint_loop', False))},adamc={args.adamc_wd}) "
                f"params={pc['total_params']/1e6:.2f}M(non_emb={pc['non_embed_params']/1e6:.2f}M,"
                f"act_non_emb={pc['active_non_embed_params']/1e6:.2f}M,+mtp={n_mtp_p/1e6:.2f}M) "
                f"muon_buckets={len(opt.groups)} smem_ce={smem_ok}(chunk={ce_chunk_eff}) "
                f"extra={has_extra_dir}(max={args.extra_max_toks/1e6:.0f}M,mix={args.extra_f_base}/{args.extra_f_t0}/{args.extra_f_t1}) "
                f"stages={stages} sel={sel_stats}",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        clock.init(args.out)
        t_clock_wall0 = time.perf_counter()
        raw_budget_s = float(clock.budget_seconds())
        if args.target_train_wall > 0.0:
            wall_so_far = t_clock_wall0 - t_wall0
            tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(tw_t, src=0)
            wall_so_far = float(tw_t.item())
            budget_s = min(raw_budget_s, max(30.0, float(args.target_train_wall) - wall_so_far - 5.0))
        else:
            budget_s = raw_budget_s
        post_cal_reserve_s = 12.0 if args.swa_enable else 2.0
        step_budget_s = max(10.0, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"wall_so_far={time.perf_counter()-t_wall0:.1f}s train_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s",
                flush=True,
            )

        # 8. Clocked Speedrun Training Loop + 0.85-Pass-Gated ExtraCurated Hotswap + Post-Extra Tilt/PEMA/Spherical-SWA
        step = 0
        stage_steps = 0
        loader_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        primary_tokens_seen = 0
        deferred_extra_in_stage = False
        stage_log = []
        val_curve = []
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
        elapsed_s = 0.0
        avg_dt = 0.25
        last_sync_step = 0
        last_sync_tot = 0.0
        finalized_in_clock = False
        swa_info = {"enabled": bool(args.swa_enable), "selected": "raw"}

        def _min_prim_toks() -> int:
            if float(args.extra_min_primary_pass) <= 0.0:
                return 0
            ekt = float(sel_stats.get("exp_kept_toks", float(sel_stats.get("exp_kept_B", 0.0)) * 1e9))
            return int(round(max(0.0, float(args.extra_min_primary_pass)) * max(1.0, ekt)))

        def _try_hotswap_extra_view(T_pack: int, poll_wait_s: float | None = None):
            nonlocal extra_view, extra_info, extra_u16, extra_u8, deferred_extra_in_stage
            if extra_view is not None or not has_extra_dir:
                return
            if rank == 0:
                try:
                    _ensure_extra_builder()
                    wait_ext = float(poll_wait_s) if poll_wait_s is not None else (48.0 if smoke_small else 1.50)
                    ext_res, ext_s, ext_err = (
                        extra_builder.try_join(max_wait_s=wait_ext, force_kill=False)
                        if extra_builder is not None
                        else (None, 0.0, "no_builder")
                    )
                    n_ext_docs = int(ext_res.get("total_docs", ext_res.get("n_docs", 0))) if ext_res is not None else 0
                    if ext_res is not None and int(ext_res.get("total_toks", 0)) > 0 and n_ext_docs > 0:
                        ext_meta_npz = np.load(ext_res["meta_path"])
                        rel_offs = ext_meta_npz["rel_offs"].astype(np.int64)
                        ext_phs = ext_meta_npz["prompt_hashes"].astype(np.uint64)
                        ext_shs = ext_meta_npz["sess_hashes"].astype(np.uint64)
                        ext_rhs = ext_meta_npz["repo_hashes"].astype(np.int64)
                        ext_tiers = ext_meta_npz["tiers"].astype(np.uint8)
                        offs_all = np.vstack([offs_base, rel_offs + int(len(toks_base))])
                        phs_all = np.concatenate([prompt_hashes, ext_phs])
                        shs_all = np.concatenate([sess_hashes_base, ext_shs])
                        shard_all, _, eff_sh_all = assign_shards_from_prompt_hashes(
                            phs_all, args.stratify_shards, args.seed + 2000
                        )
                        p_all, rids_all, ext_plan_stats = EC.compute_tiered_extra_plan(
                            offs_all=offs_all,
                            N_base=len(offs_base),
                            p_base=p_inc,
                            repo_ids_base=repo_ids,
                            extra_tiers=ext_tiers,
                            extra_repo_hashes=ext_rhs,
                            holdout_set=train_excl_set,
                            T=T_pack,
                            one_win_per_sess=bool(args.one_win_per_sess),
                            f_base=float(args.extra_f_base),
                            f_t0=float(args.extra_f_t0),
                            f_t1=float(args.extra_f_t1),
                            repo_alpha=float(args.extra_repo_alpha),
                            holdout_repo_hashes=holdout_repo_hash_set,
                        )
                        ext_info_r0 = {
                            "enabled": True,
                            "status": "ready",
                            "build_s": round(float(ext_s), 2),
                            "n_docs": n_ext_docs,
                            "total_toks": int(ext_res["total_toks"]),
                            "primary_tokens_at_swap": int(primary_tokens_seen),
                            "subsets": ext_res.get("discovered_subsets", ext_res.get("subsets", [])),
                            "parts": ext_res.get("parts", []),
                            "plan": ext_plan_stats,
                        }
                        ext_pkg = (
                            "ready",
                            str(ext_res["u16_path"]),
                            str(ext_res["u8_path"]),
                            int(ext_res["total_toks"]),
                            offs_all,
                            shard_all,
                            int(eff_sh_all),
                            shs_all,
                            p_all,
                            rids_all,
                            ext_info_r0,
                        )
                    elif ext_err == "running":
                        ext_pkg = ("running", round(float(ext_s), 2), "running")
                    else:
                        ext_pkg = ("fallback_base", round(float(ext_s), 2), str(ext_err))
                except BaseException as exc:
                    traceback.print_exc()
                    ext_pkg = ("fallback_base", -1.0, repr(exc))
            else:
                ext_pkg = None
            if use_ddp:
                ext_list = [ext_pkg]
                dist.broadcast_object_list(ext_list, src=0)
                ext_pkg = ext_list[0]
            if ext_pkg[0] == "ready":
                (
                    _, u16_p, u8_p, ext_ntoks, offs_all, shard_all, eff_sh_all,
                    shs_all, p_all, rids_all, extra_info,
                ) = ext_pkg
                extra_u16 = np.memmap(u16_p, dtype=np.uint16, mode="r", shape=(ext_ntoks,))
                extra_u8 = np.memmap(u8_p, dtype=np.uint8, mode="r", shape=(ext_ntoks,))
                resampler_extra = GoldenEpochResampler(p_all, rids_all, train_excl_set, seed=args.seed + 1777)
                extra_view = {
                    "mode": "extra",
                    "toks": EC.DualCorpusView(toks_base, extra_u16),
                    "cats": EC.DualCorpusView(cats_base, extra_u8),
                    "offs": offs_all,
                    "shard_of": shard_all,
                    "eff_shards": eff_sh_all,
                    "resampler": resampler_extra,
                    "sess_hashes": shs_all,
                }
                deferred_extra_in_stage = False
                if rank == 0:
                    print(f"[extra_hotswap] {extra_info}", flush=True)
            elif ext_pkg[0] == "running":
                deferred_extra_in_stage = True
                extra_info = {
                    "enabled": bool(has_extra_dir),
                    "status": "building_async",
                    "build_s": ext_pkg[1],
                }
            else:
                deferred_extra_in_stage = False
                extra_info = {
                    "enabled": bool(has_extra_dir),
                    "status": "fallback_base",
                    "build_s": ext_pkg[1],
                    "err": ext_pkg[2],
                }
                if rank == 0:
                    print(f"[extra_hotswap] {extra_info}", flush=True)

        def record_curve_point(tag: str, cur_clock_s: float):
            if len(val_eval_docs) == 0:
                return
            t_ev0 = time.perf_counter()
            u_bpb, u_bytes = eval_trunk_bpb(
                model, ctok, toks_base, cats_base, offs_base, val_eval_docs, rank, world,
                pad_len=eval_pad_toks, W_head=opt.head_act,
            )
            if len(seen_eval_docs) > 0:
                s_bpb, s_bytes = eval_trunk_bpb(
                    model, ctok, toks_base, cats_base, offs_base, seen_eval_docs, rank, world,
                    pad_len=eval_pad_toks, W_head=opt.head_act,
                )
            else:
                s_bpb, s_bytes = u_bpb, 0
            rec = {
                "tag": tag,
                "step": int(step),
                "tokens_M": round(total_tokens / 1e6, 2),
                "clock_s": round(float(cur_clock_s), 2),
                "wall_s": round(time.perf_counter() - t_wall0, 2),
                "val_unseen_bpb": round(u_bpb, 6),
                "train_seen_bpb": round(s_bpb, 6),
                "gap_bpb": round(u_bpb - s_bpb, 6),
                "val_bytes": int(u_bytes),
                "seen_bytes": int(s_bytes),
                "eval_s": round(time.perf_counter() - t_ev0, 2),
            }
            val_curve.append(rec)
            if rank == 0:
                print(f"[val_curve] {rec}", flush=True)

        while True:
            step += 1
            stage_steps += 1
            loader_steps += 1
            step_toks = cur_B * cur_T
            total_tokens += step_toks
            if cur_mode == "base":
                primary_tokens_seen += step_toks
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
            )
            ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * ratio

            is_log_step = (step == 1) or (args.log_every > 0 and step % args.log_every == 0)
            prof_tag = f"stage=S{cur_stage_idx+1}({cur_mode}) T={cur_T} B={cur_B}" if stage_steps == 20 else None
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, wd_mult=ratio,
                prof_tag=prof_tag,
            )

            if args.swa_enable and lr_cur > 0.0 and (step % max(1, int(args.swa_every)) == 0):
                if t_frac_sched >= float(args.swa_wide_start):
                    opt.update_swa("wide")
                if t_frac_sched >= float(args.swa_tail_start):
                    opt.update_swa("tail")
                if t_frac_sched >= float(args.swa_tilt_start):
                    opt.update_tilt_swa("tilt")
                if t_frac_sched >= float(args.pema_start):
                    opt.update_pema(
                        t_frac_sched,
                        gamma=float(args.pema_gamma),
                        pema_start=float(args.pema_start),
                    )

            if (
                args.curve_every_steps > 0
                and (step % int(args.curve_every_steps) == 0)
                and (args.max_steps == 0 or step < args.max_steps)
                and ((est_tot + avg_dt + 1.5) < step_budget_s)
            ):
                record_curve_point(f"tok_{step}", est_tot)

            should_finalize_now = (not finalized_in_clock) and (
                (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )
            if should_finalize_now:
                t_swa0 = time.perf_counter()
                model.eval()
                opt.sync_fp32_to_model("raw", reproject_sphere=False)
                if len(val_eval_docs) > 0:
                    bpb_raw, val_b = eval_trunk_bpb(
                        model, ctok, toks_base, cats_base, offs_base, val_eval_docs, rank, world,
                        pad_len=eval_pad_toks, W_head=opt.head_act,
                    )
                    seen_bpb_fin, seen_b = (
                        eval_trunk_bpb(
                            model, ctok, toks_base, cats_base, offs_base, seen_eval_docs, rank, world,
                            pad_len=eval_pad_toks, W_head=opt.head_act,
                        )
                        if len(seen_eval_docs) > 0
                        else (bpb_raw, 0)
                    )
                    candidates = [("raw", 0.0, bpb_raw)]
                    cand_scores = {"raw": round(bpb_raw, 6)}
                    bpb_wide = None
                    bpb_tail = None
                    bpb_tilt = None
                    bpb_pema = None
                    if args.swa_enable and opt.swa_count["wide"] > 0:
                        for alpha_c in (0.50, 0.75, 1.00):
                            opt.sync_fp32_to_model("wide", reproject_sphere=True, alpha=alpha_c)
                            bpb_c, _ = eval_trunk_bpb(
                                model, ctok, toks_base, cats_base, offs_base, val_eval_docs, rank, world,
                                pad_len=eval_pad_toks, W_head=opt.head_act,
                            )
                            candidates.append(("wide", alpha_c, bpb_c))
                            cand_scores[f"wide_a{int(round(alpha_c*100)):03d}"] = round(bpb_c, 6)
                            if alpha_c == 1.00:
                                bpb_wide = bpb_c
                    if args.swa_enable and opt.swa_count["tail"] > 0:
                        for alpha_c in (0.50, 0.75, 1.00):
                            opt.sync_fp32_to_model("tail", reproject_sphere=True, alpha=alpha_c)
                            bpb_c, _ = eval_trunk_bpb(
                                model, ctok, toks_base, cats_base, offs_base, val_eval_docs, rank, world,
                                pad_len=eval_pad_toks, W_head=opt.head_act,
                            )
                            candidates.append(("tail", alpha_c, bpb_c))
                            cand_scores[f"tail_a{int(round(alpha_c*100)):03d}"] = round(bpb_c, 6)
                            if alpha_c == 1.00:
                                bpb_tail = bpb_c
                    if args.swa_enable and opt.swa_count["tilt"] > 0:
                        for alpha_c in (0.75, 1.00):
                            opt.sync_fp32_to_model("tilt", reproject_sphere=True, alpha=alpha_c)
                            bpb_c, _ = eval_trunk_bpb(
                                model, ctok, toks_base, cats_base, offs_base, val_eval_docs, rank, world,
                                pad_len=eval_pad_toks, W_head=opt.head_act,
                            )
                            candidates.append(("tilt", alpha_c, bpb_c))
                            cand_scores[f"tilt_a{int(round(alpha_c*100)):03d}"] = round(bpb_c, 6)
                            if alpha_c == 1.00:
                                bpb_tilt = bpb_c
                    if args.swa_enable and opt.swa_count["pema"] > 0:
                        for alpha_c in (0.75, 1.00):
                            opt.sync_fp32_to_model("pema", reproject_sphere=True, alpha=alpha_c)
                            bpb_c, _ = eval_trunk_bpb(
                                model, ctok, toks_base, cats_base, offs_base, val_eval_docs, rank, world,
                                pad_len=eval_pad_toks, W_head=opt.head_act,
                            )
                            candidates.append(("pema", alpha_c, bpb_c))
                            cand_scores[f"pema_a{int(round(alpha_c*100)):03d}"] = round(bpb_c, 6)
                            if alpha_c == 1.00:
                                bpb_pema = bpb_c

                    best_slot, best_alpha, best_bpb = min(candidates, key=lambda kv: kv[2])
                    if best_slot != "raw" and best_bpb >= bpb_raw - 1e-5:
                        best_slot, best_alpha, best_bpb = "raw", 0.0, bpb_raw
                    best_mode = (
                        "raw"
                        if best_slot == "raw"
                        else f"{best_slot}_a{int(round(best_alpha*100)):03d}"
                    )
                    opt.sync_fp32_to_model(
                        best_slot,
                        reproject_sphere=(best_slot != "raw"),
                        alpha=(1.0 if best_slot == "raw" else best_alpha),
                    )
                    best_inv_temp = 1.0
                    best_alpha_b = 1.0
                    temp_scores = {}
                    if bool(args.temp_calib):
                        inv_t_grid = (0.96, 0.98, 1.00, 1.02, 1.04)
                        alpha_b_grid = (0.80, 0.90, 1.00, 1.10)
                        (grid_pairs, cal_bpbs, cal_f0, cal_f1), _ = eval_trunk_bpb(
                            model, ctok, toks_base, cats_base, offs_base, val_eval_docs, rank, world,
                            pad_len=eval_pad_toks, W_head=opt.head_act,
                            inv_temps=inv_t_grid, alpha_bs=alpha_b_grid, split_oof=True,
                        )
                        for (iv, ab), cb in zip(grid_pairs, cal_bpbs):
                            temp_scores[f"it{iv:.2f}_ab{ab:.2f}"] = round(cb, 6)
                        base_idx = next((i for i, p in enumerate(grid_pairs) if p == (1.0, 1.0)), 0)
                        b0_f0, b0_f1 = cal_f0[base_idx], cal_f1[base_idx]
                        enforce_oof = (len(val_eval_docs) >= 6)
                        valid_idxs = [
                            i for i in range(len(grid_pairs))
                            if (not enforce_oof) or (cal_f0[i] <= b0_f0 + 1e-6 and cal_f1[i] <= b0_f1 + 1e-6)
                        ]
                        if not valid_idxs:
                            valid_idxs = [base_idx]
                        best_g_idx = min(valid_idxs, key=lambda i: cal_bpbs[i])
                        cand_iv, cand_ab = grid_pairs[best_g_idx]
                        if cal_bpbs[best_g_idx] < best_bpb - 5e-5 and (cand_iv != 1.0 or cand_ab != 1.0):
                            best_inv_temp = float(cand_iv)
                            best_alpha_b = float(cand_ab)
                            best_bpb = float(cal_bpbs[best_g_idx])
                            if best_inv_temp != 1.0:
                                model.lm_head.weight.data.mul_(best_inv_temp)
                                opt.head_act.mul_(best_inv_temp)
                            if best_alpha_b != 1.0:
                                if getattr(model, "logit_bias", None) is not None and model.logit_bias.numel() > 0:
                                    model.logit_bias.data.mul_(best_alpha_b)
                                elif model.lm_head.bias is not None:
                                    model.lm_head.bias.data.mul_(best_alpha_b)
                            best_mode = f"{best_mode}_it{int(round(best_inv_temp*100)):03d}_ab{int(round(best_alpha_b*100)):03d}"

                    post_tau_info = {"enabled": bool(args.post_id_tau), "accepted": False}
                    if bool(args.post_id_tau) and len(val_eval_docs) >= 6:
                        pit_vec, post_tau_info = calibrate_post_id_tau_oof(
                            model, ctok, toks_base, cats_base, offs_base, val_eval_docs, rank, world,
                            pad_len=eval_pad_toks, W_head=opt.head_act,
                        )
                        if pit_vec is not None and post_tau_info.get("accepted", False):
                            best_bpb = float(post_tau_info["exact_bpb"])
                            best_mode = f"{best_mode}_ptau"

                    chosen_passes = int(args.loop_num_passes)
                    mcfg["eval_num_passes"] = int(chosen_passes)
                    model.c["eval_num_passes"] = int(chosen_passes)

                    swa_info = {
                        "enabled": bool(args.swa_enable),
                        "selected": best_mode,
                        "selected_slot": best_slot,
                        "selected_alpha": round(float(best_alpha), 2),
                        "inv_temp": round(float(best_inv_temp), 2),
                        "alpha_b": round(float(best_alpha_b), 2),
                        "temp_candidates": temp_scores,
                        "post_id_tau": post_tau_info,
                        "eval_num_passes": int(chosen_passes),
                        "raw_bpb": round(bpb_raw, 6),
                        "wide_bpb": None if bpb_wide is None else round(bpb_wide, 6),
                        "tail_bpb": None if bpb_tail is None else round(bpb_tail, 6),
                        "tilt_bpb": None if bpb_tilt is None else round(bpb_tilt, 6),
                        "pema_bpb": None if bpb_pema is None else round(bpb_pema, 6),
                        "candidates": cand_scores,
                        "best_val_unseen_bpb": round(best_bpb, 6),
                        "final_raw_seen_bpb": round(seen_bpb_fin, 6),
                        "final_raw_gap_bpb": round(bpb_raw - seen_bpb_fin, 6),
                        "swa_counts": dict(opt.swa_count),
                        "val_bytes": int(val_b),
                        "seen_bytes": int(seen_b),
                        "eval_s": round(time.perf_counter() - t_swa0, 2),
                    }
                    val_curve.append({
                        "tag": f"final_{best_mode}_p{chosen_passes}",
                        "step": int(step),
                        "tokens_M": round(total_tokens / 1e6, 2),
                        "clock_s": round(float(est_tot), 2),
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "val_unseen_bpb": round(best_bpb, 6),
                        "train_seen_bpb": round(seen_bpb_fin, 6),
                        "gap_bpb": round(best_bpb - seen_bpb_fin, 6),
                        "val_bytes": int(val_b),
                        "seen_bytes": int(seen_b),
                        "eval_s": swa_info["eval_s"],
                    })
                    if rank == 0:
                        print(f"[swa_select] {swa_info}", flush=True)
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
                        clk_tot = float(clock.total())
                        if args.target_train_wall > 0.0:
                            clk_tot = max(clk_tot, float(time.perf_counter() - t_clock_wall0))
                        ctrl_t[0] = clk_tot
                    except BaseException:
                        traceback.print_exc()
                        ctrl_t[0] = -1.0
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t.item())
                if new_tot < 0.0:
                    raise RuntimeError("Rank-0 clock.total() failed before broadcast")
                if step > last_sync_step and not should_finalize_now:
                    avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                elapsed_s = new_tot
            else:
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

            # Lazy background launch of `AsyncExtraCuratedBuilder` on rank 0 once projected pre-cooldown primary passes qualify
            if rank == 0 and has_extra_dir and extra_builder is None and step >= 4:
                req_pt = _min_prim_toks()
                if args.max_steps > 0:
                    proj_pre_cd = (total_tokens / float(step)) * float(args.max_steps) * float(args.stage2_end)
                else:
                    proj_pre_cd = (total_tokens / max(1e-3, elapsed_s)) * float(step_budget_s) * float(args.stage2_end)
                if req_pt <= 0 or proj_pre_cd >= 0.85 * req_pt or primary_tokens_seen >= 0.45 * req_pt:
                    _ensure_extra_builder()

            if rank == 0 and (is_log_step or finalized_in_clock or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = clock.total()
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, loader_steps)
                stg_tok_s = (loader_steps * cur_B * cur_T) / stg_dt
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}:{cur_mode}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                    flush=True,
                )

            stop_wall = (args.max_steps == 0 and elapsed_s >= budget_s)
            if finalized_in_clock or not go or stop_wall or (args.max_steps > 0 and step >= args.max_steps):
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stage_log.append({
                    "stage": cur_stage_idx + 1,
                    "mode": cur_mode,
                    "T": cur_T,
                    "B": cur_B,
                    "steps": loader_steps,
                    "end_s": round(elapsed_s, 2),
                    "step_s": round(stg_dt / max(1, loader_steps), 5),
                    "tokens_per_s": int(round((loader_steps * cur_B * cur_T) / stg_dt)),
                })
                break

            t_frac_next = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, step_budget_s))

            # Mid-stage promotion from `base` -> `extra` once `primary_tokens_seen >= _min_prim_toks()` and `extra` build completes
            if (
                deferred_extra_in_stage
                and cur_mode == "base"
                and primary_tokens_seen >= _min_prim_toks()
                and ((step % 16 == 0) or args.max_steps > 0)
                and (cur_end_frac - t_frac_next) >= 0.05
            ):
                _try_hotswap_extra_view(cur_T, poll_wait_s=(48.0 if smoke_small else 0.02))
                if extra_view is not None:
                    ep_mid, frac_mid = loader.cursor_state(loader_steps)
                    base_cursor[0], base_cursor[1] = int(ep_mid), float(frac_mid)
                    stg_dt_mid = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1,
                        "mode": "base_pre_extra",
                        "T": cur_T,
                        "B": cur_B,
                        "steps": loader_steps,
                        "end_s": round(elapsed_s, 2),
                        "step_s": round(stg_dt_mid / max(1, loader_steps), 5),
                        "tokens_per_s": int(round((loader_steps * cur_B * cur_T) / stg_dt_mid)),
                        "handoff": (int(ep_mid), round(float(frac_mid), 4)),
                    })
                    loader.stop()
                    cur_mode = "extra"
                    loader_steps = 0
                    stage_start_s = elapsed_s
                    pack_fn_extra = make_pack_fn(extra_view)
                    loader = StageLoader(
                        extra_view["toks"], extra_view["cats"], cur_T, cur_B, rank, world, args.seed + 2000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache_extra, pack_fn_extra,
                        start_ep=0, start_frac=0.0,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                    )
                    if rank == 0:
                        print(
                            f"[stage_promote-> {cur_stage_idx+1}:extra] t={elapsed_s:.2f}s step={step} "
                            f"prim_toks={primary_tokens_seen/1e9:.3f}B -> T={cur_T} B={cur_B}",
                            flush=True,
                        )

            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if args.max_steps == 0 and not near_boundary:
                    if rank == 0:
                        try:
                            clk_tot = float(clock.total())
                            if args.target_train_wall > 0.0:
                                clk_tot = max(clk_tot, float(time.perf_counter() - t_clock_wall0))
                            ctrl_t[0] = clk_tot
                        except BaseException:
                            traceback.print_exc()
                            ctrl_t[0] = -1.0
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t.item())
                    if elapsed_s < 0.0:
                        raise RuntimeError("Rank-0 clock.total() failed at stage boundary")
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = elapsed_s / max(1.0, step_budget_s)
                if t_frac_next >= cur_end_frac:
                    ep_next, frac_next = loader.cursor_state(loader_steps)
                    if cur_mode == "base":
                        base_cursor[0], base_cursor[1] = int(ep_next), float(frac_next)
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1,
                        "mode": cur_mode,
                        "T": cur_T,
                        "B": cur_B,
                        "steps": loader_steps,
                        "end_s": round(elapsed_s, 2),
                        "step_s": round(stg_dt / max(1, loader_steps), 5),
                        "tokens_per_s": int(round((loader_steps * cur_B * cur_T) / stg_dt)),
                        "handoff": (int(ep_next), round(float(frac_next), 4)),
                    })
                    loader.stop()

                    # Hot-swap completed background `AsyncMetadataScanner` plan at stage boundary (`~2ms`)
                    if meta_pending:
                        if rank == 0:
                            try:
                                raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=0.25, force_kill=False)
                                still_running = (meta_err2 == "running")
                                if raw_m2 is not None:
                                    act_m2 = _slice_raw_meta(raw_m2)
                                    _, val2, excl2 = split_and_guard_holdout_docs(
                                        offs_base, act_m2, prompt_hashes, 0, k_val_eval,
                                        args.seed, args.seq_len, prev_fit=[], prev_val=val_eval_docs,
                                    )
                                    seen2 = pick_seen_eval_docs(offs_base, excl2, k_val_eval, args.seed, args.seq_len)
                                    p_inc2, repo_ids2, sel_stats2 = compute_selection_plan(
                                        offs_base, act_m2, prompt_hashes, excl2,
                                        T=args.seq_len,
                                        one_win_per_sess=bool(args.one_win_per_sess),
                                        tier_a_frac=args.tier_a_frac,
                                        repo_alpha=args.repo_alpha,
                                        res0_rel=args.res0_rel,
                                        dup_rel=args.dup_rel,
                                    )
                                    hrh2 = list(holdout_repo_hash_set)
                                    for d_i in excl2:
                                        rk_d = act_m2[1][int(d_i)] if int(d_i) < len(act_m2[1]) else ""
                                        if rk_d:
                                            rk_clean = rk_d[5:] if rk_d.startswith("path:") else rk_d
                                            hrh2.append(int(EC.hash_repo_key(rk_clean)))
                                    sel_stats2["meta_hotswapped"] = True
                                    sel_stats2["n_val_eval"] = len(val2)
                                    sel_stats2["n_seen_eval"] = len(seen2)
                                    hs_pkg = ("swapped", val2, seen2, sorted(excl2), p_inc2, repo_ids2, sel_stats2, round(meta_s2, 2), meta_err2, sorted(set(hrh2)))
                                elif still_running:
                                    hs_pkg = ("running", None, None, None, None, None, None, round(meta_s2, 2), meta_err2, None)
                                else:
                                    hs_pkg = ("failed", None, None, None, None, None, None, round(meta_s2, 2), meta_err2, None)
                            except BaseException as exc:
                                traceback.print_exc()
                                hs_pkg = ("failed", None, None, None, None, None, None, -1.0, repr(exc), None)
                        else:
                            hs_pkg = None
                        if use_ddp:
                            hs_list = [hs_pkg]
                            dist.broadcast_object_list(hs_list, src=0)
                            hs_pkg = hs_list[0]
                        if hs_pkg[0] == "swapped":
                            meta_pending = False
                            _, val_eval_docs, seen_eval_docs, excl2_l, p_inc, repo_ids, sel_stats, meta_s, meta_err, hrh2_l = hs_pkg
                            train_excl_set = set(excl2_l)
                            holdout_repo_hash_set = set(int(x) for x in hrh2_l)
                            resampler_base = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                            active_view["resampler"] = resampler_base
                            epoch_cache_base.clear()
                            if bool(args.use_head_bias) and str(args.disp_mode) in ("pos_excess", "full_center"):
                                g_disp2, disp_stats2 = compute_repo_disp_gate(
                                    toks_base, offs_base, repo_ids, train_excl_set, ctok.vocab_size,
                                    rank=rank, world=world, device=device, use_ddp=use_ddp,
                                    d0=float(args.disp_d0), kappa=float(args.disp_kappa),
                                )
                                disp_stats2["enabled"] = True
                                disp_stats2["mode"] = str(args.disp_mode)
                                model.disp_gate = g_disp2
                                sel_stats["disp_gate"] = disp_stats2
                            if rank == 0:
                                print(f"[meta_hotswap] meta_s={meta_s:.1f}s err={meta_err} sel={sel_stats}", flush=True)
                        elif hs_pkg[0] == "failed":
                            meta_pending = False
                            meta_s, meta_err = hs_pkg[7], hs_pkg[8]
                            if rank == 0:
                                print(f"[meta_hotswap] kept_intrinsic meta_s={meta_s:.1f}s err={meta_err}", flush=True)

                    cur_stage_idx += 1
                    cur_T, cur_B, cur_end_frac, req_mode = stages[cur_stage_idx]
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    loader_steps = 0
                    stage_start_s = elapsed_s
                    deferred_extra_in_stage = False

                    # Gate `"extra"` entry on `primary_tokens_seen >= _min_prim_toks()` so primary reaches >= 0.85 pass first!
                    if req_mode == "extra":
                        if primary_tokens_seen >= _min_prim_toks():
                            _try_hotswap_extra_view(cur_T)
                        else:
                            deferred_extra_in_stage = True
                            extra_info["status"] = "deferred_primary_pass"
                            extra_info["min_prim_toks"] = int(_min_prim_toks())
                            if rank == 0:
                                print(
                                    f"[extra_gate] deferring extra at stage={cur_stage_idx+1}: "
                                    f"prim_toks={primary_tokens_seen/1e9:.3f}B < min_prim_toks={_min_prim_toks()/1e9:.3f}B",
                                    flush=True,
                                )

                    if req_mode == "extra" and extra_view is not None and not deferred_extra_in_stage:
                        cur_mode = "extra"
                        pack_fn_extra = make_pack_fn(extra_view)
                        loader = StageLoader(
                            extra_view["toks"], extra_view["cats"], cur_T, cur_B, rank, world, args.seed + 2000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache_extra, pack_fn_extra,
                            start_ep=0, start_frac=0.0,
                            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                        )
                        start_cur_log = (0, 0.0)
                    else:
                        cur_mode = "base"
                        start_ep_b, start_fr_b = int(base_cursor[0]), float(base_cursor[1])
                        loader = StageLoader(
                            toks_base, cats_base, cur_T, cur_B, rank, world, args.seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache_base, pack_fn_base,
                            start_ep=start_ep_b, start_frac=start_fr_b,
                            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                        )
                        start_cur_log = (start_ep_b, round(start_fr_b, 3))
                    if rank == 0:
                        print(
                            f"[stage-> {cur_stage_idx+1}:{cur_mode}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                            f"bm={cur_batch_mult:.2f} (cursor ep={start_cur_log[0]}, frac={start_cur_log[1]})",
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
            opt.sync_fp32_to_model("raw", reproject_sphere=False)

        # Collective Hang Rule: release ALL shared mmap handles, synchronize all ranks, and destroy PG BEFORE rank-0 save!
        active_view.clear()
        if extra_view is not None:
            extra_view.clear()
            extra_view = None
        extra_u16 = None
        extra_u8 = None
        toks_base = None
        cats_base = None
        toks = None
        cats_mmap = None
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            model.fold_dualsurf_()
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            cfg_out = {
                "model": dict(model.c),
                "tokenizer_path": tok_src_path,
                "train_summary": {
                    "steps": step,
                    "total_tokens": int(total_tokens),
                    "clock_s": round(t_train_done, 3),
                    "mean_step_s": round(mean_step_s, 5),
                    "tokens_per_s": int(round(overall_tok_s)),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "param_counts": pc,
                    "stages": stage_log,
                    "extra": extra_info,
                    "val_curve": val_curve,
                    "swa": swa_info,
                    "smem_ce": bool(smem_ok),
                    "ce_chunk": int(ce_chunk_eff),
                    "conj_stats": conj_stats,
                    "selection": sel_stats,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            with open(os.path.join(args.out, "val_curve.json"), "w", encoding="utf-8") as f:
                json.dump(val_curve, f, indent=2)
            print(
                f"[tail_diag] disp={sel_stats.get('disp_gate')} triton_sc={sel_stats.get('triton_self_checks')} "
                f"extra_plan={extra_info.get('plan')} extra_parts={extra_info.get('parts')} val_curve={val_curve}",
                flush=True,
            )
            print(
                f"[done] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                f"stages={stage_log} extra={extra_info.get('status')} swa={swa_info}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if meta_scanner is not None:
            meta_scanner.close()
        if extra_builder is not None:
            extra_builder.close(rank=rank)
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
