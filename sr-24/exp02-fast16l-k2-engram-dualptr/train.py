"""Diverse K=2 Probability-Space Ensemble + 4-Stage Causal Inference (`sr-24/exp02`):
  - Member A (`303.6M` dense): 16L Hopper SM90 4-Stream Birkhoff `mHC` + `VO-RoPE` + `CED` (`L_enc=4`)
    + `16x` Clamped-SwiGLU (`d_ff=2048`) + `SurfaceEmbedding` + 396-CTA `HomoConj-CE` + Frobenius SWA
  - Member B (`889.3M` = `352.4M` dense + `536.9M` O(1) `LazyEngram`): 16L UNet-Skip + `SSSL` (`W=2048`)
    + `16x` Wide Clamped-SwiGLU (`d_ff=3072`) + 4-Head Gutter-Coalesced `LazyEngram` (`SparseLazyEngramOptimizer`)
    + In-Kernel EM Suffix-Responsibility Synthesis-Specialist CE + Antithetic Data/Init Seed + Frobenius SWA
  - Inference (`EnsembleM`, `<|begin_of_text|>` Continuation-Window Sink Alignment):
    Per-Member Triton 1-Pass `3TS` Spherical DynEval -> Tiled In-Place Log-Prob Blend ->
    2-Stage Wolpert 5-View Gutter-Coalesced `MultiViewSessionPointer` -> `RenderCopyV2`.
"""
import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import collections
import datetime
import gc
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

from nanotb.bpb import plan as bpb_plan
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
import model as M
import optim_zero1 as OZ
import retrieval_heads as RH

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


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--ensemble_k", type=int, default=2)
    ap.add_argument("--member_preset", type=str, default="auto")
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_micro_toks", type=int, default=32768)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="")
    ap.add_argument("--enc_window_schedule", type=str, default="1024,2048,8192,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    # Fast Zero-Pad 16L x 1024D Diverse K=2 Ensemble (`Member A`: 353M dense HomoConj; `Member B`: 890M LazyEngram + EM-Resp)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--enc_layers", type=int, default=0)
    ap.add_argument("--enc_kv_heads", type=int, default=0)
    ap.add_argument("--ced_every", type=int, default=2)
    ap.add_argument("--ced_loc_window", type=int, default=1024)
    ap.add_argument("--ffn_layers", type=str, default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15")
    ap.add_argument("--d_ff", type=int, default=3072)
    ap.add_argument("--d_ff_b", type=int, default=3072)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--use_mhc", type=int, default=0)
    ap.add_argument("--mhc_streams", type=int, default=4)
    ap.add_argument("--mhc_sinkhorn_iters", type=int, default=4)
    ap.add_argument("--use_ced", type=int, default=0)
    ap.add_argument("--use_vo_rope", type=int, default=0)
    ap.add_argument("--use_layout_rope", type=int, default=0)
    ap.add_argument("--unet_skips", type=int, default=1)
    ap.add_argument("--global_shift_nope", type=int, default=1)
    ap.add_argument("--use_surf_emb", type=int, default=1)
    ap.add_argument("--surf_dim", type=int, default=32)
    ap.add_argument("--use_engram", type=int, default=0)
    ap.add_argument("--engram_heads", type=int, default=4)
    ap.add_argument("--engram_buckets", type=int, default=524288)
    ap.add_argument("--engram_dim", type=int, default=256)
    ap.add_argument("--resid_drop_p", type=float, default=0.03)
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
    # 3-Stage Critical-Batch + SDE Step/Beta2 Scaling + Progressive Context + Clock-WSD + MomCooldown + SWA
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.22)
    ap.add_argument("--stage2_end", type=float, default=0.72)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.76)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.92)
    ap.add_argument("--swa_every", type=int, default=2)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=4096)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=95.0)
    # IsoHomoCopyTikTok Repo-Stratified BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2600)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=42.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=90.0)
    # 9-Category Role-Weighted Loss + In-Kernel EM Suffix-Responsibility Synthesis-Specialist CE (`Member B`)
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
    ap.add_argument("--anneal_min", type=float, default=0.30)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--use_em_resp_b", type=int, default=1)
    ap.add_argument("--em_resp_floor", type=float, default=0.35)
    ap.add_argument("--em_resp_up", type=float, default=1.15)
    ap.add_argument("--mtp2_weight", type=float, default=0.0)
    ap.add_argument("--mtp3_weight", type=float, default=0.0)
    ap.add_argument("--mtp_cap", type=int, default=0)
    # 396-CTA Branchless Pure-BF16 SMEM CE + Unified 4-Stage Ensemble Post-Calibration
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=32768)
    ap.add_argument("--dyn_eval", type=int, default=1)
    ap.add_argument("--dyn_holdout_docs", type=int, default=40)
    ap.add_argument("--ptr_oos_docs", type=int, default=96)
    ap.add_argument("--ptr_stage1_docs", type=int, default=256)
    ap.add_argument("--ptr_fit_docs", type=int, default=96)
    ap.add_argument("--dyn_chunk", type=int, default=512)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--use_pointer", type=int, default=1)
    ap.add_argument("--ptr_iters", type=int, default=180)
    ap.add_argument("--ptr_stage2_iters", type=int, default=60)
    ap.add_argument("--ptr_d_qk", type=int, default=96)
    ap.add_argument("--ptr_stage1_temp", type=float, default=1.40)
    ap.add_argument("--use_rendercopy", type=int, default=1)
    # Wall-time governor for fast 2.5h (`9,000 s`) 8xH100 slot (`8,460s` train + `~230s` K=2 Dev score <= `9,000s`)
    ap.add_argument("--target_train_wall", type=float, default=8460.0)
    ap.add_argument("--post_cal_reserve_s", type=float, default=150.0)
    ap.add_argument("--train_seconds", type=float, default=0.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    if args.smoke:
        args.max_steps = max(2, int(args.max_steps or 3))
        args.seq_len = min(int(args.seq_len), 512)
        args.batch = min(int(args.batch), 4)
        args.max_micro_toks = min(int(args.max_micro_toks), 512)
        args.layers = 4
        args.enc_layers = 2
        args.enc_kv_heads = 2
        args.ffn_layers = "0,1,2,3"
        args.d_ff = 256
        args.d_ff_b = 384
        args.hidden = 128
        args.heads = 4
        args.kv_heads = 4
        args.head_dim = 32
        args.rope_dim = 16
        args.engram_buckets = 1024
        args.engram_dim = 64
        args.target_vocab = 2048
        args.tok_fit_docs = 32
        args.tok_fit_slice_toks = 512
        args.tok_fit_max_mb = 2.0
        args.ptr_iters = 6
        args.ptr_stage2_iters = 4
        args.dyn_holdout_docs = 4
        args.ptr_oos_docs = 4
        args.ptr_stage1_docs = 12
        args.swa_start = 0.30
        args.swa_every = 1
        args.compile = 0
    return args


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

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 95.0):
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
    exclude_src_set=None,
    slice_toks: int = 4096,
    max_mb: float = 42.0,
    tc_frac: float = 0.10,
) -> M.CopyTikTok:
    """Fits a lossless IsoHomoCopy-Aligned byte-level BPE tokenizer strictly on `--data/train`."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    excl = exclude_src_set or set()
    avail = [i for i in range(len(src_offs)) if i not in excl]
    if not avail:
        avail = list(range(len(src_offs)))
    n_avail = len(avail)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)

    raw_budget = int(max(1.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(256, int(slice_toks))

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
            if (len(texts) >= n_fit or raw_bytes >= raw_budget) and len(texts) >= min(32, n_avail):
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
            for k_o in range(len(offs) - 1):
                assert offs[k_o][1] == offs[k_o + 1][0], "CopyTikTok token_offsets gap!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)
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
    tagger=None,
):
    """Fused single-pass parallel re-tokenization (`np.uint16`) + L1-hot 9-category pre-tagging (`np.uint8`)."""
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    if rank == 0:
        if args.smoke:
            n_use = min(n_total, 48)
            cal_mb_s = 0.0
        elif 0 < args.max_steps <= 16 and args.seq_len < 8192:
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
        est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 3.5) if n_total else (1 << 20)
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
    cat_shard_path = os.path.join(tmp_dir, f"shard_cats_{rank}.u8") if tagger is not None else None
    my_lens = []
    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    bs_enc = 64

    f_cat = open(cat_shard_path, "wb") if cat_shard_path is not None else None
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
                enc_list = ctok.encode_batch(texts, num_threads=threads_per_rank)
                parts = []
                cat_parts = []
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
                    if f_cat is not None and n_i > 0:
                        ids_no_eos = np.asarray(arr[: n_i - int(he)], dtype=np.int64)
                        cat_parts.append(tagger.tag_session_slice(ids_no_eos, 0, n_i))
                if parts:
                    f_sh.write(np.concatenate(parts).tobytes())
                if f_cat is not None and cat_parts:
                    f_cat.write(np.concatenate(cat_parts).tobytes())
    finally:
        if f_cat is not None:
            f_cat.close()

    if use_ddp:
        all_lens = [None] * world
        dist.all_gather_object(all_lens, my_lens)
    else:
        all_lens = [my_lens]

    shard_toks = [int(sum(ls)) for ls in all_lens]
    total_toks = sum(shard_toks)
    merged_path = os.path.join(tmp_dir, "merged.u16")
    cats_path = os.path.join(tmp_dir, "merged_cats.u8") if tagger is not None else None

    if rank == 0:
        with open(merged_path, "wb") as f_m:
            f_m.truncate(total_toks * 2)
        if cats_path is not None:
            with open(cats_path, "wb") as f_c:
                f_c.truncate(total_toks)
    if use_ddp:
        dist.barrier()

    tok_off = sum(shard_toks[:rank])
    byte_off = tok_off * 2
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
        if cats_path is not None and cat_shard_path is not None:
            fd_c = os.open(cats_path, os.O_WRONLY)
            try:
                with open(cat_shard_path, "rb") as f_cin:
                    cur_coff = tok_off
                    while True:
                        buf = f_cin.read(16 << 20)
                        if not buf:
                            break
                        os.pwrite(fd_c, buf, cur_coff)
                        cur_coff += len(buf)
            finally:
                os.close(fd_c)
    for p_rm in (shard_path, cat_shard_path):
        if p_rm:
            try:
                os.unlink(p_rm)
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
    cats_mmap = np.memmap(cats_path, dtype=np.uint8, mode="r", shape=(total_toks,)) if cats_path is not None else None
    elapsed = time.perf_counter() - t0
    return new_toks, cats_mmap, new_offs, doc_indices, tmp_dir, {
        "n_docs": int(len(new_offs)),
        "n_total_docs": int(n_total),
        "total_toks": int(total_toks),
        "retok_s": round(elapsed, 2),
        "cal_mb_s_per_rank": round(cal_mb_s, 2),
        "threads_per_rank": int(threads_per_rank),
        "tmp_dir": tmp_dir,
    }


class ToolArgsTokenTagger:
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
    if k_holdout <= 0 or n < max(16, k_holdout * 2):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(256, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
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
    ctx_warmup: int = 8192,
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


def assemble_and_tag_bin_fast(toks: np.ndarray, cats_mmap: np.ndarray, segs, T: int, bos_id: int, eos_id: int):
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
        if self._thr is not None:
            t_stop0 = time.perf_counter()
            while self._thr.is_alive() and (time.perf_counter() - t_stop0) < 5.0:
                while True:
                    try:
                        self.q.get_nowait()
                    except queue.Empty:
                        break
                self._thr.join(timeout=0.05)
            self._thr = None
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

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
        cu_cpu = sl["cu"][:cu_len].numpy().copy()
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
                cu_cpu,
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
            cu_cpu,
        )
        self.free_q.put(slot_idx)
        return out


def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.76,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.68,
    anneal_min: float = 0.30,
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


@torch.no_grad()
def build_head_fisher_precond(row_nu: torch.Tensor, cum_b2_head: float, prior_alpha: float = 4.0) -> torch.Tensor:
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


ENS_TEMPS = (0.92, 0.96, 1.00, 1.04, 1.08)


def verify_full_causality(
    models,
    ctok: M.CopyTikTok,
    device: torch.device,
    seq_len: int,
    dyn_cfgs,
    head_fishers,
    ens_cfg: dict | None = None,
    pointer=None,
) -> float:
    """Prefix-perturbation causality check across `<eos>`, `<tool_response>` (`cat -n` indented), and `<tool_call>`
    with all 4 stages (`EnsembleM/_M + 3TS DynEval + 5-View Gutter-Coalesced Pointer + RenderCopyV2`) active.
    """
    if not isinstance(models, (list, tuple)):
        models = [models]
    if not isinstance(dyn_cfgs, (list, tuple)):
        dyn_cfgs = [dyn_cfgs]
    if not isinstance(head_fishers, (list, tuple)):
        head_fishers = [head_fishers]

    sample_doc = (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nFix bug in foo.py<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n<think>Check foo.py</think>"
        '<tool_call>{"name": "str_replace_editor", "arguments": {"command": "view", "path": "/workspace/foo.py"}}</tool_call><|eot_id|>'
        "<|start_header_id|>tool<|end_header_id|>\n<tool_response>\n     1\tclass Alpha:\n     2\t    def compute_alpha(self, x_val):\n     3\t        return x_val * 42\n</tool_response><|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n<think>Update return value</think>"
        '<tool_call>{"name": "str_replace_editor", "arguments": {"command": "str_replace", "path": "/workspace/foo.py", '
        '"old_str": "    def compute_alpha(self, x_val):\\n        return x_val * 42", '
        '"new_str": "    def compute_alpha(self, x_val):\\n        return x_val * 43"}}</tool_call><|eot_id|>'
    )
    toks_1 = ctok.encode(sample_doc)
    c_sz = max(64, min(int(dc.get("chunk", 128)) for dc in dyn_cfgs))
    target_T = min(int(seq_len), max(c_sz * 3 + 37, len(toks_1) * 2 + 16))
    if target_T < 16:
        return 0.0
    seq = []
    while len(seq) < target_T:
        seq.extend(toks_1)
        seq.append(int(ctok.eos_id))
    seq = seq[:target_T]

    if len(models) >= 2:
        w_wrap = M.EnsembleM(
            list(models), ctok, device, seq_len, list(dyn_cfgs), list(head_fishers),
            ens_cfg=ens_cfg, pointer=pointer,
        )
    else:
        d0 = dict(dyn_cfgs[0])
        if ens_cfg:
            if "bonus" in ens_cfg:
                d0["bonus"] = ens_cfg["bonus"]
            if "use_rendercopy" in ens_cfg:
                d0["use_rendercopy"] = ens_cfg["use_rendercopy"]
            if "use_pointer" in ens_cfg:
                d0["use_pointer"] = ens_cfg["use_pointer"]
        w_wrap = M._M(models[0], ctok, device, seq_len, dyn_cfg=d0, head_fisher=head_fishers[0], pointer=pointer)

    x = torch.tensor([seq], dtype=torch.long)
    y = x.clone()
    cut = max(4, (2 * target_T) // 3 + 5)
    cut = min(cut, target_T - 2)
    g = torch.Generator().manual_seed(4242)
    V = int(models[0].c["vocab"])
    y[:, cut:] = torch.randint(0, max(2, V - 8), (1, target_T - cut), generator=g, dtype=torch.long)
    if target_T - cut > 4:
        y[0, cut + 1] = int(ctok.eos_id)
        tc_id = ctok.token_to_id("<tool_call>")
        if tc_id is not None:
            y[0, cut + 2] = int(tc_id)
    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    return float((lx - ly).abs().max().item())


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
    """Window-sharded 8-GPU calibration of Multi-Rate 3TS Krause-RMS Spherical DynEval (`bpb_plan`-exact)."""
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
        return static_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}, None

    candidates = [
        static_cfg,
        {"name": "2ts_512_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.14, "dec_fast": 0.16, "dec_slow": 0.015, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_512_conserv_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.24, "eta_fast": 0.28, "eta_slow": 0.12, "dec_ultra": 0.55, "dec_fast": 0.16, "dec_slow": 0.015, "max_rel_tan": 0.28, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_512_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.30, "eta_fast": 0.38, "eta_slow": 0.16, "dec_ultra": 0.55, "dec_fast": 0.16, "dec_slow": 0.015, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_256_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.14, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
    ]
    if smoke_mode:
        candidates = [
            static_cfg,
            {"name": "3ts_128_smoke", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.28, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.30, "dec_fast": 0.08, "dec_slow": 0.006, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        ]

    n_cand = len(candidates)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    layout_rope = w_helper._layout_rope
    eos_id = int(model.c["eos_id"])
    bos_id = w_helper.bos_id
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    Wh0 = model.lm_head.weight.detach().float()
    min_doc_toks = 64 if smoke_mode else max(128, int(dyn_chunk))

    doc_bytes_np = np.zeros(n_docs, dtype=np.float64)
    doc_ids_map = {}
    windows = []
    for d_idx, text in enumerate(holdout_texts):
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 16:
            text = text[: seq_len * 16]
        ids_list = w_helper.tokenize(text)
        if len(ids_list) <= min_doc_toks:
            continue
        offs_list = w_helper.token_offsets(text)
        a_spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64).reshape(-1, 2)
        a_mask = model_output_mask(text, offs_np, a_spans)
        doc_bytes_np[d_idx] = float(a_bytes)
        doc_ids_map[d_idx] = ids_list
        for lo, hi, s, prepend in bpb_plan(len(ids_list), seq_len, bos_id, ids_list[0]):
            idx_rel = np.nonzero(a_mask[lo + s : hi])[0]
            if len(idx_rel) > 0:
                win_len = (hi - lo) + (1 if prepend else 0)
                windows.append((win_len, d_idx, lo, hi, s, prepend, idx_rel))

    windows.sort(key=lambda w: (-w[0], w[1], w[2]))
    win_offsets = []
    tot_scored = 0
    tok_doc_list = []
    for w_item in windows:
        m_w = len(w_item[6])
        win_offsets.append(tot_scored)
        tot_scored += m_w
        tok_doc_list.append(np.full(m_w, w_item[1], dtype=np.int32))
    tok_doc_np = np.concatenate(tok_doc_list) if tok_doc_list else np.zeros(0, dtype=np.int32)

    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.from_numpy(doc_bytes_np).to(device=device, dtype=torch.float64)

    cached_windows = []
    with torch.no_grad():
        for w_idx in range(rank, len(windows), world):
            _, d_idx, lo, hi, s, prepend, idx_rel = windows[w_idx]
            ids_list = doc_ids_map[d_idx]
            y_list = ([int(bos_id)] + ids_list[lo:hi]) if prepend else ids_list[lo:hi]
            shift = 0 if prepend else -1
            q_pos_np = idx_rel + s + shift
            ids_2d = torch.tensor([y_list], dtype=torch.long, device=device)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            cos_r, sin_r = layout_rope(ids_2d, pos_r)
            ids_1d = ids_2d.reshape(-1)
            log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
            h_static = model.hidden(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(y_list)),
                log_pos=log_pos_r, sink_local=sink_r,
            )
            w_np, reset_np = M.compute_causal_role_and_reset(y_list, w_helper._role_tbl)
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            q_pos_t = torch.as_tensor(q_pos_np, dtype=torch.long, device=device)
            tgt_t = ids_1d.index_select(0, q_pos_t + 1)
            cached_windows.append(
                (w_idx, d_idx, ids_1d, q_pos_t, tgt_t, h_static, w_tgt, w_np, reset_np)
            )

        for c_idx, c_cfg in enumerate(candidates):
            for (_, d_idx, ids_1d, q_pos_t, tgt_t, h_static, w_tgt, w_np, reset_np) in cached_windows:
                if bool(c_cfg.get("enabled", False)):
                    logits = M.dyn_logits_from_h_static(
                        Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, c_cfg,
                        bij_lut=w_helper._bij_lut,
                    )
                    lg_sel = logits.index_select(0, q_pos_t).float()
                    del logits
                else:
                    h_sel = h_static.index_select(0, q_pos_t)
                    lg_sel = (h_sel @ Wh0.to(h_sel.dtype).t()).float()
                nll_bits = F.cross_entropy(lg_sel, tgt_t, reduction="none") / ln2
                doc_bits[c_idx, d_idx] += float(nll_bits.double().sum().item())

    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)

    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid == 0 or total_bytes <= 0:
        del cached_windows
        if smoke_mode:
            chosen_sm = dict(candidates[-1])
            return chosen_sm, {"status": "smoke_forced_dyn", "cal_s": round(time.perf_counter() - t0, 2)}, None
        return static_cfg, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}, None

    cand_bpb = (doc_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    per_doc_bpb = (doc_bits[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    base_bpb = cand_bpb[0]

    best_idx = 0
    best_gain = 0.0
    best_adj_gain = 0.0
    best_win_rate = 0.0
    for c_idx in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_idx]
        c_chunk = int(candidates[c_idx].get("chunk", 512))
        lat_pen = 0.00035 if c_chunk <= 256 else 0.0
        adj_gain = gain - lat_pen
        wins = float(np.mean(per_doc_bpb[c_idx] < per_doc_bpb[0] - 1e-6))
        if (gain >= 0.00025 and wins >= 0.56 and adj_gain > best_adj_gain) or (
            smoke_mode and c_idx == n_cand - 1 and best_idx == 0
        ):
            best_idx = c_idx
            best_gain = gain
            best_adj_gain = adj_gain
            best_win_rate = wins

    if best_idx > 0:
        chosen = dict(candidates[best_idx])
        shrink = 0.94
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head"):
            if k_lr in chosen and float(chosen[k_lr]) > 0.0:
                chosen[k_lr] = round(float(chosen[k_lr]) * shrink, 6)
        status = f"enabled:{chosen.get('name', best_idx)}"
    else:
        chosen = static_cfg
        status = "kept_static"

    # Extract 1D target log-probs across `ENS_TEMPS` on the exact chosen `dyn_cfg` (`~1.2 MB`, 0 extra trunk passes!)
    lp_mat = torch.zeros((len(ENS_TEMPS), tot_scored), dtype=torch.float32, device=device)
    with torch.no_grad():
        for (w_idx, _, ids_1d, q_pos_t, tgt_t, h_static, w_tgt, w_np, reset_np) in cached_windows:
            if bool(chosen.get("enabled", False)):
                logits = M.dyn_logits_from_h_static(
                    Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, chosen,
                    bij_lut=w_helper._bij_lut,
                )
                lg_sel = logits.index_select(0, q_pos_t).float()
                del logits
            else:
                h_sel = h_static.index_select(0, q_pos_t)
                lg_sel = (h_sel @ Wh0.to(h_sel.dtype).t()).float()
            off_w = win_offsets[w_idx]
            m_w = int(q_pos_t.numel())
            tgt_col = tgt_t[:, None]
            for t_i, tau in enumerate(ENS_TEMPS):
                sc = lg_sel * (1.0 / float(tau)) if abs(tau - 1.0) > 1e-6 else lg_sel
                lp_mat[t_i, off_w : off_w + m_w] = sc.gather(1, tgt_col).squeeze(1) - torch.logsumexp(sc, dim=-1)
    del cached_windows
    if use_ddp and tot_scored > 0:
        dist.all_reduce(lp_mat, op=dist.ReduceOp.SUM)

    ens_trace = {
        "lp_mat": lp_mat.detach().cpu(),
        "tok_doc": tok_doc_np,
        "doc_bytes": doc_bytes_np,
    }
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
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return chosen, info, ens_trace


def calibrate_ensemble_blend(trace_a: dict | None, trace_b: dict | None, smoke_mode: bool = False):
    """Exact 1D target-logprob calibration of `(w_A, w_B, tau_A, tau_B)` on unseen singleton repos (`< 5 ms`)."""
    default_cfg = {"weights": [0.5, 0.5], "temps": [1.0, 1.0], "use_bos_sink": True}
    if trace_a is None or trace_b is None:
        return default_cfg, {"status": "default_no_trace"}
    lp_a = trace_a["lp_mat"]
    lp_b = trace_b["lp_mat"]
    tok_doc = trace_a["tok_doc"]
    doc_bytes = trace_a["doc_bytes"]
    if lp_a.shape != lp_b.shape or lp_a.shape[1] == 0:
        return default_cfg, {"status": "default_empty"}

    valid_docs = np.flatnonzero(doc_bytes > 0)
    tot_bytes = float(doc_bytes[valid_docs].sum())
    if len(valid_docs) == 0 or tot_bytes <= 0:
        return default_cfg, {"status": "default_zero_bytes"}

    ln2 = math.log(2.0)
    n_docs = len(doc_bytes)
    tok_doc_t = torch.from_numpy(tok_doc).long()
    valid_t = torch.from_numpy(valid_docs).long()
    d_bytes_t = torch.from_numpy(doc_bytes[valid_docs]).double()

    def _eval_pair(ia: int, ib: int, w_a: float):
        lw_a = math.log(max(1e-8, w_a))
        lw_b = math.log(max(1e-8, 1.0 - w_a))
        nll_bits = -(torch.logaddexp(lp_a[ia] + lw_a, lp_b[ib] + lw_b).double()) / ln2
        d_bits = torch.zeros(n_docs, dtype=torch.float64)
        d_bits.scatter_add_(0, tok_doc_t, nll_bits)
        bpb_tot = float(d_bits.index_select(0, valid_t).sum().item() / tot_bytes)
        per_doc = (d_bits.index_select(0, valid_t) / d_bytes_t).numpy()
        return bpb_tot, per_doc

    idx_t1 = ENS_TEMPS.index(1.00)
    bpb_only_a = float((-(lp_a[idx_t1].double()) / ln2).sum().item() / tot_bytes)
    bpb_only_b = float((-(lp_b[idx_t1].double()) / ln2).sum().item() / tot_bytes)
    base_bpb, base_per_doc = _eval_pair(idx_t1, idx_t1, 0.50)

    best_bpb = base_bpb
    best_cfg = (0.50, 1.00, 1.00)
    best_wins = 0.5
    w_grid = (0.36, 0.41, 0.45, 0.48, 0.50, 0.52, 0.55, 0.59, 0.64)
    for ia, ta in enumerate(ENS_TEMPS):
        for ib, tb in enumerate(ENS_TEMPS):
            for w_a in w_grid:
                bpb_c, pdoc_c = _eval_pair(ia, ib, w_a)
                gain = base_bpb - bpb_c
                wins = float(np.mean(pdoc_c < base_per_doc - 1e-6))
                if gain >= 0.00015 and wins >= (0.50 if smoke_mode else 0.58) and bpb_c < best_bpb:
                    best_bpb = bpb_c
                    best_cfg = (w_a, ta, tb)
                    best_wins = wins

    w_raw, ta_raw, tb_raw = best_cfg
    shrink = 0.85
    w_a_fin = round(0.50 + shrink * (w_raw - 0.50), 4)
    w_b_fin = round(1.0 - w_a_fin, 4)
    ta_fin = round(1.0 + shrink * (ta_raw - 1.0), 4)
    tb_fin = round(1.0 + shrink * (tb_raw - 1.0), 4)

    ens_cfg = {
        "weights": [w_a_fin, w_b_fin],
        "temps": [ta_fin, tb_fin],
        "use_bos_sink": True,
    }
    info = {
        "status": "calibrated" if best_bpb < base_bpb - 1e-6 else "uniform_50_50",
        "member_a_bpb": round(bpb_only_a, 6),
        "member_b_bpb": round(bpb_only_b, 6),
        "uniform_ens_bpb": round(base_bpb, 6),
        "best_ens_bpb": round(best_bpb, 6),
        "ens_gain_over_best_single_bpb": round(min(bpb_only_a, bpb_only_b) - best_bpb, 6),
        "weights": [w_a_fin, w_b_fin],
        "temps": [ta_fin, tb_fin],
        "win_rate_vs_uniform": round(best_wins, 3),
    }
    return ens_cfg, info


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def _parse_int_tuple(csv_str: str):
    if not csv_str or not csv_str.strip():
        return ()
    return tuple(int(x.strip()) for x in csv_str.split(",") if x.strip())


def _build_member_spec(member_idx: int, n_members: int, args, ctok: M.CopyTikTok, eot_id: int, T_final: int) -> dict:
    preset_arg = str(args.member_preset).strip().lower()
    if preset_arg in ("member_a", "member_b"):
        preset = preset_arg if n_members == 1 else ("member_a" if member_idx % 2 == 0 else "member_b")
    elif n_members >= 2:
        preset = "member_a" if member_idx % 2 == 0 else "member_b"
    else:
        preset = "cli"

    L_cur = int(args.layers)
    ffn_layers_tup = tuple(i for i in _parse_int_tuple(args.ffn_layers) if 0 <= i < L_cur)
    win_sched = tuple(int(x.strip()) for x in args.window_schedule.split(",") if x.strip()) if args.window_schedule else None
    enc_win_sched = _parse_int_tuple(args.enc_window_schedule) or (1024, 2048, 8192, -1)
    holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())

    if preset == "member_b":
        m_name = "member_b"
        m_seed = int(args.seed) + 1337 * max(1, member_idx)
        surf_seed = 1337 * max(1, member_idx)
        base_cfg = dict(M.CONFIG_MEMBER_B)
        use_mhc = False
        use_ced = False
        use_vo_rope = False
        unet_skips = True
        use_engram = True
        d_ff_cur = int(args.d_ff_b)
        use_em_resp = bool(args.use_em_resp_b)
        w_sched = win_sched if win_sched else (512, 1536, 4096, -1)
    elif preset == "member_a":
        m_name = "member_a"
        m_seed = int(args.seed) + 1337 * member_idx
        surf_seed = 1337 * member_idx
        base_cfg = dict(M.CONFIG_MEMBER_A)
        use_mhc = bool(args.use_mhc)
        use_ced = bool(args.use_ced)
        use_vo_rope = bool(args.use_vo_rope)
        unet_skips = (not use_mhc) and bool(args.unet_skips)
        use_engram = False
        d_ff_cur = int(args.d_ff)
        use_em_resp = False
        w_sched = win_sched if win_sched else enc_win_sched
    else:
        m_name = "single"
        m_seed = int(args.seed)
        surf_seed = 0
        base_cfg = dict(M.CONFIG)
        use_mhc = bool(args.use_mhc)
        use_ced = bool(args.use_ced)
        use_vo_rope = bool(args.use_vo_rope)
        unet_skips = (not use_mhc) and bool(args.unet_skips)
        use_engram = bool(args.use_engram)
        d_ff_cur = int(args.d_ff_b if use_engram else args.d_ff)
        use_em_resp = bool(args.use_em_resp_b and use_engram)
        w_sched = win_sched if win_sched else enc_win_sched

    eng_b_raw = max(8, int(args.engram_buckets))
    eng_buckets = 1 << max(3, int(eng_b_raw).bit_length() - 1) if use_engram else 0

    mcfg = dict(
        base_cfg,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        eot_id=eot_id,
        layers=L_cur,
        enc_layers=(int(args.enc_layers) if use_ced else 0),
        enc_kv_heads=(int(args.enc_kv_heads) if use_ced else int(args.kv_heads)),
        ced_every=int(args.ced_every),
        dec_window_loc=int(args.ced_loc_window),
        dec_window_swa=int(args.short_window),
        ffn_layers=ffn_layers_tup,
        d_ff=d_ff_cur,
        hidden=int(args.hidden),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        gate_groups=int(args.gate_groups),
        head_dim=int(args.head_dim),
        rope_dim=int(args.rope_dim),
        seq_len=T_final,
        short_window=int(args.short_window),
        window_pattern=str(args.window_pattern),
        window_schedule=w_sched,
        rope_theta=float(args.rope_theta),
        use_mhc=use_mhc,
        mhc_streams=(int(args.mhc_streams) if use_mhc else 1),
        mhc_sinkhorn_iters=int(args.mhc_sinkhorn_iters),
        use_ced=use_ced,
        use_vo_rope=use_vo_rope,
        use_layout_rope=bool(args.use_layout_rope),
        unet_skips=unet_skips,
        global_shift_nope=bool(args.global_shift_nope),
        use_surf_emb=bool(args.use_surf_emb),
        surf_dim=int(args.surf_dim),
        surf_seed=surf_seed,
        use_engram=use_engram,
        engram_heads=int(args.engram_heads),
        engram_buckets=eng_buckets,
        engram_dim=int(args.engram_dim),
        resid_drop_p=float(args.resid_drop_p),
        diag_beta_low=float(args.diag_beta_low),
        diag_beta_high=float(args.diag_beta_high),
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
    return {
        "name": m_name,
        "seed": m_seed,
        "mcfg": mcfg,
        "use_em_resp": use_em_resp,
    }


def train_single_member(
    member_idx: int,
    n_members: int,
    spec: dict,
    budget_s: float,
    args,
    ctok: M.CopyTikTok,
    tagger: ToolArgsTokenTagger,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    shard_of: np.ndarray,
    eff_shards: int,
    sess_hashes: np.ndarray,
    p_inc: np.ndarray,
    repo_ids: np.ndarray,
    holdout_set: set,
    stages: list,
    w_tc_shell: float,
    w_reply: float,
    anneal_min: float,
    to_esc_lut_gpu: torch.Tensor,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    t_wall0: float,
    active_loader_ref: list,
    offload_to_cpu: bool = False,
):
    m_name = spec["name"]
    m_seed = int(spec["seed"])
    mcfg = dict(spec["mcfg"])
    use_em_resp = bool(spec["use_em_resp"])
    eot_id = int(mcfg.get("eot_id", -1))

    torch.manual_seed(m_seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = M.MHGAUCED(mcfg).to(device)
    model.set_vocab_tables(ctok, canon_lut=tagger.canon_lut)
    model.reset_parameters(m_seed)
    model.train()

    layer_windows = [-1 if blk.is_ced_dual else int(blk.window) for blk in model.layers]
    resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=m_seed + 777)

    def pack_fn(T_stage: int, ep: int):
        cw = min(int(args.ctx_warmup), T_stage // 4)
        return pack_epoch_sharded_bins(
            offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
            one_win_per_sess=bool(args.one_win_per_sess),
            ctx_warmup=cw,
            epoch=ep,
            layer_windows=layer_windows,
        )

    epoch_cache = {}
    for (T_s, _, _) in stages:
        if (T_s, 0) not in epoch_cache:
            epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

    _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])
    dual_attn_ok = (
        M.get_dual_attn_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["enc_kv_heads"], mcfg["head_dim"])
        if (device.type == "cuda" and mcfg["use_ced"])
        else False
    )
    smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device) if args.smem_ce else False

    opt = OZ.ShardedSplitMuonH(
        model, rank=rank, world=world,
        horizon_b2=bool(args.horizon_b2),
        mom_warm_steps=200,
    )
    if args.compile and device.type == "cuda":
        opt.warmup_compiled_helpers()

    eng_opt = None
    if bool(mcfg.get("use_engram", False)) and model.engram_table is not None:
        eng_opt = OZ.SparseLazyEngramOptimizer(model, rank=rank, world=world)
        model.set_engram_gather_fn(eng_opt.gather)

    layout_rope = M.LayoutRoPE(
        ctok, device, eot_id, mcfg["rope_dim"], mcfg["rope_theta"], use_layout=bool(mcfg["use_layout_rope"])
    )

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
    conj_cat_lut = torch.tensor(
        [True, False, True, True, False, False, True, True, True],
        dtype=torch.bool, device=device,
    )
    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
    has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)

    max_mb_toks = max(
        min(max(1, B_s // world), max(1, int(args.max_micro_toks) // max(1, T_s))) * T_s
        for (T_s, B_s, _) in stages
    )
    ce_chunk_eff = min(int(args.ce_chunk), max_mb_toks)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world
    )
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]

    base_scale = (512.0 / float(mcfg["hidden"])) ** 0.5 * float(args.lr_mult)
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    head_works = []
    anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
    anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
    drop_p_max = max(0.0, float(mcfg.get("resid_drop_p", 0.0)))

    use_direct_leaf = (
        ((device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON))
        and bool(M.TK._HAS_TRITON)
        and len(model.layers) > 0
        and int(mcfg["head_dim"]) == 64
        and int(mcfg.get("rope_dim", 32)) in (0, 32)
        and int(mcfg.get("gate_groups", 2)) in (1, 2)
        and all(not (blk.do_shift and not blk.use_holo) for blk in model.layers)
    )

    def compute_aux_schedules(t_frac: float):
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
        drop_cur = drop_p_max * stg12_scale
        if use_em_resp:
            p_em = min(1.0, max(0.0, (t_frac - args.stage2_end) / max(1e-6, 1.0 - args.stage2_end)))
            r_fl_cur = (1.0 - p_em) * float(args.em_resp_floor) + p_em * 0.65
            r_up_cur = (1.0 - p_em) * float(args.em_resp_up) + p_em * 1.06
        else:
            r_fl_cur, r_up_cur = 1.0, 1.0
        return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, drop_cur, r_fl_cur, r_up_cur

    def run_step(
        batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
        t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None,
    ):
        ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid, cu_cpu = batch_tuple
        do_prof = (prof_tag is not None) and (rank == 0) and (device.type == "cuda")
        if do_prof:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev3 = torch.cuda.Event(enable_timing=True)
            ev4 = torch.cuda.Event(enable_timing=True)
            ev0.record()

        vf = valid.to(torch.float32)
        cat_idx = cat_tgt.long()
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, drop_cur, r_fl_cur, r_up_cur = compute_aux_schedules(t_frac_cur)
        model.set_drop_p(drop_cur)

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

        bl_tot = max(1, ids.numel() // max(1, cur_T))
        if use_em_resp and r_fl_cur < 0.9999:
            copy_odds_tot = CK.compute_batch_copy_odds(
                ids.view(bl_tot, cur_T),
                tgt.view(bl_tot, cur_T),
                to_esc_lut_gpu,
                bos_id=int(ctok.bos_id),
                doc_keep=doc_keep.view(bl_tot, cur_T),
            )
        else:
            copy_odds_tot = None

        w_sum_t = w_tot.sum()
        w_work = (
            dist.all_reduce(w_sum_t, op=dist.ReduceOp.AVG, async_op=True)
            if (use_ddp and world > 1)
            else None
        )

        mb_seqs = max(1, int(args.max_micro_toks) // max(1, cur_T))
        n_mb = (bl_tot + mb_seqs - 1) // mb_seqs

        opt.zero_grads()
        if eng_opt is not None:
            eng_opt.zero_grads()
        head_works.clear()

        loss_tot = torch.zeros((), dtype=torch.float32, device=device)
        for mb in range(n_mb):
            s0 = mb * mb_seqs
            s1 = min(bl_tot, s0 + mb_seqs)
            bl_mb = s1 - s0
            tok0 = s0 * cur_T
            tok1 = s1 * cur_T
            if n_mb == 1:
                ids_mb = ids
                cu_mb = cu
                mx_mb = mx
                pos_mb = pos_ids
                dk_mb = doc_keep
                tgt_mb = tgt
                w_mb = w_tot
                am_mb = a_mask
                ct_mb = conj_tgt
                od_mb = copy_odds_tot
            else:
                i0 = int(np.searchsorted(cu_cpu, tok0))
                i1 = int(np.searchsorted(cu_cpu, tok1))
                ids_mb = ids[tok0:tok1]
                cu_mb = cu[i0 : i1 + 1] - tok0
                mx_mb = int(np.max(cu_cpu[i0 + 1 : i1 + 1] - cu_cpu[i0 : i1])) if i1 > i0 else (bl_mb * cur_T)
                pos_mb = pos_ids[tok0:tok1]
                dk_mb = doc_keep[tok0:tok1]
                tgt_mb = tgt[tok0:tok1]
                w_mb = w_tot[tok0:tok1]
                am_mb = a_mask[tok0:tok1]
                ct_mb = conj_tgt[tok0:tok1] if conj_tgt is not None else None
                od_mb = copy_odds_tot[tok0:tok1] if copy_odds_tot is not None else None

            cos_mb, sin_mb = layout_rope(ids_mb.view(bl_mb, cur_T), pos_mb)
            log_pos_mb = torch.log1p(pos_mb.to(torch.float32) * (1.0 / 16.0))
            sink_mb = (~dk_mb) | (ids_mb == eot_id) if eot_id >= 0 else (~dk_mb)

            if use_direct_leaf:
                h_mb = model.hidden(
                    ids_mb, cos_mb, sin_mb, dk_mb, cu_mb, mx_mb,
                    log_pos=log_pos_mb, sink_local=sink_mb,
                    bf16_layer_views=opt.bf16_layer_views,
                    w_ve_all_leaf=opt.w_ve_all_leaf,
                    w_kv_enc_leaf=opt.w_kv_enc_leaf,
                )
            else:
                h_mb = model.hidden(ids_mb, cos_mb, sin_mb, dk_mb, cu_mb, mx_mb, log_pos=log_pos_mb, sink_local=sink_mb)
            if do_prof and mb == 0:
                ev1.record()

            is_last_mb = (mb == n_mb - 1)
            loss_mb = CK.FusedDenseBF16CE.apply(
                h_mb, opt.head_act, tgt_mb, w_mb, am_mb,
                w_sum_t, (w_work if mb == 0 else None), 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                ct_mb, beta_conj_cur, True,
                od_mb, r_fl_cur, r_up_cur,
                (mb > 0), is_last_mb,
            )
            loss_mb.backward()
            if eng_opt is not None:
                eng_opt.flush_microbatch_grads()
            loss_tot = loss_tot + loss_mb.detach()
            del h_mb, loss_mb

        if do_prof:
            ev3.record()

        if not use_direct_leaf:
            for l_idx, blk in enumerate(model.layers):
                views = opt.bf16_layer_views[l_idx]
                w_uvqk_leaf, wo_leaf = views[0], views[1]
                w_uvqk_leaf.grad = torch.cat(
                    [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                ).to(w_uvqk_leaf.dtype)
                wo_leaf.grad = blk.w_o.weight.grad.to(wo_leaf.dtype)
                if len(views) == 4 and blk.has_ffn:
                    views[2].grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0).to(views[2].dtype)
                    views[3].grad = blk.w_down.weight.grad.to(views[3].dtype)
            if opt.w_ve_all_leaf is not None:
                opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0).to(opt.w_ve_all_leaf.dtype)
            if opt.w_kv_enc_leaf is not None and model.w_k_enc is not None and model.w_v_enc is not None:
                opt.w_kv_enc_leaf.grad = torch.cat([model.w_k_enc.weight.grad, model.w_v_enc.weight.grad], dim=0).to(opt.w_kv_enc_leaf.dtype)
            for p in opt.muon_params:
                p.grad = None

        st = opt.step(
            lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
        )
        if eng_opt is not None:
            eng_opt.step(adam_lr_cur)

        if do_prof:
            ev4.record()
            ev4.synchronize()
            print(
                f"[prof_cuda_events {m_name} {prof_tag} n_mb={n_mb}] mb0_fwd={ev0.elapsed_time(ev1):.2f}ms "
                f"all_mb_fwd_bwd={ev0.elapsed_time(ev3):.2f}ms opt={ev3.elapsed_time(ev4):.2f}ms "
                f"total={ev0.elapsed_time(ev4):.2f}ms",
                flush=True,
            )
        if not use_direct_leaf:
            opt.sync_fp32_to_model()
        return loss_tot, st

    # Kernel & allocator warmup across stage `(T_s, B_s)` shapes + worst-case `mx = T_final` OOM preflight!
    init_sd = {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if k != "engram_table"
    }
    init_eng_sh = eng_opt.master_sh.detach().clone() if eng_opt is not None else None

    cur_T, cur_B, _ = stages[0]
    for s_i, (T_s, B_s, _) in enumerate(stages):
        if device.type != "cuda" and s_i > 0:
            break
        cur_T, cur_B = T_s, B_s
        n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
        warm_tf = 0.05 if s_i < 2 else 0.80
        warm_loader = StageLoader(
            toks, cats_mmap, T_s, B_s, rank, world, m_seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        )
        active_loader_ref[0] = warm_loader
        for _ in range(n_warm):
            b_warm = warm_loader.next(device)
            run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
        warm_loader.stop()
        active_loader_ref[0] = None

        # Worst-case unsplit `mx = T_s` preflight on final stage to guarantee zero stage-transition OOM!
        if device.type == "cuda" and s_i == len(stages) - 1:
            bl_wc = max(1, B_s // world)
            N_wc = bl_wc * T_s
            cu_wc_np = np.arange(0, (bl_wc + 1) * T_s, T_s, dtype=np.int32)
            ids_wc = torch.randint(0, max(2, ctok.vocab_size - 16), (N_wc,), device=device, dtype=torch.long)
            ids_wc[0::T_s] = int(ctok.bos_id)
            cu_wc = torch.from_numpy(cu_wc_np).to(device=device, dtype=torch.int32)
            pos_wc = torch.arange(T_s, device=device, dtype=torch.long).repeat(bl_wc)
            dk_wc = pos_wc > 0
            tgt_wc = torch.roll(ids_wc, shifts=-1, dims=0)
            cat_wc = torch.full((N_wc,), 6, device=device, dtype=torch.uint8)
            val_wc = torch.ones((N_wc,), device=device, dtype=torch.bool)
            val_wc[T_s - 1 :: T_s] = False
            run_step((ids_wc, cu_wc, T_s, pos_wc, dk_wc, tgt_wc, cat_wc, val_wc, cu_wc_np), 0.0, 0.0, 1.0, 0.0, t_frac_cur=0.10)
            del ids_wc, cu_wc, pos_wc, dk_wc, tgt_wc, cat_wc, val_wc

    model.load_state_dict(init_sd, strict=False)
    del init_sd
    if eng_opt is not None and init_eng_sh is not None:
        eng_opt.sync_table_from_shard(init_eng_sh)
        eng_opt.reset_from_model()
        del init_eng_sh
    opt.reset_from_model()
    opt.zero_grads()

    cur_stage_idx = 0
    cur_T, cur_B, cur_end_frac = stages[0]
    base_bt = float(max(1, cur_T * cur_B))
    cur_batch_mult = 1.0
    loader = StageLoader(
        toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        start_ep=0, start_frac=0.0,
    )
    active_loader_ref[0] = loader
    first_batch = loader.next(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    if use_ddp:
        dist.barrier()

    peak_warm_gb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if device.type == "cuda" else 0.0
    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters())
        n_ve = sum(blk.w_ve.weight.numel() for blk in model.layers)
        n_eng = int(model.engram_table.numel()) if model.engram_table is not None else 0
        print(
            f"[member_setup {member_idx+1}/{n_members}:{m_name}] seed={m_seed} budget={budget_s:.1f}s "
            f"wall_so_far={time.perf_counter()-t_wall0:.1f}s peak_warm_vram={peak_warm_gb:.2f}GB "
            f"params={(n_params+n_eng)/1e6:.2f}M(dense={(n_params-n_ve)/1e6:.2f}M+ve={n_ve/1e6:.2f}M+engram={n_eng/1e6:.2f}M) "
            f"L={mcfg['layers']} d_ff={mcfg['d_ff']} mhc={mcfg['use_mhc']} ced={mcfg['use_ced']}(dual_fa2={dual_attn_ok}) "
            f"vo_rope={mcfg['use_vo_rope']} unet={mcfg['unet_skips']} surf={mcfg['use_surf_emb']} "
            f"em_resp={use_em_resp} swa={bool(args.use_swa)}(@{args.swa_start:.2f}) max_mb_toks={max_mb_toks} "
            f"FA3=({fa3_glob},{fa3_win}) smem_ce={smem_ok}",
            flush=True,
        )

    t_loop0 = time.perf_counter()
    step = 0
    stage_steps = 0
    stage_start_s = 0.0
    total_tokens = 0
    stage_log = []
    ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
    elapsed_s = 0.0
    avg_dt = 0.25
    last_sync_step = 0
    last_sync_tot = 0.0

    while True:
        step += 1
        stage_steps += 1
        total_tokens += cur_B * cur_T
        batch_cur = first_batch if step == 1 else loader.next(device)
        if step == 1:
            first_batch = None

        if args.max_steps > 0:
            t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
        else:
            est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
            t_frac_sched = min(1.0, est_tot / max(1.0, budget_s))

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

        est_after = last_sync_tot + (step - last_sync_step) * avg_dt
        near_boundary = (
            step <= 4
            or (step % 8 == 0)
            or (args.max_steps > 0 and step >= args.max_steps)
            or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
            or (args.max_steps == 0 and est_after >= max(0.0, budget_s - 6.0))
        )
        if near_boundary:
            if device.type == "cuda":
                torch.cuda.synchronize()
            if rank == 0:
                ctrl_t[0] = float(time.perf_counter() - t_loop0)
            if use_ddp:
                dist.broadcast(ctrl_t, src=0)
            new_tot = float(ctrl_t.item())
            if step > last_sync_step:
                avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
            last_sync_tot = new_tot
            last_sync_step = step
            elapsed_s = new_tot
        else:
            elapsed_s = est_after

        go = (elapsed_s < budget_s) if args.max_steps == 0 else (step < args.max_steps)

        if bool(args.use_swa) and (t_frac_sched >= float(args.swa_start) or not go):
            if (step % max(1, int(args.swa_every)) == 0) or (not go):
                opt.accumulate_swa()
                if eng_opt is not None:
                    eng_opt.accumulate_swa()

        if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
            anll, acnt = args_stats_out
            args_nll = float((anll / acnt.clamp(min=1.0)).item())
            stg_dt = max(1e-6, elapsed_s - stage_start_s)
            stg_step_s = stg_dt / max(1, stage_steps)
            stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
            print(
                f"[{m_name}] step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                f"loop_t={elapsed_s:6.1f}s wall={time.perf_counter()-t_wall0:6.1f}s "
                f"step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} swa={opt.swa_n} "
                f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                flush=True,
            )

        if not go or (args.max_steps > 0 and step >= args.max_steps):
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
        if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
            if args.max_steps == 0 and not near_boundary:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                if rank == 0:
                    ctrl_t[0] = float(time.perf_counter() - t_loop0)
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                elapsed_s = float(ctrl_t.item())
                last_sync_tot = elapsed_s
                last_sync_step = step
                t_frac_next = elapsed_s / max(1.0, budget_s)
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
                active_loader_ref[0] = None
                cur_stage_idx += 1
                cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                cur_batch_mult = float(cur_T * cur_B) / base_bt
                stage_steps = 0
                stage_start_s = elapsed_s
                loader = StageLoader(
                    toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    start_ep=ep_next, start_frac=frac_next,
                )
                active_loader_ref[0] = loader
                if rank == 0:
                    print(
                        f"[{m_name} stage-> {cur_stage_idx+1}] loop_t={elapsed_s:.2f}s wall={time.perf_counter()-t_wall0:.1f}s "
                        f"step={step} -> T={cur_T} B={cur_B} bm={cur_batch_mult:.2f} (ep={ep_next}, frac={frac_next:.3f})",
                        flush=True,
                    )

    loader.stop()
    active_loader_ref[0] = None
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_train_done = float(time.perf_counter() - t_loop0) if rank == 0 else elapsed_s

    model.set_drop_p(0.0)
    model.set_engram_gather_fn(None)
    model.eval()
    swa_applied = False
    swa_snapshots = int(opt.swa_n)
    if bool(args.use_swa) and opt.swa_n >= 2:
        opt.apply_swa_to_master()
        if eng_opt is not None and eng_opt.swa_n >= 2:
            eng_opt.sync_table_from_shard(eng_opt.swa_sh)
        swa_applied = True
    row_nu_final = opt.sync_fp32_to_model()
    model.fold_surface_rows()
    head_fisher = build_head_fisher_precond(
        row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
    )
    peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if device.type == "cuda" else 0.0

    del ce_ws, opt, eng_opt, epoch_cache, resampler
    model._packed_ws = None
    model.mark_weights_dirty()
    if offload_to_cpu and device.type == "cuda":
        model = model.cpu()
        head_fisher = head_fisher.cpu()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    m_summary = {
        "name": m_name,
        "seed": m_seed,
        "steps": step,
        "total_tokens": int(total_tokens),
        "loop_s": round(t_train_done, 3),
        "mean_step_s": round(t_train_done / max(1, step), 5),
        "tokens_per_s": int(round(total_tokens / max(1e-6, t_train_done))),
        "stages": stage_log,
        "swa_applied": swa_applied,
        "swa_snapshots": swa_snapshots,
        "use_em_resp": use_em_resp,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "smem_ce": bool(smem_ok),
        "dual_attn_fa2": bool(dual_attn_ok),
        "ce_chunk": int(ce_chunk_eff),
    }
    return model, head_fisher, m_summary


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
            dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=300))
        else:
            os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
            dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=300))
            device = torch.device("cpu")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    retok_tmp_dir = None
    active_loader_ref = [None]
    _run_ok = False
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        train_dir = os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)

        need_holdout = bool(args.dyn_eval or args.use_pointer or args.use_rendercopy)
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if (rank == 0 and not args.smoke) else None

        pre_hold_src = set()
        if need_holdout and args.dyn_holdout_docs > 0 and len(src_offs) >= 64:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(len(src_offs), size=min(160, len(src_offs) // 6), replace=False)
            pre_hold_src = set(int(x) for x in cand_pool)

        # 1. Fit shared CopyTikTok BPE (`V=32,768`) strictly on `/data/train`
        t_tok0 = time.perf_counter()
        if rank == 0:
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
            )
            ctok.save(tok_out_tmp)
        if use_ddp:
            dist.barrier()
        if rank != 0:
            ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 2. Fused single-pass parallel re-tokenization + L1-hot 9-category pre-tagging (`pretag_s = 0.0s`)
        tagger = ToolArgsTokenTagger(ctok)
        toks, cats_mmap, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp, tagger=tagger
        )
        pretag_s = 0.0
        if cats_mmap is None:
            cats_mmap, pretag_s = pretag_corpus_parallel(
                toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
            )
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 3. Join overlapped metadata scan + Within-Repo PPS + 3-Way Unseen Split (`holdout_docs`, `ptr_oos_docs`, `ptr_stage1_docs`)
        if rank == 0:
            if meta_scanner is not None:
                raw_meta, meta_s, meta_err = meta_scanner.join()
            else:
                raw_meta, meta_s, meta_err = None, 0.0, "skipped_smoke"
            if raw_meta is not None and len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_meta
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            else:
                meta = raw_meta
            prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                toks, offs, tagger, args.stratify_shards, args.seed + 1000
            )
            k_val = int(args.dyn_holdout_docs) if need_holdout else 0
            k_oos = int(args.ptr_oos_docs) if (args.use_pointer and int(args.ptr_iters) > 0) else 0
            if (0 < args.max_steps <= 16 or args.smoke) and need_holdout:
                k_val = min(max(2, k_val), max(2, len(offs) // 24))
                k_oos = min(max(2, k_oos), max(2, len(offs) // 24))
            all_unseen = list(pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_val + k_oos, args.seed, args.seq_len))
            split_rng = np.random.default_rng((args.seed, 90210))
            split_rng.shuffle(all_unseen)
            holdout_docs = sorted(all_unseen[:k_val])
            ptr_oos_docs = sorted(all_unseen[k_val:])
            holdout_set = set(all_unseen)
            p_inc, repo_ids, sel_stats = compute_selection_plan(
                offs, meta, prompt_hashes, holdout_set,
                T=args.seq_len,
                one_win_per_sess=bool(args.one_win_per_sess),
                tier_a_frac=args.tier_a_frac,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
            )
            doc_lens_all = offs[:, 1] - offs[:, 0]
            s1_pool = [
                i for i in range(len(offs))
                if (i not in holdout_set) and int(doc_lens_all[i]) >= max(16, min(512, args.seq_len // 4))
            ]
            k_s1 = min(len(s1_pool), max(8, int(args.ptr_stage1_docs)))
            if k_s1 > 0:
                s1_rng = np.random.default_rng((args.seed, 314159))
                ptr_stage1_docs = sorted(int(x) for x in s1_rng.choice(s1_pool, size=k_s1, replace=False))
            else:
                ptr_stage1_docs = []
            plan_pkg = (
                sess_hashes, shard_of, n_prompts, eff_shards,
                holdout_docs, ptr_oos_docs, ptr_stage1_docs,
                p_inc, repo_ids, sel_stats, meta_s, meta_err,
            )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            sess_hashes, shard_of, n_prompts, eff_shards,
            holdout_docs, ptr_oos_docs, ptr_stage1_docs,
            p_inc, repo_ids, sel_stats, meta_s, meta_err,
        ) = plan_pkg
        holdout_set = set(holdout_docs) | set(ptr_oos_docs)

        holdout_texts = []
        for d_i in holdout_docs:
            src_i = int(doc_indices[d_i])
            slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
            s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
            holdout_texts.append(s_txt)

        # 4. Build 3-Stage Progressive Context schedule + compile shared kernels once
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(256, T_final // 2)
            B1 = B_final
            T2 = T_final
            B2 = max(world, ((B_final // 2) // world) * world)
            T3 = T_final
            B3 = B_final
            stages = [
                (T1, B1, float(args.stage1_end)),
                (T2, B2, float(args.stage2_end)),
                (T3, B3, 2.0),
            ]
        else:
            stages = [(T_final, B_final, 2.0)]

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()

        _, emit_t_shared, _ = RH.build_pointer_tables(ctok, tagger.canon_lut)
        to_esc_lut_gpu = emit_t_shared[1].to(device=device, dtype=torch.long)
        del emit_t_shared

        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        n_members = max(1, int(args.ensemble_k))
        member_specs = [
            _build_member_spec(m_i, n_members, args, ctok, eot_id, T_final)
            for m_i in range(n_members)
        ]

        if rank == 0:
            print(
                f"[corpus_ready] wall={time.perf_counter()-t_wall0:.1f}s ensemble_k={n_members} "
                f"tok_fit={t_tok_fit:.1f}s retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} "
                f"holdout={len(holdout_docs)} ptr_oos={len(ptr_oos_docs)} ptr_s1={len(ptr_stage1_docs)} "
                f"stages={[(t, b, e) for (t, b, e) in stages]}",
                flush=True,
            )

        # 5. Train ensemble members sequentially with dynamic wall-clock budget split + CPU offload
        models = []
        head_fishers = []
        member_summaries = []
        tw_t = torch.zeros(1, dtype=torch.float32, device=device)

        for m_i, m_spec in enumerate(member_specs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()
            if rank == 0:
                tw_t[0] = float(time.perf_counter() - t_wall0)
            if use_ddp:
                dist.broadcast(tw_t, src=0)
            wall_before_m = float(tw_t.item())
            rem_members = max(1, n_members - m_i)
            if args.train_seconds > 0.0:
                m_budget_s = float(args.train_seconds) / float(n_members)
            else:
                rem_total_s = max(20.0 * rem_members, float(args.target_train_wall) - wall_before_m - float(args.post_cal_reserve_s))
                m_budget_s = rem_total_s / float(rem_members)

            offload_m = (n_members > 1) and (m_i < n_members - 1)
            m_mod, m_fisher, m_sum = train_single_member(
                member_idx=m_i,
                n_members=n_members,
                spec=m_spec,
                budget_s=m_budget_s,
                args=args,
                ctok=ctok,
                tagger=tagger,
                toks=toks,
                cats_mmap=cats_mmap,
                offs=offs,
                shard_of=shard_of,
                eff_shards=eff_shards,
                sess_hashes=sess_hashes,
                p_inc=p_inc,
                repo_ids=repo_ids,
                holdout_set=holdout_set,
                stages=stages,
                w_tc_shell=w_tc_shell,
                w_reply=w_reply,
                anneal_min=anneal_min,
                to_esc_lut_gpu=to_esc_lut_gpu,
                device=device,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                t_wall0=t_wall0,
                active_loader_ref=active_loader_ref,
                offload_to_cpu=offload_m,
            )
            models.append(m_mod)
            head_fishers.append(m_fisher)
            member_summaries.append(m_sum)

        # Bring any offloaded members back to GPU (`~3.7 GB` total for K=2) for unified 4-stage post-calibration!
        for m_i in range(len(models)):
            if next(models[m_i].parameters()).device != device:
                models[m_i]._packed_ws = None
                models[m_i] = models[m_i].to(device)
                models[m_i].set_vocab_tables(ctok, canon_lut=tagger.canon_lut)
                models[m_i].mark_weights_dirty()
                models[m_i].eval()
            head_fishers[m_i] = head_fishers[m_i].to(device)

        # 6. Unified 4-Stage Post-Calibration (`DynEval -> Prob-Blend -> 2-Stage Wolpert Pointer -> RenderCopyV2`)
        t_post0 = time.perf_counter()
        smoke_mode = bool(args.smoke or (0 < args.max_steps <= 16))

        dyn_cfgs = []
        dyn_infos = []
        ens_traces = []
        for m_i, m_mod in enumerate(models):
            if args.dyn_eval:
                d_cfg, d_inf, e_tr = calibrate_dynamic_eval(
                    m_mod, ctok, head_fishers[m_i], holdout_texts,
                    seq_len=T_final, dyn_chunk=args.dyn_chunk,
                    device=device, rank=rank, world=world, use_ddp=use_ddp,
                    smoke_mode=smoke_mode,
                )
            else:
                d_cfg = {"enabled": False, "lr_head": 0.0, "chunk": int(args.dyn_chunk)}
                d_inf = {"status": "disabled"}
                e_tr = None
            dyn_cfgs.append(d_cfg)
            dyn_infos.append(d_inf)
            ens_traces.append(e_tr)

        if n_members >= 2:
            ens_cfg, ens_info = calibrate_ensemble_blend(ens_traces[0], ens_traces[1], smoke_mode=smoke_mode)
        else:
            ens_cfg = {"weights": [1.0], "temps": [1.0], "use_bos_sink": True}
            ens_info = {"status": "single_member"}
        del ens_traces

        ptr = None
        ptr_info = {"status": "disabled"}
        if args.use_pointer and int(args.ptr_iters) > 0:
            ptr, ptr_info = RH.fit_session_pointer(
                models, ctok, toks, cats_mmap, offs, tagger.canon_lut,
                rank=rank, world=world, seed=args.seed,
                holdout_indices=holdout_docs, out_dir=args.out,
                n_stage1_iters=int(args.ptr_iters),
                n_stage2_iters=int(args.ptr_stage2_iters),
                ptr_stage1_indices=ptr_stage1_docs,
                ptr_oos_indices=ptr_oos_docs,
                ens_cfg=ens_cfg,
                dyn_cfgs=dyn_cfgs,
                head_fishers=head_fishers,
                d_qk=int(args.ptr_d_qk),
                stage1_temp=float(args.ptr_stage1_temp),
                force_save=smoke_mode,
            )
            use_ptr_eff = ptr is not None
            ens_cfg["use_pointer"] = use_ptr_eff
            for d_cfg in dyn_cfgs:
                d_cfg["use_pointer"] = use_ptr_eff
        else:
            ens_cfg["use_pointer"] = False
            for d_cfg in dyn_cfgs:
                d_cfg["use_pointer"] = False

        rc_info = {"status": "disabled"}
        if args.use_rendercopy and holdout_texts:
            if n_members >= 2:
                scorer_wrap = M.EnsembleM(
                    models, ctok, device, T_final, dyn_cfgs, head_fishers, ens_cfg=ens_cfg, pointer=ptr
                )
            else:
                scorer_wrap = M._M(
                    models[0], ctok, device, T_final, dyn_cfg=dyn_cfgs[0], head_fisher=head_fishers[0], pointer=ptr
                )
            bonus_state, rc_info = RH.calibrate_rendercopy_bonus(
                scorer_wrap, ctok, holdout_texts,
                seq_len=T_final, device=device, rank=rank, world=world, use_ddp=use_ddp,
                smoke_mode=smoke_mode,
            )
            del scorer_wrap
            if bonus_state is not None:
                ens_cfg["bonus"] = bonus_state
                ens_cfg["use_rendercopy"] = True
                dyn_cfgs[0]["bonus"] = bonus_state
                dyn_cfgs[0]["use_rendercopy"] = True
            else:
                ens_cfg["use_rendercopy"] = False
                dyn_cfgs[0]["use_rendercopy"] = False
        else:
            ens_cfg["use_rendercopy"] = False
            dyn_cfgs[0]["use_rendercopy"] = False

        # End-to-end 4-stage causality safety gate (`max_diff <= 5e-4`)
        cau_t = torch.zeros(1, dtype=torch.float32, device=device)
        if rank == 0:
            cau_diff = verify_full_causality(
                models, ctok, device, T_final, dyn_cfgs, head_fishers, ens_cfg=ens_cfg, pointer=ptr
            )
            cau_t[0] = float(cau_diff)
        if use_ddp:
            dist.broadcast(cau_t, src=0)
        full_cau_diff = float(cau_t.item())
        if not (math.isfinite(full_cau_diff) and full_cau_diff <= 5e-4):
            if rank == 0:
                print(f"[warn] full 4-stage causality diff={full_cau_diff:.3e} > 5e-4; isolating stage...", flush=True)
            ens_cfg.pop("bonus", None)
            ens_cfg["use_rendercopy"] = False
            dyn_cfgs[0].pop("bonus", None)
            dyn_cfgs[0]["use_rendercopy"] = False
            if rank == 0:
                cau_t[0] = float(
                    verify_full_causality(models, ctok, device, T_final, dyn_cfgs, head_fishers, ens_cfg=ens_cfg, pointer=ptr)
                )
            if use_ddp:
                dist.broadcast(cau_t, src=0)
            full_cau_diff = float(cau_t.item())
            if not (math.isfinite(full_cau_diff) and full_cau_diff <= 5e-4):
                ens_cfg["use_pointer"] = False
                for d_cfg in dyn_cfgs:
                    d_cfg["use_pointer"] = False
                ptr_path_rm = os.path.join(args.out, "pointer.pt")
                if rank == 0 and os.path.isfile(ptr_path_rm):
                    os.remove(ptr_path_rm)
                if rank == 0:
                    cau_t[0] = float(
                        verify_full_causality(models, ctok, device, T_final, dyn_cfgs, head_fishers, ens_cfg=ens_cfg, pointer=None)
                    )
                if use_ddp:
                    dist.broadcast(cau_t, src=0)
                full_cau_diff = float(cau_t.item())
                if not (math.isfinite(full_cau_diff) and full_cau_diff <= 5e-4):
                    for d_cfg in dyn_cfgs:
                        d_cfg["enabled"] = False

        post_cal_s = time.perf_counter() - t_post0

        # Release `/dev/shm` memmaps, synchronize CUDA, barrier, and destroy DDP BEFORE rank-0-only checkpoint I/O
        toks = None
        cats_mmap = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        _cleanup_retok_dir(retok_tmp_dir, rank)
        retok_tmp_dir = None

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            tot_steps = sum(int(s["steps"]) for s in member_summaries)
            tot_tokens = sum(int(s["total_tokens"]) for s in member_summaries)
            tot_loop_s = sum(float(s["loop_s"]) for s in member_summaries)
            total_wall_s = time.perf_counter() - t_wall0

            if n_members >= 2:
                ens_entries = []
                for m_i, m_mod in enumerate(models):
                    w_fn = f"model_{m_i}.pt"
                    f_fn = f"head_fisher_{m_i}.pt"
                    torch.save(m_mod.state_dict(), os.path.join(args.out, w_fn))
                    torch.save(head_fishers[m_i].cpu(), os.path.join(args.out, f_fn))
                    ens_entries.append({
                        "name": member_summaries[m_i]["name"],
                        "model": m_mod.c,
                        "weights_file": w_fn,
                        "fisher_file": f_fn,
                        "dyn_eval": dyn_cfgs[m_i],
                    })
                cfg_out = {
                    "model": models[0].c,
                    "tokenizer_path": tok_src_path,
                    "ensemble_members": ens_entries,
                    "ensemble": ens_cfg,
                    "dyn_eval": dyn_cfgs[0],
                    "train_summary": {
                        "ensemble_k": n_members,
                        "members": member_summaries,
                        "steps": tot_steps,
                        "total_tokens": tot_tokens,
                        "loop_s": round(tot_loop_s, 3),
                        "post_cal_s": round(post_cal_s, 2),
                        "wall_s": round(total_wall_s, 2),
                        "triton_trunk": bool(M.TK._HAS_TRITON),
                        "conj_stats": tagger.conj_stats,
                        "selection": sel_stats,
                        "dyn_calibrations": dyn_infos,
                        "ensemble_calibration": ens_info,
                        "pointer_calibration": ptr_info,
                        "rendercopy_calibration": rc_info,
                        "full_causal_max_diff": full_cau_diff,
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                    },
                }
            else:
                torch.save(models[0].state_dict(), os.path.join(args.out, "model.pt"))
                torch.save(head_fishers[0].cpu(), os.path.join(args.out, "head_fisher.pt"))
                cfg_out = {
                    "model": models[0].c,
                    "tokenizer_path": tok_src_path,
                    "dyn_eval": dyn_cfgs[0],
                    "train_summary": {
                        "ensemble_k": 1,
                        "members": member_summaries,
                        "steps": tot_steps,
                        "total_tokens": tot_tokens,
                        "loop_s": round(tot_loop_s, 3),
                        "post_cal_s": round(post_cal_s, 2),
                        "wall_s": round(total_wall_s, 2),
                        "triton_trunk": bool(M.TK._HAS_TRITON),
                        "conj_stats": tagger.conj_stats,
                        "selection": sel_stats,
                        "dyn_calibration": dyn_infos[0],
                        "pointer_calibration": ptr_info,
                        "rendercopy_calibration": rc_info,
                        "full_causal_max_diff": full_cau_diff,
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                    },
                }

            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            dyn_str = ",".join(
                f"{di.get('status')}({di.get('best_gain_bpb', 0.0):+.5f})" for di in dyn_infos
            )
            print(
                f"[done] k={n_members} steps={tot_steps} toks={tot_tokens/1e9:.3f}B "
                f"loop={tot_loop_s:.2f}s post_cal={post_cal_s:.2f}s wall={total_wall_s:.2f}s "
                f"dyn=[{dyn_str}] ens={ens_info.get('status')}({ens_info.get('ens_gain_over_best_single_bpb', 0.0):+.5f}) "
                f"ptr={bool(ens_cfg.get('use_pointer'))}({ptr_info.get('gain_bpb', 0.0):+.5f}) "
                f"rc={rc_info.get('status')}({rc_info.get('val_rendercopy_gain_bpb', 0.0):+.5f}) "
                f"causal_diff={full_cau_diff:.2e}",
                flush=True,
            )
        _run_ok = True
    finally:
        if active_loader_ref[0] is not None:
            active_loader_ref[0].stop()
        if device.type == "cuda" and torch.cuda.is_initialized():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        _cleanup_retok_dir(retok_tmp_dir, rank)


def main():
    _run_main()


if __name__ == "__main__":
    main()

