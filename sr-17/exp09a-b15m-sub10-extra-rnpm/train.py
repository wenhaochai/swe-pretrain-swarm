"""[B][60m / 15m-sub10] Pure-Static Rebased Merge (`sr-17/exp09`, `test_time_adaptation = False`):
`Deep-24L x 1024D x 2560` (`457M`, Stage-3 80GiB VRAM guard, `auto/297`) + `StaticLateWide` (`auto/284`)
+ Runtime Schema-Isomorphic `/data/train/extra/` `RNPM` (`R0/R1/R2` -> `100%` Primary Cooldown) + `GoldenPartTile` (`auto/296`)
+ Stub-Empty-Args Mask (`cat=10`) + PyArrow `PackedBytes` + Lossless `SystemBodyMacro` (`auto/299`)
+ 4-Channel `DualSurface` (`InSurface` + `SurfHead`) + `RowEq-AdamH` (`0.15`) + `AdamC` (`emb` + `mtp_opt`)
+ `CtxHomoConj` (`0.92`) + `Unbiased-MTP` + ZeRO-1 `EDM2 Power-EMA` (`gamma=1.94`) + Pure-In-Domain `Sphere-SWA` + `TempCal`.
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
import cuda_kernels as CK
import extra_rnpm as ER
import lexical
import model as M
import optim_zero1 as OZ


class _StaticMaskAdapter:
    """Lightweight `.sample_mask(epoch)` adapter over a precomputed boolean mask."""

    def __init__(self, mask: np.ndarray):
        self._mask = mask

    def sample_mask(self, epoch: int) -> np.ndarray:
        return self._mask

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
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,2048,8192,2048,4096,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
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
    ap.add_argument("--golden_part_tile", type=int, default=1)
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
    ap.add_argument("--sub10_proxy", type=int, default=1)
    # Runtime-discovered `/data/train/extra/` RNPM (`0` hardcoded subset names) + AdamC + Flag-Gated AIR
    ap.add_argument("--extra_enable", type=int, default=1)
    ap.add_argument("--extra_p_max", type=float, default=-1.0)
    ap.add_argument("--extra_cool_start", type=float, default=0.56)
    ap.add_argument("--extra_off_frac", type=float, default=0.78)
    ap.add_argument("--extra_max_toks_m", type=float, default=0.0)
    ap.add_argument("--extra_r2_keep", type=float, default=0.50)
    ap.add_argument("--adamc_enable", type=int, default=1)
    ap.add_argument("--air_decay", type=int, default=0)
    # IsoHomoTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`) + Lossless SystemBodyMacro
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.0)
    ap.add_argument("--macro_tok", type=int, default=1)
    ap.add_argument("--macro_min_count", type=int, default=4)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # 9-Category Transducer-Canonicalized Copy/Hindsight Weights + HomoConj-CE + Sync-Free TF-MTP-{2,3}
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_grounded", type=float, default=0.96)
    ap.add_argument("--w_antecedent_src", type=float, default=0.42)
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
    ap.add_argument("--unbiased_mtp", type=int, default=1)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Speedrun Wall-Clock Controller
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    # Group [B] Pure-Static Stack: DualSurface + RowEq-AdamH + EDM2 Power-EMA + Sphere-SWA + Folded TempCal
    ap.add_argument("--surface_emb", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--surface_variant", type=int, default=0)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--emb_wd", type=float, default=0.04)
    ap.add_argument("--bypass_drop", type=float, default=0.0)
    ap.add_argument("--bypass_drop_start", type=float, default=0.20)
    ap.add_argument("--bypass_drop_steady_end", type=float, default=0.60)
    ap.add_argument("--bypass_drop_end", type=float, default=0.78)
    ap.add_argument("--swiglu_drop", type=float, default=0.0)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.03)
    ap.add_argument("--drop_start_frac", type=float, default=0.20)
    ap.add_argument("--idio_row_tether", type=float, default=0.0)
    ap.add_argument("--idio_max_repos", type=int, default=3)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_start_frac", type=float, default=0.56)
    ap.add_argument("--swa_snaps", type=int, default=48)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_gamma", type=float, default=1.94)
    ap.add_argument("--pema_start_frac", type=float, default=0.15)
    ap.add_argument("--pema_snaps", type=int, default=36)
    ap.add_argument("--cal_head_temp", type=int, default=1)
    ap.add_argument("--val_holdout_docs", type=int, default=64)
    ap.add_argument("--curve_docs", type=int, default=24)
    ap.add_argument("--curve_steps", type=str, default="600,1200,1800,2400")
    ap.add_argument("--target_train_wall", type=float, default=795.0)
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
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip", buffer_size=16777216) as s:
            while True:
                buf = s.read(8388608)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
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


# ----------------------------------------------------------------------- runtime-adaptive IsoTikTok fitting & retok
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


try:
    import pyarrow as _pa
    import pyarrow.compute as _pc
except Exception:
    _pa = _pc = None


class PackedBytes:
    """Zero-GIL PyArrow C++ binary gather (`sr-54/source-decode`, `nanotb/222`) with pure-Python fallback."""

    def __init__(self, pieces):
        self.pb = list(pieces)
        if _pa is not None:
            self._arr = _pa.array(self.pb, type=_pa.binary())
        else:
            self._arr = None

    def join(self, ids) -> bytes:
        ids_i32 = np.ascontiguousarray(ids, dtype=np.int32)
        n = int(len(ids_i32))
        if n == 0:
            return b""
        if self._arr is not None:
            taken = _pc.take(self._arr, _pa.array(ids_i32, type=_pa.int32()), boundscheck=False)
            offs_view = np.frombuffer(taken.buffers()[1], dtype=np.int32, count=n + 1, offset=taken.offset * 4)
            b0, b1 = int(offs_view[0]), int(offs_view[-1])
            return memoryview(taken.buffers()[2])[b0:b1].tobytes()
        return b"".join(map(self.pb.__getitem__, ids_i32.tolist()))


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
        raw_b = self.packed.join(toks[lo:hi])
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _canon_ws_repo_slug(raw_name: str) -> str:
    name = raw_name.lower()
    if "__" in name:
        parts = name.split("__")
        if len(parts) >= 2 and parts[0] and parts[1]:
            return f"{parts[0]}_{parts[1]}"
    return name


def _extract_repo_name_str(s: str) -> str:
    """Zero-gzip intrinsic repository name strictly after the system header (`path:<repo>` or `""`)."""
    eot_pos = s.find("<|eot_id|>")
    u0 = (eot_pos + 10) if (0 <= eot_pos < 16384) else 0
    scan = s[u0:u0 + 32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = _canon_ws_repo_slug(m.group(1))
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
        name = _canon_ws_repo_slug(m.group(1))
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return 0
    return _hash64_nonzero(c.most_common(1)[0][0].encode("utf-8"))


def fit_iso_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = M.ISO_HOMO_BPE_PAT,
    exclude_src_set=None,
    slice_toks: int = 4096,
    max_mb: float = 76.0,
    tc_frac: float = 0.0,
    macro_tok: int = 1,
    macro_min_count: int = 4,
) -> M.IsoTikTok:
    """Fits a lossless IsoHomoCopy-Aligned byte-level BPE tokenizer across full repo breadth on `--data/train` ONLY.

    Pass 1 accepts <=1 slice per unique path-extracted repo hash; rejected duplicates go into `overflow`
    so remaining budget up to `max_mb` fills with zero extra decoding. Samples 95% post-system contiguous
    `slice_toks` slices (5% prefixes) plus optional `SystemBodyMacro` runtime discovery (`sr-53`, `nanotb/171`).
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

    macro_bodies = []
    macro_verify_samples = []
    if bool(macro_tok):
        sys_hdr = M.SYSTEM_HEADER
        eot_s = "<|eot_id|>"
        body_counts = collections.Counter()
        scan_n = min(192, len(cand_idxs))
        for idx in cand_idxs[:scan_n]:
            slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            if shi - slo <= 4:
                continue
            p_end = min(shi, slo + 16384)
            if src_dec.eot_id is not None:
                eots_p = np.flatnonzero(src_toks[slo:p_end] == src_dec.eot_id)
                if len(eots_p) == 0:
                    continue
                p_end = slo + int(eots_p[0]) + 1
            s_pre, _, _ = src_dec.decode_body(src_toks, slo, p_end)
            if not s_pre.startswith(sys_hdr):
                continue
            q_eot = s_pre.find(eot_s, len(sys_hdr))
            if q_eot <= len(sys_hdr):
                continue
            body_str = s_pre[len(sys_hdr):q_eot]
            if len(body_str) >= 64:
                body_counts[body_str] += 1
                if len(macro_verify_samples) < 4:
                    macro_verify_samples.append(s_pre)
        min_cnt = 2 if len(cand_idxs) < 32 else max(2, int(macro_min_count))
        macro_bodies = [b for b, cnt in body_counts.most_common(32) if cnt >= min_cnt]
    macro_set = set(macro_bodies)

    chunks = []
    sys_hdr = M.SYSTEM_HEADER
    eot_s = "<|eot_id|>"
    for s in texts:
        sc = s
        if macro_set and sc.startswith(sys_hdr):
            q_eot = sc.find(eot_s, len(sys_hdr))
            if q_eot > len(sys_hdr) and sc[len(sys_hdr):q_eot] in macro_set:
                sc = sys_hdr + sc[q_eot:]
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(macro_bodies))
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

    system_body_map = {}
    for b_str in macro_bodies:
        if b_str not in special_map and b_str not in system_body_map and nxt < 65535:
            system_body_map[b_str] = nxt
            nxt += 1

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    bos_id = special_map["<|begin_of_text|>"]
    eos_id = special_map["<|end_of_text|>"]
    ctok = M.IsoTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
        system_bodies=system_body_map,
    )

    for s in list(texts[:min(8, len(texts))]) + macro_verify_samples:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "IsoTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "IsoTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "IsoTikTok token_offsets boundary mismatch!"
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
    ctok: M.IsoTikTok,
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
    """Exact byte-level + escape-aware 2-gram 9-category classifier operating on IsoTikTok uint16 slices.

    Categories (`0..8`):
      0: `tool_dead`  (<tool_response> tokens never reused in later tool_args)
      1: `sys`        (system header/prompt)
      2: `user`       (user prompt)
      3: `think_dead` (<think> tokens never reused in later tool_args)
      4: `reply`      (assistant natural-language reply outside <think>/<tool_call>)
      5: `tc_shell`   (<tool_call> JSON envelope outside arguments payload)
      6: `args_synth` (novel tool_args token whose 2-gram was NOT seen earlier raw or RFC-8259-escaped)
      7: `args_grounded`  (copied tool_args token whose 2-gram WAS seen earlier raw or RFC-8259-escaped)
      8: `antecedent_src`   (<tool_response> or <think> antecedent token matched by a strictly later tool_args 2-gram)
    """

    def __init__(self, tok: M.IsoTikTok):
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
                    b_raw = b"".join(map(pb.__getitem__, body_ids.tolist()))
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    has_zero = not bool(lens.all())
                    valid_tok = (lens > 0) if has_zero else None

                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        end_t = b_raw.find(b"</think>", pos + 7)
                        pos = (end_t + 8) if end_t >= 0 else len(b_raw)

                    body_cat = loc_cat[:len(body_ids)]
                    t_cut = int(ends.searchsorted(pos, side="right")) if pos > 0 else 0
                    if t_cut > 0:
                        if has_zero:
                            body_cat[:t_cut][valid_tok[:t_cut]] = 3
                        else:
                            body_cat[:t_cut] = 3

                    if pos < len(b_raw) and b"<tool_call>" in b_raw[pos:]:
                        for m in TOOL_B.finditer(b_raw, pos):
                            ti0, ti1 = ends.searchsorted((m.start(), m.end()), side="right")
                            ti0 = max(int(ti0), t_cut)
                            ti1 = int(ti1)
                            if ti1 > ti0:
                                if has_zero:
                                    body_cat[ti0:ti1][valid_tok[ti0:ti1]] = 5
                                else:
                                    body_cat[ti0:ti1] = 5
                            ma = ARGS_B.match(b_raw, m.start(), m.end())
                            if ma is not None:
                                ai0, ai1 = ends.searchsorted((ma.start(1), ma.end(1)), side="right")
                                ai0 = max(int(ai0), t_cut)
                                ai1 = int(ai1)
                                if ai1 > ai0:
                                    if has_zero:
                                        body_cat[ai0:ai1][valid_tok[ai0:ai1]] = 6
                                    else:
                                        body_cat[ai0:ai1] = 6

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
    """Picks up to `k_holdout` strictly repo-disjoint singleton/pair-repo sessions from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < max(96, k_holdout * 8):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))
    rng = np.random.default_rng((seed, 271828))

    if meta is not None:
        _, repos, _ = meta
        rc = collections.Counter(r for r in repos if r)
        has_repo_meta = len(rc) >= 4
        s1 = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l]
        rng.shuffle(s1)
        picked = list(s1[:k_holdout])
        if len(picked) < k_holdout and has_repo_meta:
            seen_r2 = set()
            s2 = []
            for i in range(n):
                r = repos[i]
                if r and rc[r] == 2 and (r not in seen_r2) and (min_l <= lens[i] <= max_l):
                    seen_r2.add(r)
                    s2.append(i)
            rng.shuffle(s2)
            picked.extend(s2[: max(0, k_holdout - len(picked))])
        if has_repo_meta and len(picked) >= max(4, k_holdout // 2):
            return sorted(int(x) for x in picked[:k_holdout])
        singletons = picked
    else:
        singletons = []

    if len(singletons) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        extra = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in set(singletons)]
        rng.shuffle(extra)
        singletons.extend(extra)
    if len(singletons) < k_holdout:
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in set(singletons)]
        rng.shuffle(extra2)
        singletons.extend(extra2)
    if not singletons:
        return []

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
    golden_part_tile: bool = False,
):
    """Repo-Mass PPS + Un-Inverted Resolved/Primary Quality Selection, excluding `holdout_set`."""
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = (
        np.minimum(lens, T).astype(np.float64)
        if (one_win_per_sess and not golden_part_tile)
        else lens.astype(np.float64)
    )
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
            lo, hi = 0.0, 2000.0
            for _ in range(52):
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
    golden_part_tile: bool = False,
):
    """Packs `<=T` sessions intact and `>T` sessions via Golden-Phase Exact Partition Tiling (or 1-Win Rotating FFD)."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    warm_p = min(max(128, int(ctx_warmup), T // 8), T // 4)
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
            full_bins.append([(s_idx, slo, slo + T, 0)])
            cur = T
            hv = (int(sess_hashes[s_idx]) & 0xFFFFFFFF) if sess_hashes is not None else ((s_idx * 2654435761) & 0xFFFFFFFF)
            max_shift = min(max(0, S - warm_p), max(0, n - T - warm_p))
            if int(epoch) >= 1 and max_shift > 0:
                phi_frac = ((int(epoch) * 0.6180339887498949) + (hv / 4294967296.0)) % 1.0
                shift = min(max_shift, int(phi_frac * (max_shift + 1)))
            else:
                shift = 0
            first_cont = True
            while cur < n:
                if first_cont:
                    lo = T - warm_p - shift
                    sf = T - lo
                    first_cont = False
                else:
                    lo = cur - warm_p
                    sf = warm_p
                hi = min(n, lo + T)
                seg_len = hi - lo
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + lo, slo + hi, sf))
                cur = hi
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




# --------------------- Clock-Fraction WSD Schedule + Multi-Rate 2TS/3TS Krause-RMS StaticEval Calibration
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


# --------------------- Clock-Fraction WSD + SDE Critical-Batch Scaling + Post-Clock Multi-Rate 3TS Conjugate StaticEval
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
    air_decay: bool = False,
):
    """Continuous clock-fraction WSD (`stable_end = 1 - wsd_decay`, or flag-gated AIR `arXiv:2610.40362`)
    + smooth SDE critical-batch compensation (`R_B ** crit_batch_exp`) + target annealing + MomCooldown.
    """
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        if air_decay:
            # AIR (arXiv 2610.40362): alpha = K/8 => k/alpha = 8*cd_prog, q(K) = (1 + 8)^(-1/2) = 1/3
            q_k = (1.0 + 8.0 * cd_prog) ** (-0.5)
            f_k = max(0.0, min(1.0, (q_k - (1.0 / 3.0)) / (2.0 / 3.0)))
            wsd_f = max(min_lr_frac, min_lr_frac + (1.0 - min_lr_frac) * f_k)
        else:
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
def compute_vocab_repo_df(
    toks: np.ndarray,
    offs: np.ndarray,
    repo_ids: np.ndarray,
    train_excl_set: set,
    ctok: M.IsoTikTok,
    max_repos: int,
    lambda_rad: float,
):
    """Computes vocabulary repository document frequency `repo_df(v)` across non-excluded `/data/train` sessions
    via an L1-resident `seen_stamp` table (`~0.12s`, zero sorting) and returns selective radial tether weights:
        `w_idio(v) = lambda_rad * max(0, 1 - repo_df(v) / max_repos)^2`
    with `0.0` on raw single-byte tokens and special tokens so shared multi-repo syntax stays unconstrained.
    """
    V = int(ctok.vocab_size)
    if lambda_rad <= 0.0 or max_repos <= 0 or len(offs) == 0:
        return np.zeros(V, dtype=np.float32), {"enabled": False, "active_rows": 0}
    t0 = time.perf_counter()
    by_repo = collections.defaultdict(list)
    for d_i in range(len(offs)):
        if d_i in train_excl_set:
            continue
        rid = int(repo_ids[d_i]) if d_i < len(repo_ids) else (d_i + 1)
        by_repo[rid if rid != 0 else -(d_i + 1)].append(d_i)

    seen_stamp = np.zeros(V, dtype=np.int32)
    repo_df = np.zeros(V, dtype=np.int32)
    stamp = 0
    for _, docs in by_repo.items():
        stamp += 1
        for d_i in docs:
            slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
            if shi > slo:
                seen_stamp[toks[slo:shi]] = stamp
        repo_df += (seen_stamp == stamp)

    k_f = float(max(1, int(max_repos)))
    w_idio = np.zeros(V, dtype=np.float32)
    act_idio = (repo_df >= 1) & (repo_df < int(max_repos))
    if np.any(act_idio):
        rel = np.clip(1.0 - repo_df[act_idio].astype(np.float32) / k_f, 0.0, 1.0)
        w_idio[act_idio] = (float(lambda_rad) * (rel * rel)).astype(np.float32)
    univ_rows = repo_df >= int(max_repos)
    if np.any(univ_rows):
        w_idio[univ_rows] = -1.0
    for tid in range(V):
        if tid < 256 or int(ctok.pb_lens[tid]) <= 1:
            w_idio[tid] = 0.0
    for sp_id in ctok.special_tokens.values():
        if 0 <= int(sp_id) < V:
            w_idio[int(sp_id)] = 0.0
    for sp_id in (ctok.bos_id, ctok.eos_id):
        if sp_id is not None and 0 <= int(sp_id) < V:
            w_idio[int(sp_id)] = 0.0

    n_df0 = int(np.sum(repo_df == 0))
    n_df1 = int(np.sum((repo_df == 1) & (w_idio > 0)))
    n_df2p = int(np.sum((repo_df >= 2) & (w_idio > 0)))
    n_univ = int(np.sum(w_idio < -0.5))
    info = {
        "enabled": True,
        "lambda_rad": float(lambda_rad),
        "max_repos": int(max_repos),
        "n_train_repos": len(by_repo),
        "active_rows": int(np.sum(w_idio > 0)),
        "univ_ref_rows": n_univ,
        "df0_rows": n_df0,
        "df1_rows": n_df1,
        "df2p_rows": n_df2p,
        "mean_w_active": round(float(w_idio[w_idio > 0].mean()) if np.any(w_idio > 0) else 0.0, 4),
        "scan_s": round(time.perf_counter() - t0, 3),
    }
    return w_idio, info


def select_curve_doc_sets(
    offs: np.ndarray,
    cats_mmap: np.ndarray,
    val_eval_docs: list,
    train_excl_set: set,
    p_inc: np.ndarray,
    k_curve: int,
    seed: int,
    smoke_small: bool = False,
):
    """Splits repo-disjoint `val_eval_docs` into `swa_sel_docs` (for SWA alpha selection) and untouched
    `unseen_curve_docs` (for generalization curve logging), plus length-matched `seen_curve_docs` from active train docs.
    """
    min_arg_toks = 4 if smoke_small else 48

    def _has_args(d_i: int) -> bool:
        slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
        if shi - slo < (16 if smoke_small else 256):
            return False
        c = cats_mmap[slo:shi]
        return int(np.sum((c == 6) | (c == 7))) >= min_arg_toks

    val_with_args = [int(d) for d in val_eval_docs if _has_args(int(d))]
    if len(val_with_args) < 2:
        val_with_args = [int(d) for d in val_eval_docs]

    k_eff = min(int(k_curve), max(1, len(val_with_args) // 2)) if len(val_with_args) >= 8 else len(val_with_args)
    if len(val_with_args) >= k_eff + 4:
        unseen_curve = val_with_args[:k_eff]
        swa_sel = val_with_args[k_eff:]
    else:
        unseen_curve = list(val_with_args[:k_eff])
        swa_sel = list(val_with_args)

    rng = np.random.default_rng((int(seed), 271828))
    cand_train = [
        d_i for d_i in range(len(offs))
        if (d_i not in train_excl_set)
        and (d_i < len(p_inc) and float(p_inc[d_i]) >= 0.90)
        and ((16 if smoke_small else 1024) <= int(offs[d_i, 1] - offs[d_i, 0]) <= 49152)
    ]
    if not cand_train:
        cand_train = [d_i for d_i in range(len(offs)) if d_i not in train_excl_set]
    rng.shuffle(cand_train)
    seen_curve = []
    for d_i in cand_train:
        if _has_args(d_i):
            seen_curve.append(int(d_i))
            if len(seen_curve) >= max(1, len(unseen_curve)):
                break
    if not seen_curve and cand_train:
        seen_curve = [int(x) for x in cand_train[:max(1, len(unseen_curve))]]
    return swa_sel, seen_curve, unseen_curve


@torch.no_grad()
def eval_memmap_docs_bpb(
    model: M.MHGAU,
    ctok: M.IsoTikTok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    doc_ids: list,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    pb_lens_gpu: torch.Tensor,
    W_head: torch.Tensor,
    bf16_layer_views,
    w_ve_all_leaf,
    seq_len: int,
    eot_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Stateless `L = seq_len, S = seq_len // 2` `<tool_args>` BPB evaluator (`all`, `syn`, `cpy`) directly on memmaps."""
    stats = torch.zeros(6, dtype=torch.float64, device=device)
    L_win = max(2, int(seq_len))
    S_win = max(1, L_win // 2)
    eos_id = int(ctok.eos_id)
    ln2 = math.log(2.0)

    was_training = model.training
    prev_emb_drop = float(getattr(model, "emb_drop_p", 0.0))
    prev_sw_drop = float(getattr(M.TK, "_SWIGLU_DROP_P", 0.0))
    model.eval()
    model.emb_drop_p = 0.0
    M.TK.set_swiglu_dropout(0.0)
    try:
        all_windows = []
        for d_i in doc_ids:
            slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
            if shi - slo <= 2:
                continue
            has_eos = (int(toks[shi - 1]) == eos_id)
            hi_doc = shi - (1 if has_eos else 0)
            n = hi_doc - slo
            if n <= 1:
                continue
            lo, prev = 0, 0
            while True:
                hi = min(n, lo + L_win)
                s_eff = max(prev, lo + 1)
                if s_eff < hi:
                    c_seg = cats_mmap[slo + s_eff : slo + hi]
                    if np.any((c_seg == 6) | (c_seg == 7)):
                        all_windows.append((hi - lo, slo, lo, hi, s_eff))
                if hi >= n:
                    break
                prev = hi
                lo += S_win

        all_windows.sort(key=lambda w: (-w[0], w[1], w[2]))
        my_windows = all_windows[rank::world] if world > 1 else all_windows
        for w_len, slo, lo, hi, s_eff in my_windows:
            ids_win = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
            cats_seg = np.asarray(cats_mmap[slo + s_eff : slo + hi], dtype=np.uint8)
            rel_arg = np.flatnonzero((cats_seg == 6) | (cats_seg == 7))
            if len(rel_arg) == 0:
                continue
            ids_2d = torch.from_numpy(ids_win).to(device=device, dtype=torch.long).unsqueeze(0)
            cu, _, pos_ids, doc_keep = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            ids_flat = ids_2d.reshape(-1)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == eot_id) if eot_id >= 0 else (~doc_keep)
            h = model.hidden(
                ids_flat, cos, sin, doc_keep, cu, max(1, w_len),
                log_pos=log_pos, sink_local=sink_local,
                bf16_layer_views=bf16_layer_views,
                w_ve_all_leaf=w_ve_all_leaf,
                bypass_drop_p=0.0,
            )
            tgt_win_pos = (s_eff - lo) + rel_arg
            pred_pos = torch.from_numpy(tgt_win_pos - 1).to(device=device, dtype=torch.long)
            tgt_ids = torch.from_numpy(ids_win[tgt_win_pos]).to(device=device, dtype=torch.long)
            cat_sub = torch.from_numpy(cats_seg[rel_arg]).to(device=device, dtype=torch.uint8)

            h_sel = h.index_select(0, pred_pos)
            W_use = W_head if W_head.dtype == h_sel.dtype else W_head.to(h_sel.dtype)
            bits_tok = torch.empty(tgt_ids.numel(), dtype=torch.float64, device=device)
            for a in range(0, tgt_ids.numel(), 4096):
                b = min(tgt_ids.numel(), a + 4096)
                lg = F.linear(h_sel[a:b], W_use).float()
                nll = F.cross_entropy(lg, tgt_ids[a:b], reduction="none")
                bits_tok[a:b] = nll.double() / ln2

            b_tok = pb_lens_gpu.index_select(0, tgt_ids)
            is_syn = (cat_sub == 6)
            is_cpy = (cat_sub == 7)
            stats[0] += bits_tok.sum()
            stats[1] += b_tok.sum()
            if is_syn.any():
                stats[2] += bits_tok[is_syn].sum()
                stats[3] += b_tok[is_syn].sum()
            if is_cpy.any():
                stats[4] += bits_tok[is_cpy].sum()
                stats[5] += b_tok[is_cpy].sum()
    finally:
        model.emb_drop_p = prev_emb_drop
        M.TK.set_swiglu_dropout(prev_sw_drop)
        if was_training:
            model.train()

    if use_ddp and world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    s_cpu = stats.cpu().tolist()
    bpb_all = s_cpu[0] / max(1.0, s_cpu[1])
    bpb_syn = s_cpu[2] / max(1.0, s_cpu[3]) if s_cpu[3] > 0 else 0.0
    bpb_cpy = s_cpu[4] / max(1.0, s_cpu[5]) if s_cpu[5] > 0 else 0.0
    return {
        "bpb_all": round(float(bpb_all), 6),
        "bpb_syn": round(float(bpb_syn), 6),
        "bpb_cpy": round(float(bpb_cpy), 6),
        "bytes_all": int(round(s_cpu[1])),
        "bytes_syn": int(round(s_cpu[3])),
        "bytes_cpy": int(round(s_cpu[5])),
    }


_HEAD_TEMP_GRID = tuple(round(0.80 + 0.025 * k, 4) for k in range(45))  # 0.800 .. 1.900 (1.000 at idx 8)


@torch.no_grad()
def fit_head_temp_memmap(
    model: M.MHGAU,
    ctok: M.IsoTikTok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    doc_ids: list,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eot_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    min_gain_bpb: float = 2e-4,
):
    """Single-pass post-SWA zero-FLOP `lm_head` temperature calibration (Guo et al., ICML 2017) strictly on `/data/train` `swa_sel_docs`."""
    t_cal0 = time.perf_counter()
    tau_grid = _HEAD_TEMP_GRID
    inv_taus = [1.0 / t for t in tau_grid]
    n_t = len(tau_grid)
    stats = torch.zeros(n_t + 1, dtype=torch.float64, device=device)
    L_win = max(2, int(seq_len))
    S_win = max(1, L_win // 2)
    eos_id = int(ctok.eos_id)
    ln2 = math.log(2.0)

    was_training = model.training
    prev_emb_drop = float(getattr(model, "emb_drop_p", 0.0))
    prev_sw_drop = float(getattr(M.TK, "_SWIGLU_DROP_P", 0.0))
    model.eval()
    model.emb_drop_p = 0.0
    M.TK.set_swiglu_dropout(0.0)
    try:
        all_windows = []
        for d_i in doc_ids:
            slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
            if shi - slo <= 2:
                continue
            has_eos = (int(toks[shi - 1]) == eos_id)
            hi_doc = shi - (1 if has_eos else 0)
            n = hi_doc - slo
            if n <= 1:
                continue
            lo, prev = 0, 0
            while True:
                hi = min(n, lo + L_win)
                s_eff = max(prev, lo + 1)
                if s_eff < hi:
                    c_seg = cats_mmap[slo + s_eff : slo + hi]
                    if np.any((c_seg == 6) | (c_seg == 7)):
                        all_windows.append((hi - lo, slo, lo, hi, s_eff))
                if hi >= n:
                    break
                prev = hi
                lo += S_win

        all_windows.sort(key=lambda w: (-w[0], w[1], w[2]))
        if len(all_windows) > 64:
            step_idx = np.linspace(0, len(all_windows) - 1, 64, dtype=np.int64)
            all_windows = [all_windows[int(i)] for i in step_idx]
        my_windows = all_windows[rank::world] if world > 1 else all_windows
        W_raw = model.lm_head.weight.detach()
        for w_len, slo, lo, hi, s_eff in my_windows:
            ids_win = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
            cats_seg = np.asarray(cats_mmap[slo + s_eff : slo + hi], dtype=np.uint8)
            rel_arg = np.flatnonzero((cats_seg == 6) | (cats_seg == 7))
            if len(rel_arg) == 0:
                continue
            ids_2d = torch.from_numpy(ids_win).to(device=device, dtype=torch.long).unsqueeze(0)
            cu, _, pos_ids, doc_keep = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            ids_flat = ids_2d.reshape(-1)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids_flat == eot_id) if eot_id >= 0 else (~doc_keep)
            h = model.hidden(
                ids_flat, cos, sin, doc_keep, cu, max(1, w_len),
                log_pos=log_pos, sink_local=sink_local,
                bypass_drop_p=0.0,
            )
            tgt_win_pos = (s_eff - lo) + rel_arg
            pred_pos = torch.from_numpy(tgt_win_pos - 1).to(device=device, dtype=torch.long)
            tgt_ids = torch.from_numpy(ids_win[tgt_win_pos]).to(device=device, dtype=torch.long)
            h_sel = h.index_select(0, pred_pos)
            W_use = W_raw if W_raw.dtype == h_sel.dtype else W_raw.to(h_sel.dtype)
            stats[n_t] += pb_lens_gpu.index_select(0, tgt_ids).sum()
            for a in range(0, tgt_ids.numel(), 4096):
                b = min(tgt_ids.numel(), a + 4096)
                lg = F.linear(h_sel[a:b], W_use).float()
                t_sub = tgt_ids[a:b]
                for t_idx, inv_tau in enumerate(inv_taus):
                    nll = F.cross_entropy(lg * inv_tau, t_sub, reduction="sum")
                    stats[t_idx] += nll.double() / ln2
    finally:
        model.emb_drop_p = prev_emb_drop
        M.TK.set_swiglu_dropout(prev_sw_drop)
        if was_training:
            model.train()

    if use_ddp and world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    s_cpu = stats.cpu().tolist()
    tot_bytes = float(s_cpu[n_t])
    if tot_bytes < 64.0:
        return {
            "enabled": True,
            "tau": 1.0,
            "applied": False,
            "bytes": int(round(tot_bytes)),
            "eval_s": round(time.perf_counter() - t_cal0, 3),
        }
    bpb_grid = [float(s_cpu[i]) / tot_bytes for i in range(n_t)]
    idx_1 = tau_grid.index(1.0)
    bpb_raw = bpb_grid[idx_1]
    best_i = int(np.argmin(bpb_grid))
    best_bpb = bpb_grid[best_i]
    best_tau = float(tau_grid[best_i]) if (bpb_raw - best_bpb) >= float(min_gain_bpb) else 1.0
    tau_sync = torch.tensor([best_tau], dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.broadcast(tau_sync, src=0)
    best_tau = float(tau_sync.item())
    applied = abs(best_tau - 1.0) > 1e-6
    if applied:
        model.lm_head.weight.mul_(float(1.0 / best_tau))
    return {
        "enabled": True,
        "tau": round(best_tau, 4),
        "applied": bool(applied),
        "sel_bpb_raw": round(bpb_raw, 6),
        "sel_bpb_cal": round(best_bpb if applied else bpb_raw, 6),
        "gain_bpb": round((bpb_raw - best_bpb) if applied else 0.0, 6),
        "bytes": int(round(tot_bytes)),
        "eval_s": round(time.perf_counter() - t_cal0, 3),
    }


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
    k_aux_holdout: int,
    k_val: int,
    seed: int,
    seq_len: int,
    prev_fit=None,
    prev_val=None,
):
    """Selects (or refines on metadata hot-swap) strictly repo-disjoint `aux_holdout_docs`, `val_eval_docs`, and `train_excl`."""
    n = len(offs)
    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)

    if prev_fit is None and prev_val is None:
        k_tot = max(0, int(k_aux_holdout) + int(k_val))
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
        fit_docs = sorted(fit_cands[:int(k_aux_holdout)])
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


_RE_WS_SLUG = re.compile(r"/workspace/([A-Za-z0-9_.\-]+)")
_SUB10_SCAN_CTX = None


def _is_sub10_repo_key(rk: str) -> bool:
    return bool(rk) and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")


def _extract_exact_repo_key_marin(src_toks, src_offs, src_dec, doc_idx: int) -> str:
    """Extracts exact OpenHands `repo_key` (`<owner>_<repo>`) from random-access `tokens.bin` without gzip I/O."""
    slo, shi = int(src_offs[doc_idx, 0]), int(src_offs[doc_idx, 1])
    if shi <= slo:
        return ""
    eot = src_dec.eot_id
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


def _sub10_scan_worker(bounds):
    lo, hi = bounds
    src_toks, src_offs, src_dec = _SUB10_SCAN_CTX
    out = []
    for i in range(int(lo), int(hi)):
        rk = _extract_exact_repo_key_marin(src_toks, src_offs, src_dec, i)
        if _is_sub10_repo_key(rk):
            out.append(i)
    return out


def run_pre_cuda_fused_setup(args, rank: int, world: int, t_start_epoch: float):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU."""
    global _FUSED_SETUP_CTX, _SUB10_SCAN_CTX
    train_dir = (
        args.data
        if os.path.isfile(os.path.join(args.data, "tokens.bin"))
        else os.path.join(args.data, "train")
    )
    tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
    src_toks, src_offs = load_source_tokens(train_dir)
    src_dec = SourceDecoder(tok_src_path)
    ready_flag = os.path.join(args.out, "_setup_ready.json")
    abort_flag = os.path.join(args.out, "_setup_abort.json")

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        for st_f in (ready_flag, abort_flag):
            if os.path.exists(st_f):
                try:
                    os.unlink(st_f)
                except OSError:
                    pass

        # 1. Launch `pyarrow.input_stream` streaming metadata scanner IMMEDIATELY in background
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)

        n_raw_total = len(src_offs)
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers = min(64, max(1, n_cpu - 2))

        # 1b. Optional Group B `[B][15m-sub10]` proxy: restrict BOTH BPE fit and retokenization to `sha1(repo_key).endswith('0')`
        sub10_scan_s = 0.0
        cand_src_indices = None
        if bool(args.sub10_proxy) and n_raw_total >= 64:
            t_s10 = time.perf_counter()
            s_workers = min(n_workers, max(1, n_raw_total // 32))
            s_bounds = np.linspace(0, n_raw_total, s_workers + 1, dtype=np.int64)
            s_tasks = [(int(s_bounds[k]), int(s_bounds[k + 1])) for k in range(s_workers)]
            _SUB10_SCAN_CTX = (src_toks, src_offs, src_dec)
            try:
                if s_workers > 1:
                    mp_ctx = multiprocessing.get_context("fork")
                    with mp_ctx.Pool(processes=s_workers) as s_pool:
                        s_parts = s_pool.map(_sub10_scan_worker, s_tasks)
                else:
                    s_parts = [_sub10_scan_worker(s_tasks[0])]
            finally:
                _SUB10_SCAN_CTX = None
            matched_idx = np.array([idx for part in s_parts for idx in part], dtype=np.int64)
            sub10_scan_s = round(time.perf_counter() - t_s10, 2)
            if len(matched_idx) >= 8:
                cand_src_indices = matched_idx
                print(
                    f"[sub10_proxy] matched={len(cand_src_indices)}/{n_raw_total} "
                    f"({100.0 * len(cand_src_indices) / max(1, n_raw_total):.2f}%) in {sub10_scan_s:.2f}s",
                    flush=True,
                )

        # 2. Fit IsoHomoTikTok BPE strictly on eligible training sessions (zero leakage from non-sub10 or holdout)
        t_tok0 = time.perf_counter()
        elig_arr = cand_src_indices if cand_src_indices is not None else np.arange(n_raw_total, dtype=np.int64)
        pre_hold_src = set()
        if cand_src_indices is not None:
            keep_set = set(int(x) for x in cand_src_indices)
            pre_hold_src.update(i for i in range(n_raw_total) if i not in keep_set)
        if (args.swa_enable or args.val_holdout_docs > 0) and len(elig_arr) >= 64:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(elig_arr, size=min(128, max(8, len(elig_arr) // 8)), replace=False)
            pre_hold_src.update(int(x) for x in cand_pool)
        ctok = fit_iso_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=min(int(args.tok_fit_docs), max(32, len(elig_arr))),
            seed=args.seed,
            exclude_src_set=pre_hold_src,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
            macro_tok=args.macro_tok,
            macro_min_count=args.macro_min_count,
        )
        ctok.save(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 9-cat pretag + hashes`
        t_retok0 = time.perf_counter()
        tagger = ToolArgsTokenTagger(ctok)
        n_total = len(elig_arr)

        if 0 < args.max_steps <= 16 and args.seq_len < 8192:
            n_use = min(n_total, max(96, args.max_steps * args.batch * 10))
            cal_mb_s = 0.0
        else:
            cal_n = min(n_total, 24)
            cal_pos = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
            cal_idx = elig_arr[cal_pos]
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
            elig_arr[np.linspace(0, n_total - 1, n_use, dtype=np.int64)]
            if n_use < n_total
            else np.asarray(elig_arr, dtype=np.int64)
        )
        eff_workers = min(n_workers, max(1, len(doc_indices)))
        sel_marin_toks = int(np.sum(src_offs[doc_indices, 1] - src_offs[doc_indices, 0])) if len(doc_indices) else 0
        est_u16_bytes = max(1 << 20, int(sel_marin_toks * 2.3))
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
            if os.path.isfile(abort_flag):
                try:
                    with open(abort_flag, "r", encoding="utf-8") as f_ab:
                        ab_info = json.load(f_ab)
                    if float(ab_info.get("ts", 0.0)) >= t_start_epoch - 5.0:
                        raise RuntimeError(f"Rank-0 pre-CUDA setup aborted: {ab_info.get('err')}")
                except RuntimeError:
                    raise
                except Exception:
                    pass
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
        ctok = M.IsoTikTok.load(os.path.join(args.out, "custom_tok.json"))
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
    rnpm_ctrl = None
    loader = None
    _run_ok = False
    try:
        # 1-3. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL!
        try:
            (
                tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
                toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
                repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
            ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        except BaseException as exc:
            if rank == 0:
                try:
                    os.makedirs(args.out, exist_ok=True)
                    ab_flag = os.path.join(args.out, "_setup_abort.json")
                    tmp_ab = ab_flag + f".tmp.{os.getpid()}"
                    with open(tmp_ab, "w", encoding="utf-8") as f_ab:
                        json.dump({"ts": time.time(), "err": repr(exc)}, f_ab)
                    os.replace(tmp_ab, ab_flag)
                except Exception:
                    pass
            raise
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

        # 4. Zero-wait metadata poll + Unseen-Repo Holdout Split (`val_eval_docs`) + `repo_df` Selective Tether + Plan
        smoke_small = (0 < args.max_steps <= 16) or (len(offs) < 1024)
        k_aux_holdout = 0
        if smoke_small:
            k_val_eval = min(6, max(2, len(offs) // 16))
            k_curve_eff = min(2, max(1, k_val_eval // 2))
        else:
            raw_k_val = max(int(args.val_holdout_docs), int(args.curve_docs) + 16)
            k_val_eval = min(raw_k_val, max(16, len(offs) // 150))
            k_curve_eff = min(int(args.curve_docs), max(8, k_val_eval // 2))

        n_src_docs = int(len(src_offs))

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != n_src_docs:
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        def _guard_sub10_gt(excl_s: set, act_m, has_gt_meta: bool):
            if not (bool(args.sub10_proxy) and has_gt_meta and act_m is not None and len(offs) >= 64):
                return excl_s
            gt_repos = act_m[1]
            non_s10 = [i for i, rk in enumerate(gt_repos) if rk and not _is_sub10_repo_key(rk)]
            if len(non_s10) < len(offs) // 2:
                excl_s = set(excl_s)
                excl_s.update(non_s10)
            return excl_s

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

                aux_holdout_docs, val_eval_docs, train_excl_set = split_and_guard_holdout_docs(
                    offs, active_meta, prompt_hashes, k_aux_holdout, k_val_eval, args.seed, args.seq_len
                )
                train_excl_set = _guard_sub10_gt(train_excl_set, active_meta, raw_meta is not None)
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, active_meta, prompt_hashes, train_excl_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    golden_part_tile=bool(args.golden_part_tile),
                )
                swa_sel_docs, seen_curve_docs, unseen_curve_docs = select_curve_doc_sets(
                    offs, cats_mmap, val_eval_docs, train_excl_set, p_inc,
                    k_curve=k_curve_eff, seed=args.seed, smoke_small=smoke_small,
                )
                idio_w_np, idio_info = compute_vocab_repo_df(
                    toks, offs, repo_ids, train_excl_set, ctok,
                    max_repos=int(args.idio_max_repos), lambda_rad=float(args.idio_row_tether),
                )
                sel_stats["meta_pending_s1"] = bool(meta_pending)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                sel_stats["n_swa_sel"] = len(swa_sel_docs)
                sel_stats["n_seen_curve"] = len(seen_curve_docs)
                sel_stats["n_unseen_curve"] = len(unseen_curve_docs)
                sel_stats["n_macro_bodies"] = len(getattr(ctok, "system_bodies", {}))

                # Build canonical repo sets on rank 0 for RNPM holdout guard + R0/R1/R2 tiering
                act_res_arr, act_repos, _ = active_meta
                hold_idx_union = set(train_excl_set) | set(int(x) for x in val_eval_docs)
                hold_repos_r0 = {
                    ER.canon_repo_key(act_repos[i])
                    for i in hold_idx_union
                    if 0 <= i < len(act_repos) and ER.canon_repo_key(act_repos[i])
                }
                hold_phs_r0 = {
                    int(prompt_hashes[i]) for i in hold_idx_union if 0 <= i < len(prompt_hashes)
                }
                train_res1_r0 = set()
                train_all_r0 = set()
                for i_d in range(len(offs)):
                    if i_d in hold_idx_union:
                        continue
                    rk_c = ER.canon_repo_key(act_repos[i_d]) if i_d < len(act_repos) else ""
                    if not rk_c:
                        continue
                    train_all_r0.add(rk_c)
                    if int(act_res_arr[i_d]) != 0:
                        # Before metadata finishes (`res == -1`), conservatively treat primary repos as R2 unless known res0-only
                        train_res1_r0.add(rk_c)
                train_res0_only_r0 = train_all_r0 - train_res1_r0

                plan_pkg = (
                    "ok",
                    shard_of, n_prompts, eff_shards, val_eval_docs, swa_sel_docs, seen_curve_docs, unseen_curve_docs,
                    sorted(train_excl_set), p_inc, repo_ids, idio_w_np, idio_info,
                    sel_stats, round(meta_s, 2), meta_err, bool(meta_pending),
                )
            except Exception as r0_exc:
                plan_pkg = ("err", repr(r0_exc))
                hold_repos_r0 = set()
                hold_phs_r0 = set()
                train_res1_r0 = set()
                train_res0_only_r0 = set()
        else:
            plan_pkg = None
            hold_repos_r0 = set()
            hold_phs_r0 = set()
            train_res1_r0 = set()
            train_res0_only_r0 = set()

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        if plan_pkg is None or plan_pkg[0] == "err":
            raise RuntimeError(f"Rank-0 stage-1 planning failed: {plan_pkg[1] if plan_pkg else 'None'}")
        (
            _,
            shard_of, n_prompts, eff_shards, val_eval_docs, swa_sel_docs, seen_curve_docs, unseen_curve_docs,
            train_excl_list, p_inc, repo_ids, idio_w_np, idio_info,
            sel_stats, meta_s, meta_err, meta_pending,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)

        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)]

        # 4b. Launch zero-hardcode `/data/train/extra` RNPM workers BEFORE 3-stage CUDA compile warmup (~35s overlap)
        train_dir_resolved = (
            args.data
            if os.path.isfile(os.path.join(args.data, "tokens.bin"))
            else os.path.join(args.data, "train")
        )
        v_toks = ER.VirtualShardMap(toks)
        v_cats = ER.VirtualShardMap(cats_mmap)
        eff_extra_p_max = (
            float(args.extra_p_max)
            if float(args.extra_p_max) >= 0.0
            else (0.74 if bool(args.sub10_proxy) else 0.42)
        )
        extra_mode_box = [0]
        extra_tfrac_box = [0.0]
        if bool(args.extra_enable) and eff_extra_p_max > 0.0 and float(args.extra_off_frac) > 0.0:
            rnpm_ctrl = ER.RNPMStreamController(
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                train_dir=train_dir_resolved,
                out_dir=args.out,
                tok_path=os.path.join(args.out, "custom_tok.json"),
                v_toks=v_toks,
                v_cats=v_cats,
                prim_offs=offs,
                prim_sess_hashes=sess_hashes,
                prim_shard_of=shard_of,
                eff_shards=eff_shards,
                seed=args.seed,
                sub10_proxy=bool(args.sub10_proxy),
                target_train_wall=float(args.target_train_wall),
                hold_repos=hold_repos_r0,
                hold_phs=hold_phs_r0,
                train_res1_repos=train_res1_r0,
                train_res0_only_repos=train_res0_only_r0,
                extra_max_toks_m=float(args.extra_max_toks_m),
                r2_keep_prob=float(args.extra_r2_keep),
            )

        # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            if T_final <= 32768:
                # Native 32K speedrun stages: 16K x 16 (262K) -> 32K x 8 (262K) -> 32K x 16 (524K)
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
            stages = [
                (T1, B1, float(args.stage1_end)),
                (T2, B2, float(args.stage2_end)),
                (T3, B3, 2.0),
            ]
        else:
            stages = [(T_final, B_final, 2.0)]

        # H100 80 GiB VRAM guard (`RECENT_FAILURES.md` Cause N1, `nanotb/297`): cap Stage-3 at 32K/GPU when 64K/GPU activations > 56 GiB
        est_act_kib_per_tok = float(args.layers) * (32.6 + 6.0 + 0.006 * float(args.mlp_dim)) * (float(args.hidden) / 1024.0)
        if len(stages) >= 3 and stages[-1][0] >= 32768 and (stages[-1][1] // max(1, world)) >= 2:
            est_act_64k_gib = est_act_kib_per_tok * float(stages[-1][0] * (stages[-1][1] // max(1, world))) / (1024.0 ** 2)
            if est_act_64k_gib > 56.0:
                stages = [(stages[0][0], stages[0][1], stages[0][2]), (T_final, B_final, 2.0)]
                if rank == 0:
                    print(
                        f"[vram_guard] est_act_64k={est_act_64k_gib:.1f}GiB > 56GiB -> capped Stage 3 to 32K/GPU stages={stages}",
                        flush=True,
                    )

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
            if (
                rnpm_ctrl is not None
                and rnpm_ctrl.enabled
                and extra_mode_box[0] == 1
                and rnpm_ctrl.total_extra_docs > 0
            ):
                keep_prim = resampler_box[0].sample_mask(ep)
                prim_lens = (offs[keep_prim, 1] - offs[keep_prim, 0]).astype(np.float64)
                if not bool(args.golden_part_tile):
                    prim_lens = np.minimum(prim_lens, float(T_stage))
                prim_eff_toks = float(prim_lens.sum())
                sel_ex = rnpm_ctrl.sample_extra_doc_indices(
                    prim_eff_toks=prim_eff_toks,
                    T_stage=T_stage,
                    ep=ep,
                    t_frac=float(extra_tfrac_box[0]),
                    extra_p_max=eff_extra_p_max,
                    extra_cool_start=float(args.extra_cool_start),
                    extra_off_frac=float(args.extra_off_frac),
                    golden_part_tile=bool(args.golden_part_tile),
                )
                if len(sel_ex) > 0:
                    all_mask = np.zeros(len(rnpm_ctrl.all_offs), dtype=bool)
                    all_mask[:len(keep_prim)] = keep_prim
                    all_mask[sel_ex] = True
                    return pack_epoch_sharded_bins(
                        rnpm_ctrl.all_offs, T_stage, rnpm_ctrl.all_shard_of, eff_shards,
                        _StaticMaskAdapter(all_mask), rnpm_ctrl.all_sess_hashes,
                        one_win_per_sess=bool(args.one_win_per_sess),
                        ctx_warmup=cw,
                        epoch=ep,
                        layer_windows=layer_windows,
                        golden_part_tile=bool(args.golden_part_tile),
                    )
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=layer_windows,
                golden_part_tile=bool(args.golden_part_tile),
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
        )
        model = M.MHGAU(mcfg).to(device)
        model.reset_parameters(args.seed)
        if args.surface_emb or args.use_surf_head:
            surf_specials = set(int(x) for x in ctok.special_tokens.values())
            surf_specials.update(int(x) for x in getattr(ctok, "system_bodies", {}).values())
            surf_specials.update([int(ctok.bos_id), int(ctok.eos_id)])
            if eot_id >= 0:
                surf_specials.add(int(eot_id))
            surf_rows = lexical.surface_rows(
                ctok.pb, tagger.canon_lut, specials=surf_specials, variant=int(args.surface_variant)
            )
            if args.surface_emb:
                model.attach_surface_rows(surf_rows, variant=int(args.surface_variant))
            if args.use_surf_head:
                model.attach_head_surface_rows(surf_rows, variant=int(args.surface_variant))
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
            emb_wd=float(args.emb_wd),
            head_row_eq=float(args.head_row_eq),
        )
        opt.set_head_idio_weights(idio_w_np)
        if args.compile and device.type == "cuda":
            opt.warmup_compiled_helpers()
        rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, args.rope_theta, device)
        pb_lens_gpu = torch.tensor(ctok.pb_lens, dtype=torch.float64, device=device)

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

        # 11-Category LUTs (`0..8` + `9:args_orphan` in rotated window prefixes `sf > 0` + `10:stub_empty_args` = 0.0)
        orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
        w_dead_lut = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_antecedent_src, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w, 0.0],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w, 0.0],
            dtype=torch.float32, device=device,
        )
        if bool(args.ctx_only_conj):
            conj_cat_lut = torch.tensor(
                [True, False, True, True, False, False, False, False, True, False, False],
                dtype=torch.bool, device=device,
            )
        else:
            conj_cat_lut = torch.tensor(
                [True, False, True, True, False, False, True, True, True, True, False],
                dtype=torch.bool, device=device,
            )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff,
            vocab=ctok.vocab_size,
            hidden=args.hidden,
            device=device,
            world=world,
            surf_rows=(model._head_surface_rows if bool(args.use_surf_head) else None),
            surf_variant=int(args.surface_variant),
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
            w7_cur = (1.0 - p_cal) * args.w_args_grounded + p_cal * args.w_args

            if t_frac >= args.stage2_end:
                stg12_scale = 0.0
            elif t_frac <= args.stage1_end:
                stg12_scale = 1.0
            else:
                stg12_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)

            conj_end_eff = float(args.conj_end) if bool(args.ctx_only_conj) else float(args.stage2_end)
            if t_frac >= conj_end_eff:
                conj_scale = 0.0
            elif t_frac <= args.stage1_end:
                conj_scale = 1.0
            else:
                conj_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, conj_end_eff - args.stage1_end)

            beta_conj_cur = (args.beta_conj_max * conj_scale) if has_conj_vocab else 0.0
            lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

        def run_step(
            batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, batch_mult: float = 1.0,
            bypass_drop_cur: float = 0.0, bypass_seed_cur: int = 0, head_drop_cur: float = 0.0,
            prof_tag=None,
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
                    if bool(args.unbiased_mtp):
                        score2 = torch.where(
                            w2_cand > 0.0,
                            w2_cand + 1e-4 * torch.rand_like(w2_cand),
                            torch.full_like(w2_cand, -1.0),
                        )
                        _, idx2 = torch.topk(score2, k=k2, largest=True, sorted=False)
                        w2_sel = w2_cand.index_select(0, idx2)
                    else:
                        w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap, N_loc - 2)
                    if bool(args.unbiased_mtp):
                        score3 = torch.where(
                            w3_cand > 0.0,
                            w3_cand + 1e-4 * torch.rand_like(w3_cand),
                            torch.full_like(w3_cand, -1.0),
                        )
                        _, idx3 = torch.topk(score3, k=k3, largest=True, sorted=False)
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
                    bypass_drop_p=bypass_drop_cur,
                    bypass_seed=bypass_seed_cur,
                )
            else:
                h = model.hidden(
                    ids, cos, sin, doc_keep, cu, mx,
                    log_pos=log_pos, sink_local=sink_local,
                    bypass_drop_p=bypass_drop_cur,
                    bypass_seed=bypass_seed_cur,
                )
            if do_prof:
                ev1.record()

            h_ce = F.dropout(h, p=head_drop_cur, training=True) if head_drop_cur > 0.0 else h
            loss_main = CK.FusedDenseBF16CE.apply(
                h_ce, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True,
            )

            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    with torch.no_grad():
                        e1_2 = model.embed_tokens(tgt.index_select(0, idx2)).detach()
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
                        e1_3 = model.embed_tokens(tgt.index_select(0, idx3)).detach()
                        e2_3 = model.embed_tokens(tgt.index_select(0, idx3 + 1)).detach()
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

            if bool(args.adamc_enable) and float(args.emb_wd) > 0.0:
                opt.adam.param_groups[0]["weight_decay"] = float(args.emb_wd) * min(
                    1.0, max(0.0, adam_lr_cur / max(1e-12, peak_adam_lr))
                )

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
                    mtp_wd_scale = (
                        min(1.0, max(0.0, mtp_lr / max(1e-12, peak_mtp_lr)))
                        if bool(args.adamc_enable)
                        else 1.0
                    )
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                        grp["weight_decay"] = mtp_opt.defaults["weight_decay"] * mtp_wd_scale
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

        # 7. Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes (`Cause N1`: CPU `init_sd`)
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        for s_i, (T_s, B_s, _) in enumerate(stages):
            if device.type != "cuda" and s_i > 0:
                break
            n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
            warm_tf = 0.05 if s_i < 2 else 0.80
            warm_loader = StageLoader(
                v_toks, v_cats, T_s, B_s, rank, world, args.seed + 1000,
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
        if device.type == "cuda":
            torch.cuda.empty_cache()
        opt.reset_from_model()
        opt.set_head_idio_weights(idio_w_np)
        opt.zero_grads()

        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac = stages[0]
        base_bt = float(max(1, cur_T * cur_B))
        cur_batch_mult = 1.0
        if rnpm_ctrl is not None and rnpm_ctrl.enabled:
            rnpm_ctrl.poll_and_broadcast()
            if rnpm_ctrl.total_extra_docs > 0 and float(args.extra_off_frac) > 0.0:
                extra_mode_box[0] = 1
                epoch_cache.clear()
            else:
                # Even if first shard is still streaming during CPU smoke, turn extra_mode on once mounted
                extra_mode_box[0] = 1
        loader = StageLoader(
            v_toks, v_cats, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
        )
        first_batch = loader.next(device)

        if rank == 0:
            n_params = sum(p.numel() for p in model.parameters())
            n_mtp_p = sum(p.numel() for p in mtp_params)
            rnpm_disc = rnpm_ctrl.discovery_meta if rnpm_ctrl is not None else {"enabled": False}
            rnpm_init_docs = int(rnpm_ctrl.total_extra_docs) if rnpm_ctrl is not None else 0
            rnpm_init_m = round((rnpm_ctrl.total_extra_toks / 1e6), 2) if rnpm_ctrl is not None else 0.0
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={conj_stats} "
                f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                f"FA3=(glob={fa3_glob},win={fa3_win}) triton_trunk={M.TK._HAS_TRITON} "
                f"smem_ce={smem_ok}(chunk={ce_chunk_eff},fp32_mm={ce_ws.use_mm_fp32_out},addmm={ce_ws.use_addmm_fp32_out}) "
                f"probe9={[int(x) for x in probe_counts.tolist()]} "
                f"surf={int(args.surface_emb)}(wd={args.emb_wd},adamc={int(args.adamc_enable)},air={int(args.air_decay)}) "
                f"extra_rnpm=(p_max={eff_extra_p_max:.2f},init_docs={rnpm_init_docs},init_M={rnpm_init_m},disc={rnpm_disc}) "
                f"bdrop={args.bypass_drop} idio={idio_info} stages={[(t, b, e) for (t, b, e) in stages]} sel={sel_stats}",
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
        post_cal_reserve_s = 5.5 if (args.swa_enable or args.pema_enable or args.cal_head_temp) else 0.5
        step_budget_s = max(10.0, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
        curve_step_set = {
            int(x.strip()) for x in str(args.curve_steps).split(",") if x.strip() and int(x.strip()) > 0
        }
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"train_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s curve_steps={sorted(curve_step_set)}",
                flush=True,
            )

        # 8. Clocked Pure-Static Speedrun Loop + EDM2 Power-EMA + Geodesic Cooldown SWA + Generalization Curves
        n_swa_snaps = max(2, int(args.swa_snaps)) if args.swa_enable else 0
        swa_lo = float(args.swa_start_frac)
        if rnpm_ctrl is not None and rnpm_ctrl.enabled and float(args.extra_off_frac) > 0.0:
            swa_lo = min(0.92, max(swa_lo, float(args.extra_off_frac)))
        swa_thresh = [
            swa_lo + (1.0 - swa_lo) * (i + 1) / float(n_swa_snaps) for i in range(n_swa_snaps)
        ] if n_swa_snaps > 0 else []
        swa_next_idx = 0
        swa_state = None

        n_pema_snaps = max(2, int(args.pema_snaps)) if args.pema_enable else 0
        pema_lo = float(args.pema_start_frac)
        pema_gamma = float(args.pema_gamma)
        pema_thresh = [
            pema_lo + (0.995 - pema_lo) * (i + 1) / float(n_pema_snaps) for i in range(n_pema_snaps)
        ] if n_pema_snaps > 0 else []
        pema_next_idx = 0
        pema_state = None

        all_vocab_ids = torch.arange(int(ctok.vocab_size), dtype=torch.long, device=device)

        @torch.no_grad()
        def _composed_head_shard_fp32() -> torch.Tensor:
            if getattr(model, "_head_surface_rows", None) is None:
                return opt.head_sh.detach().clone()
            V_h, D_h = int(ctok.vocab_size), int(args.hidden)
            if use_ddp and world > 1:
                full_h = torch.empty((opt.head_vocab_pad, D_h), dtype=torch.float32, device=device)
                dist.all_gather_into_tensor(full_h, opt.head_sh.detach())
                h_v = full_h[:V_h]
            else:
                h_v = opt.head_sh.detach()[:V_h].clone()
            lexical.fold_surface_rows_(h_v, model._head_surface_rows, variant=int(model._head_surface_variant))
            out_sh = torch.zeros_like(opt.head_sh)
            if opt.head_valid_rows > 0:
                out_sh[:opt.head_valid_rows].copy_(h_v[opt.head_r0:opt.head_r1])
            return out_sh

        @torch.no_grad()
        def _accum_weighted_snap(state_dict, w_snap: float):
            w_f = float(w_snap)
            e_eff = model.embed_tokens(all_vocab_ids).detach().float()
            e_rn = torch.linalg.vector_norm(e_eff, dim=-1, keepdim=True)
            hd = _composed_head_shard_fp32()
            hd_rn = torch.linalg.vector_norm(hd, dim=-1, keepdim=True)
            if state_dict is None:
                return {
                    "count": 1,
                    "w_sum": w_f,
                    "P_sh": {k: v.detach().mul(w_f) for k, v in opt.P_sh.items()},
                    "P_rn": {
                        k: torch.linalg.vector_norm(v.detach(), dim=-1, keepdim=True).mul_(w_f)
                        for k, v in opt.P_sh.items()
                    },
                    "head_sh": hd.mul(w_f),
                    "head_rn": hd_rn.mul(w_f),
                    "emb_folded": e_eff.mul(w_f),
                    "emb_rn": e_rn.mul(w_f),
                    "oned": [p.detach().float().mul(w_f) for p in opt.adam_params[1:]],
                }
            for k, v in opt.P_sh.items():
                vd = v.detach()
                state_dict["P_sh"][k].add_(vd, alpha=w_f)
                state_dict["P_rn"][k].add_(torch.linalg.vector_norm(vd, dim=-1, keepdim=True), alpha=w_f)
            state_dict["head_sh"].add_(hd, alpha=w_f)
            state_dict["head_rn"].add_(hd_rn, alpha=w_f)
            state_dict["emb_folded"].add_(e_eff, alpha=w_f)
            state_dict["emb_rn"].add_(e_rn, alpha=w_f)
            for acc, p in zip(state_dict["oned"], opt.adam_params[1:]):
                acc.add_(p.detach().float(), alpha=w_f)
            state_dict["count"] += 1
            state_dict["w_sum"] += w_f
            return state_dict

        @torch.no_grad()
        def _take_swa_snap():
            nonlocal swa_state
            swa_state = _accum_weighted_snap(swa_state, 1.0)

        @torch.no_grad()
        def _take_pema_snap(t_prog: float):
            nonlocal pema_state
            w_p = max(1e-4, float(t_prog)) ** pema_gamma
            pema_state = _accum_weighted_snap(pema_state, w_p)

        curve_log = []

        @torch.no_grad()
        def _eval_curve_milestone(tag_label: str, step_num: int, use_leaf_views: bool):
            if not seen_curve_docs or not unseen_curve_docs:
                return
            t_ev0 = time.perf_counter()
            if use_leaf_views:
                bf16_lv = opt.bf16_layer_views
                w_ve_lv = opt.w_ve_all_leaf
                W_h = opt.head_act[:ctok.vocab_size]
            else:
                bf16_lv = None
                w_ve_lv = None
                W_raw_ev = model.lm_head.weight.detach()
                if getattr(model, "_head_surface_rows", None) is not None:
                    W_raw_ev = lexical.compose_vocab(
                        W_raw_ev, model._head_surface_rows, variant=int(model._head_surface_variant)
                    )
                W_h = W_raw_ev.to(opt.act_dtype)
            seen_m = eval_memmap_docs_bpb(
                model, ctok, toks, cats_mmap, offs, seen_curve_docs,
                rope_cos, rope_sin, pb_lens_gpu, W_h, bf16_lv, w_ve_lv,
                T_final, eot_id, device, rank, world, use_ddp,
            )
            unseen_m = eval_memmap_docs_bpb(
                model, ctok, toks, cats_mmap, offs, unseen_curve_docs,
                rope_cos, rope_sin, pb_lens_gpu, W_h, bf16_lv, w_ve_lv,
                T_final, eot_id, device, rank, world, use_ddp,
            )
            ev_s = round(time.perf_counter() - t_ev0, 3)
            rec = {
                "tag": str(tag_label),
                "step": int(step_num),
                "tokens": int(total_tokens),
                "clock_s": round(float(clock.total()) if rank == 0 else elapsed_s, 2),
                "seen": seen_m,
                "unseen": unseen_m,
                "mem_gap_all": round(unseen_m["bpb_all"] - seen_m["bpb_all"], 6),
                "mem_gap_cpy": round(unseen_m["bpb_cpy"] - seen_m["bpb_cpy"], 6),
                "eval_s": ev_s,
            }
            if use_ddp:
                r_list = [rec if rank == 0 else None]
                dist.broadcast_object_list(r_list, src=0)
                rec = r_list[0]
            curve_log.append(rec)
            if rank == 0:
                print(
                    f"[curve_eval {tag_label}] step={step_num} tok={total_tokens/1e9:.3f}B t={rec['clock_s']:.1f}s "
                    f"seen=(all={seen_m['bpb_all']:.4f},syn={seen_m['bpb_syn']:.4f},cpy={seen_m['bpb_cpy']:.4f}) "
                    f"unseen=(all={unseen_m['bpb_all']:.4f},syn={unseen_m['bpb_syn']:.4f},cpy={unseen_m['bpb_cpy']:.4f}) "
                    f"mem_gap=(all={rec['mem_gap_all']:+.4f},cpy={rec['mem_gap_cpy']:+.4f}) eval_s={ev_s:.2f}s",
                    flush=True,
                )

        step = 0
        stage_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        stage_log = []
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
        elapsed_s = 0.0
        avg_dt = 0.08
        last_sync_step = 0
        last_sync_tot = 0.0
        finalized_in_clock = False
        swa_info = {"enabled": bool(args.swa_enable), "snaps": 0, "picked": "last"}
        cal_info = {"enabled": bool(args.cal_head_temp), "tau": 1.0, "applied": False}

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
            extra_tfrac_box[0] = t_frac_sched

            # (B17-1) LocalBypassDrop schedule: constant on [bypass_drop_start, bypass_drop_steady_end], linear ramp to 0 by bypass_drop_end
            bd_p = float(args.bypass_drop)
            bd_s0 = float(args.bypass_drop_start)
            bd_s1 = float(args.bypass_drop_steady_end)
            bd_e = float(args.bypass_drop_end)
            if bd_p > 0.0 and bd_s0 <= t_frac_sched < bd_e:
                if t_frac_sched <= bd_s1:
                    bypass_drop_cur = bd_p
                else:
                    bypass_drop_cur = bd_p * max(0.0, (bd_e - t_frac_sched) / max(1e-6, bd_e - bd_s1))
            else:
                bypass_drop_cur = 0.0
            bypass_seed_cur = int(args.seed) * 1000003 + step * 7919

            # Optional trunk/emb/head dropout schedule (0.0 by default in exp04 to isolate LocalBypassDrop)
            d_lo = float(args.drop_start_frac)
            d_hi = float(args.swa_start_frac)
            if d_lo <= t_frac_sched < d_hi and (
                float(args.swiglu_drop) > 0.0 or float(args.emb_drop) > 0.0 or float(args.head_drop) > 0.0
            ):
                cd_start = max(d_lo + 0.05, 1.0 - float(args.wsd_decay) * 0.5)
                drop_scale = 1.0 if t_frac_sched <= cd_start else max(0.0, (d_hi - t_frac_sched) / max(1e-6, d_hi - cd_start))
                M.TK.set_swiglu_dropout(float(args.swiglu_drop) * drop_scale)
                model.emb_drop_p = float(args.emb_drop) * drop_scale
                head_drop_cur = float(args.head_drop) * drop_scale
            else:
                M.TK.set_swiglu_dropout(0.0)
                model.emb_drop_p = 0.0
                head_drop_cur = 0.0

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
                air_decay=bool(args.air_decay),
            )
            ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * ratio

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult,
                bypass_drop_cur=bypass_drop_cur, bypass_seed_cur=bypass_seed_cur, head_drop_cur=head_drop_cur,
                prof_tag=prof_tag,
            )

            should_finalize_now = (not finalized_in_clock) and (
                (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )

            if pema_next_idx < len(pema_thresh) and (t_frac_sched >= pema_thresh[pema_next_idx] or should_finalize_now):
                _take_pema_snap(max(t_frac_sched, pema_thresh[pema_next_idx]))
                while pema_next_idx < len(pema_thresh) and t_frac_sched >= pema_thresh[pema_next_idx]:
                    pema_next_idx += 1
                if pema_state is not None and pema_state["count"] > pema_next_idx:
                    pema_next_idx = pema_state["count"]

            if swa_next_idx < len(swa_thresh) and (t_frac_sched >= swa_thresh[swa_next_idx] or should_finalize_now):
                _take_swa_snap()
                while swa_next_idx < len(swa_thresh) and t_frac_sched >= swa_thresh[swa_next_idx]:
                    swa_next_idx += 1
                if swa_state is not None and swa_state["count"] > swa_next_idx:
                    swa_next_idx = swa_state["count"]

            if step in curve_step_set and not should_finalize_now:
                _eval_curve_milestone(f"s{step}", step, use_leaf_views=use_direct_leaf)

            if should_finalize_now:
                if step in curve_step_set:
                    _eval_curve_milestone(f"s{step}", step, use_leaf_views=use_direct_leaf)
                M.TK.set_swiglu_dropout(0.0)
                model.emb_drop_p = 0.0
                model.eval()
                _ = opt.sync_fp32_to_model()
                model.fold_surface_rows()
                model.fold_head_surface_rows()
                opt.head_sh.zero_()
                if opt.head_valid_rows > 0:
                    opt.head_sh[:opt.head_valid_rows].copy_(
                        model.lm_head.weight.detach()[opt.head_r0:opt.head_r1].float()
                    )

                has_swa = (swa_state is not None and swa_state["count"] >= 2)
                has_pema = (pema_state is not None and pema_state["count"] >= 2)
                if (has_swa or has_pema) and swa_sel_docs:
                    t_swa0 = time.perf_counter()
                    last_P_sh = {k: v.detach().clone() for k, v in opt.P_sh.items()}
                    last_head_sh = opt.head_sh.detach().clone()
                    last_emb = model.embed.weight.detach().float().clone()
                    last_emb_rn = torch.linalg.vector_norm(last_emb, dim=-1, keepdim=True)
                    last_oned = [p.detach().float().clone() for p in opt.adam_params[1:]]

                    def _norm_bank(st_d):
                        inv_w = 1.0 / max(1e-12, float(st_d["w_sum"]))
                        return {
                            "P_sh": {k: (v * inv_w) for k, v in st_d["P_sh"].items()},
                            "P_rn": {k: (v * inv_w) for k, v in st_d["P_rn"].items()},
                            "head_sh": st_d["head_sh"] * inv_w,
                            "head_rn": st_d["head_rn"] * inv_w,
                            "emb": st_d["emb_folded"] * inv_w,
                            "emb_rn": st_d["emb_rn"] * inv_w,
                            "oned": [acc * inv_w for acc in st_d["oned"]],
                        }

                    banks = {}
                    if has_swa:
                        banks["swa"] = _norm_bank(swa_state)
                    if has_pema:
                        banks["pema"] = _norm_bank(pema_state)

                    @torch.no_grad()
                    def _global_head_frob_sq(t_sh: torch.Tensor) -> float:
                        sq = t_sh.double().square().sum()
                        if use_ddp:
                            dist.all_reduce(sq, op=dist.ReduceOp.SUM)
                        return float(sq.item())

                    last_head_frob = math.sqrt(max(1e-24, _global_head_frob_sq(last_head_sh)))

                    @torch.no_grad()
                    def _apply_reprojected_blend(bank_name: str, alpha: float, head_geom: str = "frob"):
                        if alpha <= 0.0 or bank_name == "last":
                            for k in opt.P_sh:
                                opt.P_sh[k].copy_(last_P_sh[k])
                            opt.head_sh.copy_(last_head_sh)
                            model.embed.weight.copy_(last_emb.to(model.embed.weight.dtype))
                            for p, lp in zip(opt.adam_params[1:], last_oned):
                                p.data.copy_(lp.to(p.dtype))
                        else:
                            bk = banks[bank_name]
                            w_l = 1.0 - float(alpha)
                            w_a = float(alpha)
                            for k in opt.P_sh:
                                m = w_l * last_P_sh[k] + w_a * bk["P_sh"][k]
                                rn_tgt = (
                                    w_l * torch.linalg.vector_norm(last_P_sh[k], dim=-1, keepdim=True)
                                    + w_a * bk["P_rn"][k]
                                )
                                opt.P_sh[k].copy_(
                                    m * (rn_tgt / torch.linalg.vector_norm(m, dim=-1, keepdim=True).clamp(min=1e-12))
                                )
                            mh = w_l * last_head_sh + w_a * bk["head_sh"]
                            if head_geom == "frob":
                                mh_frob = math.sqrt(max(1e-24, _global_head_frob_sq(mh)))
                                opt.head_sh.copy_(mh * float(last_head_frob / mh_frob))
                            else:
                                rn_h = (
                                    w_l * torch.linalg.vector_norm(last_head_sh, dim=-1, keepdim=True)
                                    + w_a * bk["head_rn"]
                                )
                                opt.head_sh.copy_(
                                    mh * (rn_h / torch.linalg.vector_norm(mh, dim=-1, keepdim=True).clamp(min=1e-12))
                                )
                            me = w_l * last_emb + w_a * bk["emb"]
                            rn_e = w_l * last_emb_rn + w_a * bk["emb_rn"]
                            e_proj = me * (rn_e / torch.linalg.vector_norm(me, dim=-1, keepdim=True).clamp(min=1e-12))
                            model.embed.weight.copy_(e_proj.to(model.embed.weight.dtype))
                            for p, lp, ap in zip(opt.adam_params[1:], last_oned, bk["oned"]):
                                p.data.copy_((w_l * lp + w_a * ap).to(p.dtype))
                        _ = opt.sync_fp32_to_model()
                        model._ws_dirty = True

                    cand_specs = [("last_0.00", "last", "frob", 0.0)]
                    if has_swa:
                        cand_specs.extend([
                            ("frob_0.50", "swa", "frob", 0.50),
                            ("frob_0.75", "swa", "frob", 0.75),
                            ("frob_1.00", "swa", "frob", 1.00),
                            ("row_1.00", "swa", "row", 1.00),
                        ])
                    if has_pema:
                        cand_specs.extend([
                            ("pema_frob_1.00", "pema", "frob", 1.00),
                            ("pema_row_1.00", "pema", "row", 1.00),
                        ])

                    cand_bpb = {}
                    spec_map = {}
                    last_applied_key = "last_0.00"
                    for c_key, b_name, geom, alpha in cand_specs:
                        spec_map[c_key] = (b_name, geom, alpha)
                        if c_key != "last_0.00":
                            _apply_reprojected_blend(b_name, alpha, head_geom=geom)
                            last_applied_key = c_key
                        W_h_eval = model.lm_head.weight.detach().to(opt.act_dtype)
                        ev_a = eval_memmap_docs_bpb(
                            model, ctok, toks, cats_mmap, offs, swa_sel_docs,
                            rope_cos, rope_sin, pb_lens_gpu, W_h_eval, None, None,
                            T_final, eot_id, device, rank, world, use_ddp,
                        )
                        cand_bpb[c_key] = float(ev_a["bpb_all"])

                    best_key = min(cand_bpb.keys(), key=lambda a: cand_bpb[a])
                    if cand_bpb[best_key] > cand_bpb["last_0.00"] - 1e-5:
                        best_key = "last_0.00"
                    best_bname, best_geom, best_alpha = spec_map[best_key]
                    if best_key != last_applied_key:
                        _apply_reprojected_blend(best_bname, best_alpha, head_geom=best_geom)
                    swa_info = {
                        "enabled": True,
                        "snaps": int(swa_state["count"]) if swa_state is not None else 0,
                        "pema_snaps": int(pema_state["count"]) if pema_state is not None else 0,
                        "pema_gamma": float(pema_gamma) if has_pema else 0.0,
                        "cand_bpb": {str(k): round(v, 6) for k, v in cand_bpb.items()},
                        "picked": best_key,
                        "picked_alpha": float(best_alpha),
                        "eval_s": round(time.perf_counter() - t_swa0, 2),
                    }
                    if rank == 0:
                        print(f"[swa_select] {swa_info}", flush=True)

                _eval_curve_milestone("post_swa", step, use_leaf_views=False)
                if bool(args.cal_head_temp) and swa_sel_docs:
                    cal_info = fit_head_temp_memmap(
                        model, ctok, toks, cats_mmap, offs, swa_sel_docs,
                        rope_cos, rope_sin, pb_lens_gpu,
                        T_final, eot_id, device, rank, world, use_ddp,
                    )
                    if rank == 0:
                        print(f"[head_temp_cal] {cal_info}", flush=True)
                    if cal_info.get("applied", False):
                        _eval_curve_milestone("post_cal", step, use_leaf_views=False)
                finalized_in_clock = True

            go = clock.stop()

            early_poll_step = 2 if smoke_small else 96
            near_boundary = (
                step <= 4
                or step == early_poll_step
                or (step % 8 == 0)
                or (step in curve_step_set)
                or (not go)
                or should_finalize_now
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (extra_mode_box[0] == 1 and abs(t_frac_sched - float(args.extra_off_frac)) < 0.03)
                or (args.max_steps == 0 and est_tot >= max(0.0, step_budget_s - 25.0))
            )
            if near_boundary:
                if rank == 0:
                    ctrl_t[0] = float(clock.total())
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t.item())
                if step > last_sync_step and not should_finalize_now and (step not in curve_step_set):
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
                swa_c = swa_state["count"] if swa_state is not None else 0
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} bdrop={bypass_drop_cur:.2f} swa={swa_c} "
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
            extra_tfrac_box[0] = t_frac_next

            # 8b. One-time pure-primary `/data/train` cooldown cutover at `t_frac_next >= extra_off_frac`
            did_stage_rebuild = False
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
                    extra_tfrac_box[0] = t_frac_next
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

                    # Hot-swap completed background `AsyncMetadataScanner` plan + `repo_df` weights at stage boundary!
                    if meta_pending:
                        if rank == 0:
                            try:
                                raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=0.25, force_kill=False)
                                still_running = (meta_err2 == "running")
                                if raw_m2 is not None:
                                    act_m2 = _slice_raw_meta(raw_m2)
                                    _, val2, excl2 = split_and_guard_holdout_docs(
                                        offs, act_m2, prompt_hashes, 0, k_val_eval,
                                        args.seed, args.seq_len, prev_fit=[], prev_val=val_eval_docs,
                                    )
                                    excl2 = _guard_sub10_gt(excl2, act_m2, True)
                                    p_inc2, repo_ids2, sel_stats2 = compute_selection_plan(
                                        offs, act_m2, prompt_hashes, excl2,
                                        T=args.seq_len,
                                        one_win_per_sess=bool(args.one_win_per_sess),
                                        tier_a_frac=args.tier_a_frac,
                                        repo_alpha=args.repo_alpha,
                                        res0_rel=args.res0_rel,
                                        dup_rel=args.dup_rel,
                                        golden_part_tile=bool(args.golden_part_tile),
                                    )
                                    swa_s2, seen_c2, unseen_c2 = select_curve_doc_sets(
                                        offs, cats_mmap, val2, excl2, p_inc2,
                                        k_curve=k_curve_eff, seed=args.seed, smoke_small=smoke_small,
                                    )
                                    idio_w2, idio_i2 = compute_vocab_repo_df(
                                        toks, offs, repo_ids2, excl2, ctok,
                                        max_repos=int(args.idio_max_repos), lambda_rad=float(args.idio_row_tether),
                                    )
                                    sel_stats2["meta_hotswapped"] = True
                                    sel_stats2["n_val_eval"] = len(val2)
                                    sel_stats2["n_swa_sel"] = len(swa_s2)
                                    sel_stats2["n_seen_curve"] = len(seen_c2)
                                    sel_stats2["n_unseen_curve"] = len(unseen_c2)
                                    hs_pkg = (
                                        "swapped", val2, swa_s2, seen_c2, unseen_c2, sorted(excl2),
                                        p_inc2, repo_ids2, idio_w2, idio_i2, sel_stats2, round(meta_s2, 2), meta_err2,
                                    )
                                elif still_running:
                                    hs_pkg = ("running", None, None, None, None, None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                                else:
                                    hs_pkg = ("failed", None, None, None, None, None, None, None, None, None, None, round(meta_s2, 2), meta_err2)
                            except Exception as hs_exc:
                                hs_pkg = ("failed", None, None, None, None, None, None, None, None, None, None, 0.0, f"exc:{type(hs_exc).__name__}")
                        else:
                            hs_pkg = None
                        if use_ddp:
                            hs_list = [hs_pkg]
                            dist.broadcast_object_list(hs_list, src=0)
                            hs_pkg = hs_list[0]
                        if hs_pkg[0] == "swapped":
                            meta_pending = False
                            (
                                _, val_eval_docs, swa_sel_docs, seen_curve_docs, unseen_curve_docs, excl2_l,
                                p_inc, repo_ids, idio_w_np, idio_info, sel_stats, meta_s, meta_err,
                            ) = hs_pkg
                            train_excl_set = set(excl2_l)
                            opt.set_head_idio_weights(idio_w_np)
                            resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                            epoch_cache.clear()
                            if rank == 0:
                                print(
                                    f"[meta_hotswap] meta_s={meta_s:.1f}s err={meta_err} idio={idio_info} sel={sel_stats}",
                                    flush=True,
                                )
                        elif hs_pkg[0] == "failed":
                            meta_pending = False
                            meta_s, meta_err = hs_pkg[11], hs_pkg[12]
                            if rank == 0:
                                print(f"[meta_hotswap] kept_intrinsic meta_s={meta_s:.1f}s err={meta_err}", flush=True)

                    if rnpm_ctrl is not None and rnpm_ctrl.enabled:
                        if t_frac_next >= float(args.extra_off_frac):
                            rnpm_ctrl.stop_workers()
                            extra_mode_box[0] = 0
                            epoch_cache.clear()
                            frac_next = 0.0
                        else:
                            n_m_stg = rnpm_ctrl.poll_and_broadcast()
                            if n_m_stg > 0 or extra_mode_box[0] == 1:
                                epoch_cache.clear()
                                frac_next = 0.0

                    cur_stage_idx += 1
                    cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        v_toks, v_cats, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                    )
                    did_stage_rebuild = True
                    if rank == 0:
                        ex_docs = int(rnpm_ctrl.total_extra_docs) if rnpm_ctrl is not None else 0
                        ex_m = round((rnpm_ctrl.total_extra_toks / 1e6), 1) if rnpm_ctrl is not None else 0.0
                        print(
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                            f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f}) "
                            f"extra=(mode={extra_mode_box[0]},docs={ex_docs},tok_M={ex_m},tiers={rnpm_ctrl.tier_doc_counts if rnpm_ctrl else []})",
                            flush=True,
                        )

            if not did_stage_rebuild and rnpm_ctrl is not None and rnpm_ctrl.enabled:
                if extra_mode_box[0] == 1 and t_frac_next >= float(args.extra_off_frac):
                    ep_cd, _ = loader.cursor_state(stage_steps)
                    loader.stop()
                    rnpm_ctrl.stop_workers()
                    extra_mode_box[0] = 0
                    epoch_cache.clear()
                    loader = StageLoader(
                        v_toks, v_cats, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_cd, start_frac=0.0,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                    )
                    if rank == 0:
                        print(
                            f"[extra_cooldown_off] t={elapsed_s:.2f}s step={step} tf={t_frac_next:.3f} -> 100% primary /data/train "
                            f"(streamed_docs={rnpm_ctrl.total_extra_docs}, streamed_M={rnpm_ctrl.total_extra_toks/1e6:.1f}, tiers={rnpm_ctrl.tier_doc_counts})",
                            flush=True,
                        )
                elif step == early_poll_step and extra_mode_box[0] == 1 and (not rnpm_ctrl.workers_done):
                    ep_p, frac_p = loader.cursor_state(stage_steps)
                    loader.stop()
                    n_new_p = rnpm_ctrl.poll_and_broadcast()
                    if n_new_p > 0:
                        epoch_cache.clear()
                        frac_p = 0.0
                    loader = StageLoader(
                        v_toks, v_cats, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_p, start_frac=frac_p,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                    )
                    if rank == 0 and n_new_p > 0:
                        print(
                            f"[extra_mount] step={step} +docs={n_new_p} tot_docs={rnpm_ctrl.total_extra_docs} "
                            f"tot_M={rnpm_ctrl.total_extra_toks/1e6:.1f} tiers={rnpm_ctrl.tier_doc_counts}",
                            flush=True,
                        )

        M.TK.set_swiglu_dropout(0.0)
        model.emb_drop_p = 0.0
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
            _ = opt.sync_fp32_to_model()
            model.fold_surface_rows()
            model.fold_head_surface_rows()

        if rank == 0:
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
                    "conj_stats": conj_stats,
                    "surface_emb": bool(args.surface_emb),
                    "use_surf_head": bool(args.use_surf_head),
                    "head_row_eq": float(args.head_row_eq),
                    "macro_tok": bool(args.macro_tok),
                    "n_macro_bodies": len(getattr(ctok, "system_bodies", {})),
                    "ctx_only_conj": bool(args.ctx_only_conj),
                    "conj_end": float(args.conj_end),
                    "unbiased_mtp": bool(args.unbiased_mtp),
                    "emb_wd": float(args.emb_wd),
                    "adamc_enable": bool(args.adamc_enable),
                    "air_decay": bool(args.air_decay),
                    "extra_rnpm": {
                        "enabled": bool(rnpm_ctrl.enabled) if rnpm_ctrl is not None else False,
                        "p_max": round(eff_extra_p_max, 4),
                        "cool_start": float(args.extra_cool_start),
                        "off_frac": float(args.extra_off_frac),
                        "total_extra_docs": int(rnpm_ctrl.total_extra_docs) if rnpm_ctrl is not None else 0,
                        "total_extra_toks": int(rnpm_ctrl.total_extra_toks) if rnpm_ctrl is not None else 0,
                        "tier_doc_counts": list(rnpm_ctrl.tier_doc_counts) if rnpm_ctrl is not None else [0, 0, 0],
                        "discovery": rnpm_ctrl.discovery_meta if rnpm_ctrl is not None else {},
                    },
                    "head_drop": float(args.head_drop),
                    "bypass_drop": float(args.bypass_drop),
                    "idio_tether": idio_info,
                    "selection": sel_stats,
                    "swa": swa_info,
                    "head_temp_cal": cal_info,
                    "curve_log": curve_log,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                f"stages={stage_log} swa={swa_info}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if rnpm_ctrl is not None:
            rnpm_ctrl.close(cleanup_files=False)
        if meta_scanner is not None:
            meta_scanner.close()
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        if rnpm_ctrl is not None:
            rnpm_ctrl.close(cleanup_files=True)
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
