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

from nanotb import bpb as _nanotb_bpb
from nanotb import clock
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
import model as M
import optim_zero1 as OZ
import pointer_v2 as PV2
import transcopy as TC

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
    ap.add_argument("--stage3_b_mult", type=int, default=2)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,8192,2048,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--use_mlp", type=int, default=1)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--bos_align", type=int, default=1)
    ap.add_argument("--use_copy_lookahead", type=int, default=1)
    ap.add_argument("--use_copy_gate", type=int, default=1)
    ap.add_argument("--copy_drop_p", type=float, default=0.10)
    ap.add_argument("--resid_drop_p", type=float, default=0.04)
    ap.add_argument("--swa_start", type=float, default=0.88)
    ap.add_argument("--swa_every", type=int, default=8)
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
    ap.add_argument("--stage1_end", type=float, default=0.20)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--train_wall_s", type=float, default=3340.0)
    ap.add_argument("--ensemble_members", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD (pure fraction, zero split-fitted constants)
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
    # HOMO_V8_SYM_QUOTE CopyTikTok Repo-Stratified BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # 10-Category Transducer-Canonicalized Copy/Hindsight Weights + HomoConj-CE + Sync-Free TF-MTP-{2,3}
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
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Stacked Post-Loop Calibration (TTT + PointerV2 + RenderCopyV2)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--dyn_eval", type=int, default=1)
    ap.add_argument("--dyn_holdout_docs", type=int, default=24)
    ap.add_argument("--dyn_chunk", type=int, default=256)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--use_pointer_v2", type=int, default=1)
    ap.add_argument("--ptr_train_docs", type=int, default=192)
    ap.add_argument("--ptr_steps", type=int, default=320)
    ap.add_argument("--ptr_lr", type=float, default=2.5e-3)
    ap.add_argument("--use_rendercopy_v2", type=int, default=1)
    ap.add_argument("--rc_steps", type=int, default=180)
    ap.add_argument("--rc_lr", type=float, default=3.0e-3)
    ap.add_argument("--force_enable_post_smoke", type=int, default=0)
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
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.kill()
                self._proc.wait()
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


def _extract_repo_name_str(s: str, user_start: int = 0) -> str:
    scan = s[user_start:user_start + 32768] if user_start > 0 else s[:32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        m2 = REPO_RE.search(scan)
        return m2.group(1).lower() if m2 else ""
    return c.most_common(1)[0][0]


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    """Zero-gzip repository fingerprint strictly after the shared system header."""
    name = _extract_repo_name_str(s, user_start=user_start)
    if not name:
        return 0
    return _hash64_nonzero(name.encode("utf-8"))


def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = M.HOMO_V8_SYM_QUOTE_PAT,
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
                span = s[p0 + 11:p1]
                if span:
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
                    # Mask degenerate repeated 4-gram loops inside <think> (`cat=9`) so backbone gradients stay clean
                    th_idx = np.flatnonzero(is_think)
                    if len(th_idx) >= 48:
                        th_toks = body_ids[th_idx].astype(np.uint64)
                        h4 = (
                            th_toks[:-3] * np.uint64(1315423911)
                            ^ th_toks[1:-2] * np.uint64(2654435761)
                            ^ th_toks[2:-1] * np.uint64(97531)
                            ^ th_toks[3:]
                        )
                        _, inv4, cnt4 = np.unique(h4, return_inverse=True, return_counts=True)
                        if int(cnt4.max()) >= 6:
                            rep_mask = cnt4[inv4] >= 6
                            seen4 = np.zeros(len(cnt4), dtype=np.int32)
                            loop_th = np.zeros(len(th_idx), dtype=bool)
                            for k4 in np.flatnonzero(rep_mask):
                                u4 = int(inv4[k4])
                                seen4[u4] += 1
                                if seen4[u4] >= 4:
                                    loop_th[k4:k4 + 4] = True
                            if bool(loop_th.any()):
                                body_cat[th_idx[loop_th]] = 9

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
    """10-category corpus probe (`0s` overhead via pre-tagged `cats_mmap`, `cat=9` = masked `<think>` loop)."""
    n_probe = min(len(offs), 64)
    counts = np.zeros(10, dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            counts += np.bincount(cats_mmap[slo:shi], minlength=10)[:10]
    tot = max(1, int(counts[:9].sum()))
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
            u0 = float(rng.random())
            if float(p_inc[grp[0]]) >= 0.999:
                always_list.append(grp[0])
                rest_grp = grp[1:]
            else:
                rest_grp = grp
            if rest_grp:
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
    ctx_warmup: int = 4096,
    epoch: int = 0,
    bos_align: bool = True,
):
    """Packs `<=T` sessions intact and `>T` sessions via 1-Window Rotating Eval-Aligned FFD (`bos_align` matches `nanotb.bpb`)."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    L_mid = max(1, T - 1) if bos_align else T
    S = max(1, L_mid // 2)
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
                full_bins.append([(s_idx, slo, shi, 0, False)])
            else:
                short_segs.append((-n, s_idx, slo, shi, 0, False))
        elif one_win_per_sess:
            n_win = (n - L_mid + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            w = (int(epoch) + hv) % n_win
            if w == 0:
                full_bins.append([(s_idx, slo, slo + T, 0, False)])
            elif w == n_win - 1:
                sf_mid = max(1, warm) if bos_align else warm
                full_bins.append([(s_idx, shi - L_mid, shi, sf_mid, bool(bos_align))])
            else:
                lo = w * S
                seg_hi = min(shi, slo + lo + L_mid)
                sf_mid = max(1, warm) if bos_align else warm
                tot_l = (seg_hi - (slo + lo)) + int(bool(bos_align))
                if tot_l == T:
                    full_bins.append([(s_idx, slo + lo, seg_hi, sf_mid, bool(bos_align))])
                else:
                    short_segs.append((-tot_l, s_idx, slo + lo, seg_hi, sf_mid, bool(bos_align)))
        else:
            lo, prev = 0, 0
            while True:
                prep_b = bool(bos_align) and (lo > 0)
                win_cap = L_mid if prep_b else T
                hi = min(n, lo + win_cap)
                seg_len = (hi - lo) + int(prep_b)
                sf = max(int(prep_b), (prev - lo) + int(prep_b))
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf, prep_b)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + lo, slo + hi, sf, prep_b))
                if hi >= n:
                    break
                prev = hi
                lo += S

    short_segs.sort()
    packed_bins = []
    heap = []
    for neg_len, s_idx, a_lo, a_hi, sf, prep_b in short_segs:
        seg_len = -neg_len
        if heap and heap[0][0] + seg_len <= T:
            used, b_idx = heapq.heappop(heap)
            packed_bins[b_idx].append((s_idx, a_lo, a_hi, sf, prep_b))
            if used + seg_len < T:
                heapq.heappush(heap, (used + seg_len, b_idx))
        else:
            b_idx = len(packed_bins)
            packed_bins.append([(s_idx, a_lo, a_hi, sf, prep_b)])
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
        for seg_tup in segs:
            a_lo, a_hi = seg_tup[1], seg_tup[2]
            prep_b = bool(seg_tup[4]) if len(seg_tup) >= 5 else False
            L = (a_hi - a_lo) + int(prep_b)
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
    bos_align: bool = True,
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins = []
    shard_bounds = [0]
    if eff_shards <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = build_eval_aligned_bins(
                offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch, bos_align=bos_align,
            )
        shard_bounds = [0, len(all_bins)]
    else:
        for sh in range(eff_shards):
            s_idx = np.flatnonzero((shard_of == sh) & keep_mask)
            if len(s_idx) > 0:
                all_bins.extend(
                    build_eval_aligned_bins(
                        offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                        sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch, bos_align=bos_align,
                    )
                )
            shard_bounds.append(len(all_bins))
    if not all_bins:
        all_bins = [[(-1, 0, min(T, int(offs[-1, 1]) if len(offs) else T), 0, False)]]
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
    toks: np.ndarray, cats_mmap: np.ndarray, segs, T: int, bos_id: int, eos_id: int, orphan_prefix: int = 0
):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` (with optional `bos_id` prepend + orphan copy damping)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for seg_tup in segs:
        s_idx, a_lo, a_hi, sf = seg_tup[0], seg_tup[1], seg_tup[2], seg_tup[3]
        prep_b = bool(seg_tup[4]) if len(seg_tup) >= 5 else False
        raw_L = a_hi - a_lo
        p_off = 1 if prep_b else 0
        L = raw_L + p_off
        if prep_b:
            ids[pos] = bos_id
        ids[pos + p_off:pos + L] = toks[a_lo:a_hi]
        sf_eff = max(sf, p_off)
        if sf_eff < L and s_idx >= 0:
            elig_tgt[pos + sf_eff:pos + L] = True
            c_slice = cats_mmap[a_lo + (sf_eff - p_off):a_hi]
            if orphan_prefix > 0 and sf > 0:
                c_local = np.array(c_slice, copy=True)
                p_end = min(len(c_local), int(orphan_prefix))
                pre = c_local[:p_end]
                pre[pre == 7] = 10
                cats[pos + sf_eff:pos + L] = c_local
            else:
                cats[pos + sf_eff:pos + L] = c_slice
        elif sf_eff < L:
            elig_tgt[pos + sf_eff:pos + L] = True
            cats[pos + sf_eff:pos + L] = 6
        pos += L
    _pad_tail_2048(ids, pos, T, eos_id)
    return ids, cats, elig_tgt


def build_dense_targets(ids_2d: np.ndarray, cats_2d: np.ndarray, elig_tgt_2d: np.ndarray, eos_id: int):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    elig_pred = np.roll(elig_tgt_2d, -1, axis=1)
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (~elig_pred) | (cat_tgt == 9)
    boundary[:, -1] = True
    valid = ~boundary
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid.reshape(-1)


class StageLoader:
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` + Async Background `TransCopy` Aux Extraction."""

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
        tc_meta: TC.TransCopyTokenizerMeta = None,
        start_ep: int = 0,
        start_frac: float = 0.0,
        orphan_prefix: int = 0,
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
        self.tc_meta = tc_meta
        self.orphan_prefix = int(orphan_prefix)

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_ep_steps = max(1, len(self._perm) // self.B)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(start_frac) * n_ep_steps))))
        self._init_ep = self._cur_ep
        self._init_ep_step = self.ep_step

        self._pin = torch.cuda.is_available()
        aux_tok_cap = max(4096, self.N_loc * 3)
        aux_seg_cap = max(1024, self.bl * 1024)
        self._slots = []
        for _ in range(self.RING_DEPTH):
            sl_d = {
                "ids": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cu": torch.empty(self.N_loc + 1, dtype=torch.int32, pin_memory=self._pin),
                "pos": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "dk": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "tgt": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cat": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
                "val": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "evt": torch.cuda.Event() if self._pin else None,
            }
            if self.tc_meta is not None:
                sl_d["aux_toks"] = torch.empty(aux_tok_cap, dtype=torch.int32, pin_memory=self._pin)
                sl_d["aux_segs"] = torch.empty((aux_seg_cap, 5), dtype=torch.int32, pin_memory=self._pin)
                sl_d["b_bounds"] = torch.empty((self.bl, 2), dtype=torch.int32, pin_memory=self._pin)
            self._slots.append(sl_d)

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
                        orphan_prefix=self.orphan_prefix,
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

                aux_meta = None
                if self.tc_meta is not None:
                    at_np, as_np, bb_np = self.tc_meta.extract_aux_numpy(ids_2d)
                    n_at = len(at_np)
                    n_as = len(as_np)
                    if n_at <= sl["aux_toks"].numel() and n_as <= sl["aux_segs"].shape[0]:
                        sl["aux_toks"].numpy()[:n_at] = at_np
                        sl["aux_segs"].numpy()[:n_as] = as_np
                        sl["b_bounds"].numpy()[:] = bb_np
                        aux_meta = (n_at, n_as, None)
                    else:
                        aux_meta = (n_at, n_as, (at_np, as_np, bb_np))

                item = (slot_idx, cu_len, mx, aux_meta)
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
        slot_idx, cu_len, mx, aux_meta = item
        sl = self._slots[slot_idx]
        if device.type == "cuda":
            tc_aux = None
            if aux_meta is not None:
                n_at, n_as, ovf = aux_meta
                if ovf is None:
                    tc_aux = (
                        sl["aux_toks"][:n_at].to(device, non_blocking=True),
                        sl["aux_segs"][:n_as].to(device, non_blocking=True),
                        sl["b_bounds"].to(device, non_blocking=True),
                    )
                else:
                    at_np, as_np, bb_np = ovf
                    tc_aux = (
                        torch.from_numpy(at_np).to(device),
                        torch.from_numpy(as_np).to(device),
                        torch.from_numpy(bb_np).to(device),
                    )
            out = (
                sl["ids"].to(device, non_blocking=True),
                sl["cu"][:cu_len].to(device, non_blocking=True),
                mx,
                sl["pos"].to(device, non_blocking=True),
                sl["dk"].to(device, non_blocking=True),
                sl["tgt"].to(device, non_blocking=True),
                sl["cat"].to(device, non_blocking=True),
                sl["val"].to(device, non_blocking=True),
                tc_aux,
            )
            if sl["evt"] is not None:
                sl["evt"].record(torch.cuda.current_stream(device))
            self._in_flight_slot = slot_idx
            return out
        tc_aux = None
        if aux_meta is not None:
            n_at, n_as, ovf = aux_meta
            if ovf is None:
                tc_aux = (
                    sl["aux_toks"][:n_at].clone(),
                    sl["aux_segs"][:n_as].clone(),
                    sl["b_bounds"].clone(),
                )
            else:
                at_np, as_np, bb_np = ovf
                tc_aux = (
                    torch.from_numpy(at_np),
                    torch.from_numpy(as_np),
                    torch.from_numpy(bb_np),
                )
        out = (
            sl["ids"].clone(),
            sl["cu"][:cu_len].clone(),
            mx,
            sl["pos"].clone(),
            sl["dk"].clone(),
            sl["tgt"].clone(),
            sl["cat"].clone(),
            sl["val"].clone(),
            tc_aux,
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


def verify_full_stack_causality(
    model,
    ctok: M.CopyTikTok,
    device: torch.device,
    seq_len: int,
    dyn_cfg: dict,
    head_fisher,
    swiglu_grms: dict = None,
    pointer: PV2.SessionPointerV2 = None,
    ptr_cfg: dict = None,
    rc_bonus: PV2.RenderCopyBonus = None,
    rc_cfg: dict = None,
) -> float:
    """Runs exact prefix-perturbation + B=2 batch-isolation causality check across the FULL stacked wrapper
    (`TransCopy` 4-stream PPM-D + `CopyGate` + `SwiGLU+3TS` TTT + `SessionPointerV2` + `RenderCopyBonus`),
    using realistic multi-doc `<tool_response>` + `<think>` + `<tool_call>` spans with non-chunk-aligned `cut`.
    """
    c_sz = max(64, int((dyn_cfg or {}).get("chunk", 128)))
    T_target = min(int(seq_len), max(c_sz * 3 + 73, 640))
    if T_target < 32:
        return 0.0
    w_wrap = M._M(
        model, ctok, device, seq_len,
        dyn_cfg=dyn_cfg, head_fisher=head_fisher, swiglu_grms=swiglu_grms,
        pointer=pointer, ptr_cfg=ptr_cfg, rc_bonus=rc_bonus, rc_cfg=rc_cfg,
    )
    seg = (
        "<|start_header_id|>user<|end_header_id|>\n\nFix calc in /testbed/pkg/mod.py<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n<think>Inspect /testbed/pkg/mod.py first.</think>"
        '<tool_call>{"name": "view", "arguments": {"path": "/testbed/pkg/mod.py"}}</tool_call><|eot_id|>'
        "<|start_header_id|>tool<|end_header_id|>\n\n<tool_response>\n"
        "     1\tdef compute_score(alpha_val, beta_val):\n"
        "     2\t    total = alpha_val + beta_val * 2\n"
        "     3\t    return total\n"
        "</tool_response><|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n<think>Change beta_val * 2 to beta_val * 3.</think>"
        '<tool_call>{"name": "str_replace", "arguments": {"path": "/testbed/pkg/mod.py", '
        '"old_str": "def compute_score(alpha_val, beta_val):\\n    total = alpha_val + beta_val * 2", '
        '"new_str": "def compute_score(alpha_val, beta_val):\\n    total = alpha_val + beta_val * 3"}}</tool_call><|eot_id|>'
    )
    seg_ids = w_wrap.tokenize(seg)
    eos_id = int(model.c["eos_id"])
    bos_id = int(model.c["bos_id"])
    seq = [bos_id]
    while len(seq) < T_target:
        seq.extend(seg_ids)
        if len(seq) < T_target:
            seq.append(eos_id)
            seq.append(bos_id)
    seq = seq[:T_target]

    # Pick `cut` inside a `<tool_call>` region in the second half (non-chunk-aligned) so PointerV2 + RenderCopy + TTT all fire
    sp_ids = PV2.special_role_ids(ctok)
    seq_t = torch.tensor(seq, dtype=torch.long)
    c_pos = PV2.call_positions(seq_t, sp_ids).tolist()
    mid_lo = T_target // 2 + 7
    mid_hi = max(mid_lo + 1, T_target - 16)
    in_mid = [p for p in c_pos if mid_lo <= p < mid_hi and (p % c_sz) != 0]
    cut = int(in_mid[len(in_mid) // 2]) if in_mid else min(T_target - 8, T_target // 2 + 17)

    g = torch.Generator().manual_seed(4242)
    V = int(model.c["vocab"])
    x = seq_t.unsqueeze(0).clone()
    y = x.clone()
    y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_target - cut), generator=g, dtype=torch.long)

    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    diff_1 = float((lx - ly).abs().max().item())

    # Also verify B=2 batch-row invariance (`[x; y]` row 0 matches `lx` across the entire sequence!)
    xy = torch.cat([x, y], dim=0)
    lxy = w_wrap.logits(xy)
    diff_b0 = float((lxy[0, :cut] - lx[0]).abs().max().item())
    diff_b1 = float((lxy[1, :cut] - lx[0]).abs().max().item())
    return max(diff_1, diff_b0, diff_b1)


def _prepare_holdout_windows(w_helper, holdout_texts: list, seq_len: int, min_doc_toks: int, smoke_mode: bool):
    """Builds deterministic list of holdout window plans across all `holdout_texts` so windows can be sharded evenly (`w_i % world == rank`)."""
    n_docs = len(holdout_texts)
    doc_bytes_np = np.zeros((n_docs,), dtype=np.float64)
    all_win_plans = []
    L_eval = _nanotb_bpb.window_len(w_helper, max_window=seq_len)
    for d_idx in range(n_docs):
        text = holdout_texts[d_idx]
        if not text:
            continue
        smoke_cap = max(49152, seq_len * 16)
        if smoke_mode and len(text) > smoke_cap:
            text = text[:smoke_cap]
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
        has_any = False
        n_tok = len(ids_list)
        for lo, hi, s_prev, prepend in _nanotb_bpb.plan(n_tok, L_eval, w_helper.bos_id, int(ids_list[0])):
            off = 1 if prepend else 0
            s_eff = max(s_prev, lo + 1 - off)
            if s_eff >= hi or not bool(a_mask[s_eff:hi].any()):
                continue
            win_ids_list = ([int(w_helper.bos_id)] + ids_list[lo:hi]) if prepend else ids_list[lo:hi]
            sf = s_eff - lo + off
            sel_mask_np = a_mask[s_eff:hi].copy()
            all_win_plans.append((d_idx, sf, win_ids_list, sel_mask_np))
            has_any = True
        if has_any:
            doc_bytes_np[d_idx] = float(a_bytes)
    return doc_bytes_np, all_win_plans


@torch.no_grad()
def _eval_static_holdout_bits(
    model,
    w_helper,
    my_win_plans: list,
    n_docs: int,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    device: torch.device,
    use_ddp: bool,
) -> torch.Tensor:
    """Evaluates static `model + CopyGate + 4-Stream PPM-D` bits per holdout doc across `world` GPUs."""
    doc_bits = torch.zeros((n_docs,), dtype=torch.float64, device=device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    Wh0 = model.lm_head.weight.detach().float()
    W_dt = None
    for (d_idx, sf, win_ids_list, sel_mask_np) in my_win_plans:
        ids_2d_cpu = torch.tensor([win_ids_list], dtype=torch.long)
        ids_2d = ids_2d_cpu.to(device=device)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        cos_r = rope_cos.index_select(0, pos_r)
        sin_r = rope_sin.index_select(0, pos_r)
        ids_1d = ids_2d.reshape(-1)
        log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
        if w_helper._tc_ext is not None:
            cand_ids_c, cand_feats_w = w_helper._extract_ppm(ids_2d_cpu, ids_2d)
        else:
            cand_ids_c = cand_feats_w = None
        h_static = model.hidden(
            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
            log_pos=log_pos_r, sink_local=sink_r,
            cand_ids=cand_ids_c, cand_feats=cand_feats_w,
        )
        delta_copy = (
            model.copy_gate(h_static, Wh0, cand_ids_c, cand_feats_w)
            if (model.copy_gate is not None and cand_ids_c is not None)
            else None
        )
        T_w = int(ids_1d.shape[0])
        nll_parts = []
        for i in range(sf - 1, T_w - 1, 4096):
            j = min(T_w - 1, i + 4096)
            lg = M._fp32_linear_no_tf32(h_static[i:j], Wh0)
            if delta_copy is not None:
                M._scatter_copy_delta_inplace(lg, cand_ids_c[i:j], delta_copy[i:j], 1.0)
            nll_parts.append(F.cross_entropy(lg, ids_1d[i + 1 : j + 1], reduction="none") / ln2)
        nll_bits = torch.cat(nll_parts, dim=0) if nll_parts else torch.zeros(0, device=device)
        sel_mask = torch.from_numpy(sel_mask_np).to(device=device, dtype=torch.bool)
        doc_bits[d_idx] += float(nll_bits[sel_mask].double().sum().item())
    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
    return doc_bits


def calibrate_post_loop_stack(
    model,
    opt: OZ.ShardedSplitMuonH,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    offs: np.ndarray,
    holdout_set: set,
    holdout_texts: list,
    args,
    m_seed: int,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """8-GPU window-balanced post-loop calibration pipeline:
      Step A: Tail-SWA (`blend=0.70`, `blend=1.00`) vs Final gate on unseen singleton repos.
      Step B: Two-Phase `SessionPointerV2` FIRST on static `(h_static, lg_static)` (8x faster fit + zero pre-pointer TTT bias).
      Step C: Empirical `swiglu_grms` + Post-Pointer Gentle Copy-Residual `SwiGLU_{L-1} + 2TS/3TS` Causal TTT (`xlo..mid`).
      Step D: 2-Fold Cross-Fitted `RenderCopyBonus` (`rendercopy_v2`) with exact sparse partition evaluation.
      Step E: Full-stack `verify_full_stack_causality` (`PPM-D + TTT + PointerV2 + RenderCopyV2`).
    """
    t0 = time.perf_counter()
    model.eval()
    row_nu_final = opt.sync_fp32_to_model()
    head_fisher = build_head_fisher_precond(
        row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
    )
    static_cfg = {
        "name": "static",
        "enabled": False,
        "head_mode": "sph_multits",
        "chunk": int(args.dyn_chunk),
        "eta_mlp": 0.0,
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "conj_mode": "dir",
        "gamma_conj": 0.0,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
        "copy_eval_scale": 1.0,
        "lr_head": 0.0,
    }
    ptr_cfg_out = {"enabled": False, "alpha": 0.0, "temp": 1.0}
    rc_cfg_out = {"enabled": False, "scale": 0.0}
    swiglu_grms = {}
    pointer_out = None
    rc_out = None

    n_docs = len(holdout_texts)
    if n_docs == 0 or (not args.dyn_eval and not args.use_pointer_v2 and not args.use_rendercopy_v2):
        cau_d = verify_full_stack_causality(model, ctok, device, seq_len, static_cfg, head_fisher)
        return head_fisher, static_cfg, swiglu_grms, None, ptr_cfg_out, None, rc_cfg_out, {
            "status": "disabled_or_no_holdout",
            "causal_max_diff": float(cau_d),
            "cal_s": round(time.perf_counter() - t0, 2),
        }

    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    min_doc_toks = max(64, int(args.dyn_chunk))
    doc_bytes_np, all_win_plans = _prepare_holdout_windows(
        w_helper, holdout_texts, seq_len, min_doc_toks, smoke_mode
    )
    doc_bytes = torch.from_numpy(doc_bytes_np).to(device=device, dtype=torch.float64)
    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid == 0 or total_bytes <= 0:
        cau_d = verify_full_stack_causality(model, ctok, device, seq_len, static_cfg, head_fisher)
        return head_fisher, static_cfg, swiglu_grms, None, ptr_cfg_out, None, rc_cfg_out, {
            "status": "zero_arg_bytes",
            "causal_max_diff": float(cau_d),
            "cal_s": round(time.perf_counter() - t0, 2),
        }

    my_win_plans = [all_win_plans[i] for i in range(rank, len(all_win_plans), world)]
    ln2 = math.log(2.0)

    # -------------------- Step A: Tail-SWA vs Final Unseen-Repo Gate --------------------
    t_swa0 = time.perf_counter()
    swa_choice = "final"
    swa_scores = {}
    if opt.swa_n >= 2:
        bits_final = _eval_static_holdout_bits(
            model, w_helper, my_win_plans, n_docs, rope_cos, rope_sin, device, use_ddp
        )
        bpb_final = float(bits_final[valid_d].sum().item() / total_bytes)
        doc_bpb_final = (bits_final[valid_d] / doc_bytes[valid_d]).cpu().numpy()
        swa_scores["final"] = round(bpb_final, 6)
        best_swa_bpb = bpb_final
        for tag_s, bl_s in (("swa_b07", 0.70), ("swa_full", 1.00)):
            if opt.sync_swa_to_model(blend=bl_s, retract_frob=True):
                bits_s = _eval_static_holdout_bits(
                    model, w_helper, my_win_plans, n_docs, rope_cos, rope_sin, device, use_ddp
                )
                bpb_s = float(bits_s[valid_d].sum().item() / total_bytes)
                doc_bpb_s = (bits_s[valid_d] / doc_bytes[valid_d]).cpu().numpy()
                swa_scores[tag_s] = round(bpb_s, 6)
                wins_s = float(np.mean(doc_bpb_s < doc_bpb_final - 1e-6))
                if (bpb_final - bpb_s) >= 0.00010 and wins_s >= 0.54 and bpb_s < best_swa_bpb:
                    best_swa_bpb = bpb_s
                    swa_choice = tag_s
        if swa_choice == "swa_b07":
            opt.sync_swa_to_model(blend=0.70, retract_frob=True)
        elif swa_choice == "swa_full":
            opt.sync_swa_to_model(blend=1.00, retract_frob=True)
        else:
            opt.restore_final_to_model()
    swa_s = round(time.perf_counter() - t_swa0, 2)

    # -------- Precompute Static Holdout Representations (`cached_pre` + `hold_state`) & Empirical `swiglu_grms` --------
    t_pre0 = time.perf_counter()
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    Wh0 = model.lm_head.weight.detach().float()
    W_dt = model.lm_head.weight.detach()
    has_last_mlp = len(model.layers) > 0 and model.layers[-1].use_mlp
    canon_np, _ = M.build_transducer_conjugate_tables(ctok, int(model.c["vocab"]))[:2]
    ptr_keys, ptr_emiss, ptr_sp = PV2.build_pointer_tables(ctok, canon_lut=canon_np)

    cached_pre = []
    hold_post_ttt = []
    bits_static_raw = torch.zeros((n_docs,), dtype=torch.float64, device=device)
    grms_acc = torch.zeros(4, dtype=torch.float64, device=device)

    with torch.no_grad():
        for (d_idx, sf, win_ids_list, sel_mask_np) in my_win_plans:
            ids_2d_cpu = torch.tensor([win_ids_list], dtype=torch.long)
            ids_2d = ids_2d_cpu.to(device=device)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            cos_r = rope_cos.index_select(0, pos_r)
            sin_r = rope_sin.index_select(0, pos_r)
            ids_1d = ids_2d.reshape(-1)
            log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
            if w_helper._tc_ext is not None:
                cand_ids_c, cand_feats_w = w_helper._extract_ppm(ids_2d_cpu, ids_2d)
            else:
                cand_ids_c = cand_feats_w = None

            if has_last_mlp:
                x_mid_w, h_mlp_w = model.hidden(
                    ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                    log_pos=log_pos_r, sink_local=sink_r,
                    cand_ids=cand_ids_c, cand_feats=cand_feats_w,
                    return_pre_last_mlp=True,
                )
                blk_l = model.layers[-1]
                h_static_w, _ = M.last_swiglu_forward_with_cache(
                    x_mid_w, h_mlp_w,
                    blk_l.w_gate.weight.detach().float(),
                    blk_l.w_up.weight.detach().float(),
                    blk_l.w_down.weight.detach().float(),
                    blk_l.post_mlp_layernorm.detach(),
                    model.norm.detach(),
                    float(blk_l.eps),
                )
            else:
                x_mid_w = model.hidden(
                    ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                    log_pos=log_pos_r, sink_local=sink_r,
                    cand_ids=cand_ids_c, cand_feats=cand_feats_w,
                )
                h_mlp_w = None
                h_static_w = x_mid_w

            dc_static = (
                model.copy_gate(h_static_w, Wh0, cand_ids_c, cand_feats_w)
                if (model.copy_gate is not None and cand_ids_c is not None)
                else None
            )
            T_w = int(ids_1d.shape[0])
            nll_chunks = []
            for a_n in range(0, max(0, T_w - 1), 4096):
                b_n = min(T_w - 1, a_n + 4096)
                lg_n = M._fp32_linear_no_tf32(h_static_w[a_n:b_n], Wh0)
                if dc_static is not None:
                    M._scatter_copy_delta_inplace(lg_n, cand_ids_c[a_n:b_n], dc_static[a_n:b_n], 1.0)
                nll_chunks.append(F.cross_entropy(lg_n, ids_1d[a_n + 1 : b_n + 1], reduction="none") / ln2)
            nll_static_vec = torch.cat(nll_chunks, dim=0) if nll_chunks else torch.zeros(0, dtype=torch.float32, device=device)

            pos_call = PV2.call_positions(ids_1d, ptr_sp)
            if pos_call.numel() > 0:
                lg_call_st = M._fp32_linear_no_tf32(h_static_w.index_select(0, pos_call), Wh0)
                if dc_static is not None:
                    M._scatter_copy_delta_inplace(
                        lg_call_st, cand_ids_c.index_select(0, pos_call), dc_static.index_select(0, pos_call), 1.0
                    )
                lg_call_st = lg_call_st.contiguous()
            else:
                lg_call_st = torch.empty((0, Wh0.shape[0]), dtype=torch.float32, device=device)

            w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            sel_mask = torch.from_numpy(sel_mask_np).to(device=device, dtype=torch.bool)
            bits_static_raw[d_idx] += float(nll_static_vec[sf - 1 : T_w - 1][sel_mask].double().sum().item())

            cached_pre.append((
                d_idx, sf, ids_1d, win_ids_list, sel_mask,
                x_mid_w, h_mlp_w, cand_ids_c, cand_feats_w, w_tgt, w_np, reset_np,
            ))
            hold_post_ttt.append({
                "d_idx": d_idx,
                "sf": sf,
                "ids_1d": ids_1d,
                "ids_list": win_ids_list,
                "sel_mask": sel_mask,
                "nll_vec": nll_static_vec,
                "pos_call": pos_call,
                "lg_call": lg_call_st,
                "h_ttt": h_static_w,
            })

            # Accumulate empirical chunk-grad RMS for last-layer SwiGLU (`w_gate, w_up, w_down`)
            if has_last_mlp and ids_1d.shape[0] > 128:
                blk = model.layers[-1]
                Wg0 = blk.w_gate.weight.detach().float()
                Wu0 = blk.w_up.weight.detach().float()
                Wd0 = blk.w_down.weight.detach().float()
                w_post = blk.post_mlp_layernorm.detach()
                w_final = model.norm.detach()
                eps_l = float(blk.eps)
                c_g = max(64, int(args.dyn_chunk))
                sched_g = M._precompute_chunk_sched(w_np, reset_np, int(ids_1d.shape[0]), c_g)
                for a_c, b_c, _, rst_p, _, do_u in sched_g[:8]:
                    if not do_u or b_c >= int(ids_1d.shape[0]):
                        continue
                    m_c = b_c - a_c
                    h_c, cache_c = M.last_swiglu_forward_with_cache(
                        x_mid_w[a_c:b_c], h_mlp_w[a_c:b_c], Wg0, Wu0, Wd0, w_post, w_final, eps_l
                    )
                    lg_c = M._fp32_linear_no_tf32(h_c, Wh0)
                    if model.copy_gate is not None and cand_ids_c is not None:
                        dc_c = model.copy_gate(h_c, Wh0, cand_ids_c[a_c:b_c], cand_feats_w[a_c:b_c])
                        M._scatter_copy_delta_inplace(lg_c, cand_ids_c[a_c:b_c], dc_c, 1.0)
                    dl_c = torch.softmax(lg_c, dim=-1)
                    dl_c.scatter_add_(
                        1, ids_1d[a_c + 1 : b_c + 1, None],
                        torch.full((m_c, 1), -1.0, dtype=torch.float32, device=device),
                    )
                    wc_c = w_tgt[a_c + 1 : b_c + 1]
                    if rst_p > 0:
                        wc_c = wc_c.clone()
                        wc_c[:rst_p] = 0.0
                    dl_c.mul_((wc_c * (1.0 / float(max(1, m_c))))[:, None])
                    dh_c = torch.mm(dl_c.to(h_c.dtype), Wh0.to(h_c.dtype)).float()
                    dWg, dWu, dWd = M.last_swiglu_analytic_grads(
                        dh_c, h_mlp_w[a_c:b_c], Wd0, w_post, w_final, cache_c
                    )
                    grms_acc[0] += dWg.double().square().mean()
                    grms_acc[1] += dWu.double().square().mean()
                    grms_acc[2] += dWd.double().square().mean()
                    grms_acc[3] += 1.0

    if use_ddp:
        dist.all_reduce(bits_static_raw, op=dist.ReduceOp.SUM)
        dist.all_reduce(grms_acc, op=dist.ReduceOp.SUM)
    bpb_static_raw = float(bits_static_raw[valid_d].sum().item() / total_bytes)
    doc_bpb_static_raw = (bits_static_raw[valid_d] / doc_bytes[valid_d]).cpu().numpy()

    n_grms = float(grms_acc[3].item())
    if has_last_mlp and n_grms > 0.0:
        swiglu_grms = {
            "w_gate": float(math.sqrt(max(1e-16, grms_acc[0].item() / n_grms))),
            "w_up": float(math.sqrt(max(1e-16, grms_acc[1].item() / n_grms))),
            "w_down": float(math.sqrt(max(1e-16, grms_acc[2].item() / n_grms))),
        }
    pre_s = round(time.perf_counter() - t_pre0, 2)

    @torch.no_grad()
    def _eval_call_logits(lg_call_per_win: list) -> torch.Tensor:
        d_bits = torch.zeros((n_docs,), dtype=torch.float64, device=device)
        for hw, lg_c in zip(hold_post_ttt, lg_call_per_win):
            T_w = int(hw["ids_1d"].shape[0])
            nll_v = hw["nll_vec"].clone()
            pc = hw["pos_call"]
            if pc.numel() > 0:
                m_lt = pc < (T_w - 1)
                if bool(m_lt.any()):
                    pc_v = pc[m_lt]
                    nll_v[pc_v] = F.cross_entropy(lg_c[m_lt].float(), hw["ids_1d"][pc_v + 1], reduction="none") / ln2
            d_bits[hw["d_idx"]] += float(nll_v[hw["sf"] - 1 : T_w - 1][hw["sel_mask"]].double().sum().item())
        if use_ddp:
            dist.all_reduce(d_bits, op=dist.ReduceOp.SUM)
        return d_bits

    @torch.no_grad()
    def _apply_ptr_rows_from_tensors(
        ptr_mod: PV2.SessionPointerV2,
        ids_1d_w: torch.Tensor,
        h_w: torch.Tensor,
        pc: torch.Tensor,
        lg_base: torch.Tensor,
        alpha: float,
        temp: float,
    ) -> torch.Tensor:
        if ptr_mod is None or alpha <= 0.0 or pc.numel() == 0:
            return lg_base.clone()
        state = ptr_mod.prepare(ids_1d_w, h_w, ptr_sp)
        out_c = torch.empty_like(lg_base)
        inv_temp = 1.0 / max(float(temp), 1e-4)
        use_shrink = alpha < 0.999999
        log_1ma = math.log(max(1e-12, 1.0 - float(alpha))) if use_shrink else 0.0
        log_a = math.log(max(1e-12, float(alpha))) if use_shrink else 0.0
        for a_q in range(0, int(pc.numel()), 256):
            p_sl = pc[a_q : a_q + 256]
            lg_sl = lg_base[a_q : a_q + 256].float()
            lse_sl = torch.logsumexp(lg_sl, dim=-1, keepdim=True)
            lg_in = lg_sl * inv_temp if abs(inv_temp - 1.0) > 1e-6 else lg_sl
            ptr_lp = ptr_mod(ids_1d_w, h_w, p_sl, lg_in, state)
            if use_shrink:
                lm_lp = lg_sl - lse_sl
                ptr_lp = torch.logaddexp(lm_lp + log_1ma, ptr_lp + log_a)
            out_c[a_q : a_q + 256] = ptr_lp + lse_sl
        return out_c

    # -------------------- Step B: Two-Phase `SessionPointerV2` FIRST on Static `(h_static, lg_static)` --------------------
    t_ptr0 = time.perf_counter()
    ptr_scores = {}
    ptr_status = "disabled"
    oof_ptr_mods = None
    if bool(args.use_pointer_v2):
        torch.manual_seed(m_seed + 5151)
        pointer = PV2.SessionPointerV2(int(model.c["hidden"]), ptr_keys, ptr_emiss).to(device)
        ptr_params = list(pointer.parameters())
        ptr_numel = sum(p.numel() for p in ptr_params)
        ptr_gbuf = torch.zeros(ptr_numel, dtype=torch.float32, device=device)

        def _sync_ptr_grads():
            if not use_ddp or world <= 1:
                return
            off_p = 0
            for p in ptr_params:
                nm = p.numel()
                if p.grad is not None:
                    ptr_gbuf[off_p : off_p + nm].copy_(p.grad.reshape(-1))
                else:
                    ptr_gbuf[off_p : off_p + nm].zero_()
                off_p += nm
            dist.all_reduce(ptr_gbuf, op=dist.ReduceOp.AVG)
            off_p = 0
            for p in ptr_params:
                nm = p.numel()
                if p.requires_grad:
                    p.grad = ptr_gbuf[off_p : off_p + nm].view_as(p).clone()
                off_p += nm

        # Phase 1: Pure static fused pass on `192` non-holdout `<tool_call>`-rich 32K windows (logits ONLY at `pc`!)
        n_want_ptr = max(world, 4) if smoke_mode else int(args.ptr_train_docs)
        rng_ptr = np.random.default_rng((m_seed, 7171))
        cand_docs = [d for d in range(len(offs)) if (d not in holdout_set) and (int(offs[d, 1] - offs[d, 0]) >= 192)]
        rng_ptr.shuffle(cand_docs)
        ptr_doc_sel = []
        T_ptr_max = min(int(seq_len), 2048) if smoke_mode else int(seq_len)
        bos_id_int = int(ctok.bos_id)
        call_s_id = int(ptr_sp["call_s"])
        for d_c in cand_docs:
            if len(ptr_doc_sel) >= n_want_ptr:
                break
            d_lo, d_hi = int(offs[d_c, 0]), int(offs[d_c, 1])
            w_lo = max(d_lo, d_hi - (T_ptr_max - 1))
            sl_arr = toks[w_lo:d_hi]
            if call_s_id >= 0 and int(np.sum(sl_arr == call_s_id)) >= 1:
                ptr_doc_sel.append((w_lo, d_hi))

        my_ptr_spans = ptr_doc_sel[rank::world]
        my_ptr_cache = []
        with torch.no_grad():
            for (w_lo, d_hi) in my_ptr_spans:
                raw_sl = [int(x) for x in toks[w_lo:d_hi]]
                if not raw_sl:
                    continue
                if w_helper.bos_id is not None and raw_sl[0] != bos_id_int and len(raw_sl) < T_ptr_max:
                    raw_sl = [bos_id_int] + raw_sl
                ids_2d_cpu = torch.tensor([raw_sl], dtype=torch.long)
                ids_2d = ids_2d_cpu.to(device=device)
                cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                cos_r = rope_cos.index_select(0, pos_r)
                sin_r = rope_sin.index_select(0, pos_r)
                ids_1d = ids_2d.reshape(-1)
                log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
                cand_ids_c, cand_feats_w = (
                    w_helper._extract_ppm(ids_2d_cpu, ids_2d)
                    if w_helper._tc_ext is not None
                    else (None, None)
                )
                h_w = model.hidden(
                    ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(raw_sl)),
                    log_pos=log_pos_r, sink_local=sink_r,
                    cand_ids=cand_ids_c, cand_feats=cand_feats_w,
                )
                T_w = int(ids_1d.shape[0])
                pc = PV2.call_positions(ids_1d, ptr_sp)
                pc = pc[pc < (T_w - 1)]
                if pc.numel() >= 4:
                    h_pc = h_w.index_select(0, pc)
                    lg_pc = M._fp32_linear_no_tf32(h_pc, Wh0)
                    if model.copy_gate is not None and cand_ids_c is not None:
                        c_pc = cand_ids_c.index_select(0, pc)
                        f_pc = cand_feats_w.index_select(0, pc)
                        dc_pc = model.copy_gate(h_pc, Wh0, c_pc, f_pc)
                        M._scatter_copy_delta_inplace(lg_pc, c_pc, dc_pc, 1.0)
                    lm_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
                    my_ptr_cache.append((
                        ids_1d, h_w.detach(), pc, lg_pc.to(lm_dt).contiguous(), ids_1d[pc + 1],
                    ))

        n_p1_steps = 6 if smoke_mode else int(args.ptr_steps)
        ptr_opt = torch.optim.AdamW(ptr_params, lr=float(args.ptr_lr), betas=(0.9, 0.98), weight_decay=1e-2)
        rng_step = np.random.default_rng((m_seed, 8181 + rank))
        pointer.train()
        for s_i in range(n_p1_steps):
            prog = s_i / float(max(1, n_p1_steps))
            lr_p = float(args.ptr_lr) * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for grp in ptr_opt.param_groups:
                grp["lr"] = lr_p
            ptr_opt.zero_grad(set_to_none=True)
            if my_ptr_cache:
                ids_w, h_w, pc_w, lm_w, tgt_w = my_ptr_cache[int(rng_step.integers(len(my_ptr_cache)))]
                st_w = pointer.prepare(ids_w, h_w, ptr_sp)
                if int(pc_w.numel()) > 512:
                    sel_q = torch.from_numpy(
                        rng_step.choice(int(pc_w.numel()), size=512, replace=False)
                    ).to(device=device, dtype=torch.long)
                    p_q, lm_q, t_q = pc_w[sel_q], lm_w[sel_q].float(), tgt_w[sel_q]
                else:
                    p_q, lm_q, t_q = pc_w, lm_w.float(), tgt_w
                nll_p, _ = pointer(ids_w, h_w, p_q, lm_q, st_w, target=t_q)
                loss_p = nll_p.mean()
            else:
                loss_p = sum(p.sum() * 0.0 for p in ptr_params)
            loss_p.backward()
            _sync_ptr_grads()
            torch.nn.utils.clip_grad_norm_(ptr_params, 1.0)
            ptr_opt.step()
        del my_ptr_cache
        pointer.eval()
        phase1_sd = {k: v.detach().clone() for k, v in pointer.state_dict().items()}

        # Phase 2: Evaluate Phase-1 raw + 2-Fold unseen-repo mixer calibration (`mix` + `controls[-1].bias`)
        def _fit_phase2_mixer(fold_filter, n_ft_steps: int):
            pointer.load_state_dict(phase1_sd)
            for p in ptr_params:
                p.requires_grad_(False)
            ft_params = list(pointer.mix.parameters()) + [pointer.controls[-1].bias]
            anchors = [p.detach().clone() for p in ft_params]
            for p in ft_params:
                p.requires_grad_(True)
            ft_opt = torch.optim.AdamW(ft_params, lr=1.5e-3, weight_decay=0.0)
            fold_wins = [
                hw for hw in hold_post_ttt
                if (fold_filter is None or (hw["d_idx"] % 2) == fold_filter) and int(hw["pos_call"].numel()) >= 2
            ]
            for _ in range(n_ft_steps):
                ft_opt.zero_grad(set_to_none=True)
                if fold_wins:
                    loss_acc = 0.0
                    cnt_w = 0
                    for hw in fold_wins:
                        T_w = int(hw["ids_1d"].shape[0])
                        pc = hw["pos_call"]
                        m_lt = pc < (T_w - 1)
                        if not bool(m_lt.any()):
                            continue
                        st_h = pointer.prepare(hw["ids_1d"], hw["h_ttt"], ptr_sp)
                        pc_v = pc[m_lt]
                        lg_v = hw["lg_call"][m_lt].float()
                        tgt_v = hw["ids_1d"][pc_v + 1]
                        nll_h, _ = pointer(hw["ids_1d"], hw["h_ttt"], pc_v, lg_v, st_h, target=tgt_v)
                        loss_acc = loss_acc + nll_h.mean()
                        cnt_w += 1
                    loss_ft = (loss_acc / max(1, cnt_w)) if cnt_w > 0 else sum(p.sum() * 0.0 for p in ft_params)
                else:
                    loss_ft = sum(p.sum() * 0.0 for p in ft_params)
                reg_l2 = sum((p - a).square().sum() for p, a in zip(ft_params, anchors)) * 2e-2
                (loss_ft + reg_l2).backward()
                _sync_ptr_grads()
                torch.nn.utils.clip_grad_norm_(ft_params, 1.0)
                ft_opt.step()
            for p in ptr_params:
                p.requires_grad_(True)
            pointer.eval()

        ptr_cands = [
            ("p1_a075", False, 0.75, 1.00),
            ("p1_a090", False, 0.90, 1.00),
            ("p1_a100", False, 1.00, 1.00),
            ("p1_a100_t106", False, 1.00, 1.06),
            ("p2_a085", True, 0.85, 1.00),
            ("p2_a100", True, 1.00, 1.00),
        ]
        if smoke_mode:
            ptr_cands = [("p1_a085", False, 0.85, 1.00), ("p2_a100", True, 1.00, 1.00)]

        cand_lg_calls = {}
        pointer.load_state_dict(phase1_sd)
        for nm, is_p2, al, tp in ptr_cands:
            if not is_p2:
                cand_lg_calls[nm] = [
                    _apply_ptr_rows_from_tensors(pointer, hw["ids_1d"], hw["h_ttt"], hw["pos_call"], hw["lg_call"], al, tp)
                    for hw in hold_post_ttt
                ]

        # 2-fold out-of-fold predictions & out-of-fold mixer copies for zero-leakage Step C/D calibration
        n_ft = 4 if smoke_mode else 55
        fold_ev_sds = {}
        if any(is_p2 for _, is_p2, _, _ in ptr_cands) and n_valid >= 2:
            oof_calls = {nm: [None] * len(hold_post_ttt) for nm, is_p2, _, _ in ptr_cands if is_p2}
            for f_tr in (0, 1):
                _fit_phase2_mixer(fold_filter=f_tr, n_ft_steps=n_ft)
                f_ev = 1 - f_tr
                fold_ev_sds[f_ev] = {k: v.detach().clone() for k, v in pointer.state_dict().items()}
                for i_hw, hw in enumerate(hold_post_ttt):
                    if (hw["d_idx"] % 2) == f_ev:
                        for nm, is_p2, al, tp in ptr_cands:
                            if is_p2:
                                oof_calls[nm][i_hw] = _apply_ptr_rows_from_tensors(
                                    pointer, hw["ids_1d"], hw["h_ttt"], hw["pos_call"], hw["lg_call"], al, tp
                                )
            for nm, cols in oof_calls.items():
                cand_lg_calls[nm] = [
                    c if c is not None else hw["lg_call"].clone() for c, hw in zip(cols, hold_post_ttt)
                ]

        best_ptr_nm = None
        best_ptr_gain = 0.0
        best_ptr_meta = None
        for nm, is_p2, al, tp in ptr_cands:
            if nm not in cand_lg_calls:
                continue
            d_bits_p = _eval_call_logits(cand_lg_calls[nm])
            bpb_p = float(d_bits_p[valid_d].sum().item() / total_bytes)
            doc_bpb_p = (d_bits_p[valid_d] / doc_bytes[valid_d]).cpu().numpy()
            ptr_scores[nm] = round(bpb_p, 6)
            gain_p = bpb_static_raw - bpb_p
            wins_p = float(np.mean(doc_bpb_p < doc_bpb_static_raw - 1e-6))
            if gain_p >= 0.00025 and wins_p >= 0.58 and gain_p > best_ptr_gain:
                best_ptr_gain = gain_p
                best_ptr_nm = nm
                best_ptr_meta = (is_p2, al, tp, d_bits_p, doc_bpb_p)

        if smoke_mode and bool(args.force_enable_post_smoke) and best_ptr_meta is None and ptr_cands:
            nm0, is_p2_0, al0, tp0 = ptr_cands[0]
            d_bits_0 = _eval_call_logits(cand_lg_calls[nm0])
            best_ptr_nm = nm0
            best_ptr_meta = (is_p2_0, 0.50, tp0, d_bits_0, (d_bits_0[valid_d] / doc_bytes[valid_d]).cpu().numpy())

        if best_ptr_meta is not None:
            is_p2_win, al_win, tp_win, d_bits_win, doc_bpb_win = best_ptr_meta
            if is_p2_win:
                _fit_phase2_mixer(fold_filter=None, n_ft_steps=n_ft)
                if 0 in fold_ev_sds and 1 in fold_ev_sds:
                    m0 = PV2.SessionPointerV2(int(model.c["hidden"]), ptr_keys, ptr_emiss).to(device)
                    m1 = PV2.SessionPointerV2(int(model.c["hidden"]), ptr_keys, ptr_emiss).to(device)
                    m0.load_state_dict(fold_ev_sds[0])
                    m1.load_state_dict(fold_ev_sds[1])
                    m0.eval()
                    m1.eval()
                    oof_ptr_mods = (m0, m1)
                else:
                    oof_ptr_mods = (pointer, pointer)
            else:
                pointer.load_state_dict(phase1_sd)
                oof_ptr_mods = (pointer, pointer)
            pointer_out = pointer
            ptr_cfg_out = {"enabled": True, "alpha": float(al_win), "temp": float(tp_win), "mode": best_ptr_nm}
            ptr_status = f"enabled:{best_ptr_nm}(gain={best_ptr_gain:.5f})"
            oof_lg_win = cand_lg_calls[best_ptr_nm]
            for hw, lg_new in zip(hold_post_ttt, oof_lg_win):
                hw["lg_call"] = lg_new
                T_w = int(hw["ids_1d"].shape[0])
                pc = hw["pos_call"]
                if pc.numel() > 0:
                    m_lt = pc < (T_w - 1)
                    if bool(m_lt.any()):
                        pc_v = pc[m_lt]
                        hw["nll_vec"][pc_v] = F.cross_entropy(
                            lg_new[m_lt].float(), hw["ids_1d"][pc_v + 1], reduction="none"
                        ) / ln2
            bpb_static_ptr = float(d_bits_win[valid_d].sum().item() / total_bytes)
            doc_bpb_static_ptr = doc_bpb_win
        else:
            ptr_status = "kept_disabled"
            bpb_static_ptr = bpb_static_raw
            doc_bpb_static_ptr = doc_bpb_static_raw
        del cand_lg_calls
    else:
        bpb_static_ptr = bpb_static_raw
        doc_bpb_static_ptr = doc_bpb_static_raw
    ptr_s = round(time.perf_counter() - t_ptr0, 2)

    # -------------------- Step C: Post-Pointer Gentle Copy-Residual `SwiGLU_{L-1} + 2TS/3TS` TTT --------------------
    t_ttt0 = time.perf_counter()
    dyn_chosen = dict(static_cfg)
    ttt_scores = {}
    ttt_raw_scores = {}
    ttt_status = "disabled"
    ptr_alpha_cal = float(ptr_cfg_out.get("alpha", 0.0)) if pointer_out is not None else 0.0
    ptr_temp_cal = float(ptr_cfg_out.get("temp", 1.0)) if pointer_out is not None else 1.0

    if bool(args.dyn_eval):
        candidates = [
            static_cfg,
            {"name": "static_copy105", "enabled": False, "head_mode": "sph_multits", "chunk": 256, "eta_mlp": 0.0, "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0, "conj_mode": "dir", "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "copy_eval_scale": 1.05, "lr_head": 0.0},
            {"name": "2ts_256_xlo", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_mlp": 0.0, "eta_ultra": 0.0, "eta_fast": 0.10, "eta_slow": 0.04, "dec_fast": 0.075, "dec_slow": 0.005, "max_rel_tan": 0.24, "conj_mode": "dir", "gamma_conj": 0.08, "gamma_neg": 1.0, "r0_pow": 1.0, "copy_eval_scale": 1.0},
            {"name": "2ts_256_gentle", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_mlp": 0.0, "eta_ultra": 0.0, "eta_fast": 0.22, "eta_slow": 0.09, "dec_fast": 0.075, "dec_slow": 0.005, "max_rel_tan": 0.26, "conj_mode": "dir", "gamma_conj": 0.10, "gamma_neg": 1.0, "r0_pow": 1.0, "copy_eval_scale": 1.0},
            {"name": "3ts_128_conserv_dir", "enabled": True, "head_mode": "sph_multits", "chunk": 128, "eta_mlp": 0.0, "eta_ultra": 0.18, "eta_fast": 0.20, "eta_slow": 0.08, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.26, "conj_mode": "dir", "gamma_conj": 0.10, "gamma_neg": 1.0, "r0_pow": 1.0, "copy_eval_scale": 1.0},
            {"name": "swiglu_only_256_xlo", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_mlp": 0.0005, "decay_mlp": 0.02, "clip_rms": 2.0, "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0, "conj_mode": "dir", "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "copy_eval_scale": 1.0},
            {"name": "swiglu_2ts_256_xlo", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_mlp": 0.00045, "decay_mlp": 0.02, "clip_rms": 2.0, "eta_ultra": 0.0, "eta_fast": 0.09, "eta_slow": 0.04, "dec_fast": 0.075, "dec_slow": 0.005, "max_rel_tan": 0.24, "conj_mode": "dir", "gamma_conj": 0.08, "gamma_neg": 1.0, "r0_pow": 1.0, "copy_eval_scale": 1.0},
            {"name": "swiglu_2ts_256_gentle", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_mlp": 0.0010, "decay_mlp": 0.02, "clip_rms": 2.0, "eta_ultra": 0.0, "eta_fast": 0.18, "eta_slow": 0.07, "dec_fast": 0.075, "dec_slow": 0.005, "max_rel_tan": 0.25, "conj_mode": "dir", "gamma_conj": 0.10, "gamma_neg": 1.0, "r0_pow": 1.0, "copy_eval_scale": 1.0},
            {"name": "swiglu_3ts_256_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_mlp": 0.0014, "decay_mlp": 0.02, "clip_rms": 2.0, "eta_ultra": 0.16, "eta_fast": 0.20, "eta_slow": 0.08, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.26, "conj_mode": "dir", "gamma_conj": 0.12, "gamma_neg": 0.82, "r0_pow": 0.92, "copy_eval_scale": 1.0},
        ]
        if smoke_mode:
            candidates = [candidates[0], candidates[2], candidates[6]]
        n_cand = len(candidates)
        doc_bits_ttt_raw = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
        doc_bits_ttt_ptr = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)

        with torch.no_grad():
            for c_idx, c_cfg in enumerate(candidates):
                conj_lut = w_helper._dir_lut if str(c_cfg.get("conj_mode", "bij")) == "dir" else w_helper._bij_lut
                for i_hw, (d_idx, sf, ids_1d, _, sel_mask, x_mid_w, h_mlp_w, cand_ids_c, cand_feats_w, w_tgt, w_np, reset_np) in enumerate(cached_pre):
                    if has_last_mlp:
                        lg_w, h_w = M.dyn_swiglu_and_3ts_from_pre_mlp(
                            model, Wh0, x_mid_w, h_mlp_w, ids_1d, w_tgt, w_np, reset_np,
                            head_fisher, swiglu_grms, c_cfg,
                            bij_lut=conj_lut, cand_ids=cand_ids_c, cand_feats=cand_feats_w,
                        )
                    else:
                        h_w = x_mid_w
                        dc_w = (
                            model.copy_gate(h_w, Wh0, cand_ids_c, cand_feats_w)
                            if (model.copy_gate is not None and cand_ids_c is not None)
                            else None
                        )
                        lg_w = M.dyn_logits_from_h_static(
                            Wh0, h_w, ids_1d, w_tgt, w_np, reset_np, head_fisher, c_cfg,
                            bij_lut=conj_lut, cand_ids=cand_ids_c, delta_copy=dc_w,
                        )
                    T_w = int(ids_1d.shape[0])
                    nll_raw_vec = F.cross_entropy(lg_w[:-1], ids_1d[1:], reduction="none") / ln2
                    doc_bits_ttt_raw[c_idx, d_idx] += float(nll_raw_vec[sf - 1 : T_w - 1][sel_mask].double().sum().item())

                    if oof_ptr_mods is not None and ptr_alpha_cal > 0.0:
                        pc_w = hold_post_ttt[i_hw]["pos_call"]
                        if pc_w.numel() > 0:
                            ptr_m_ev = oof_ptr_mods[d_idx % 2]
                            lg_pc_in = lg_w.index_select(0, pc_w)
                            lg_pc_out = _apply_ptr_rows_from_tensors(
                                ptr_m_ev, ids_1d, h_w, pc_w, lg_pc_in, ptr_alpha_cal, ptr_temp_cal
                            )
                            m_lt = pc_w < (T_w - 1)
                            if bool(m_lt.any()):
                                pc_v = pc_w[m_lt]
                                nll_raw_vec = nll_raw_vec.clone()
                                nll_raw_vec[pc_v] = F.cross_entropy(
                                    lg_pc_out[m_lt].float(), ids_1d[pc_v + 1], reduction="none"
                                ) / ln2
                    doc_bits_ttt_ptr[c_idx, d_idx] += float(nll_raw_vec[sf - 1 : T_w - 1][sel_mask].double().sum().item())

        if use_ddp:
            dist.all_reduce(doc_bits_ttt_raw, op=dist.ReduceOp.SUM)
            dist.all_reduce(doc_bits_ttt_ptr, op=dist.ReduceOp.SUM)
        cand_bpb_raw = (doc_bits_ttt_raw[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
        cand_bpb_ptr = (doc_bits_ttt_ptr[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
        per_doc_bpb = (doc_bits_ttt_ptr[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
        ttt_raw_scores = {str(c.get("name", i)): round(cand_bpb_raw[i], 6) for i, c in enumerate(candidates)}
        ttt_scores = {str(c.get("name", i)): round(cand_bpb_ptr[i], 6) for i, c in enumerate(candidates)}

        best_idx = 0
        best_gain = 0.0
        for c_idx in range(1, n_cand):
            gain = cand_bpb_ptr[0] - cand_bpb_ptr[c_idx]
            wins = float(np.mean(per_doc_bpb[c_idx] < per_doc_bpb[0] - 1e-6))
            min_g = 0.00020 if bool(candidates[c_idx].get("enabled", False)) else 0.00015
            if gain >= min_g and wins >= 0.58 and gain > best_gain:
                best_idx = c_idx
                best_gain = gain
        if smoke_mode and bool(args.force_enable_post_smoke) and len(candidates) > 1:
            best_idx = len(candidates) - 1
        if best_idx > 0:
            cand_pick = dict(candidates[best_idx])
            for k_lr in ("eta_mlp", "eta_ultra", "eta_fast", "eta_slow", "lr_head"):
                if k_lr in cand_pick and float(cand_pick[k_lr]) > 0.0:
                    cand_pick[k_lr] = round(float(cand_pick[k_lr]) * 0.92, 6)
            cau_t = verify_full_stack_causality(
                model, ctok, device, seq_len, cand_pick, head_fisher,
                swiglu_grms=swiglu_grms, pointer=pointer_out, ptr_cfg=ptr_cfg_out,
            )
            if math.isfinite(cau_t) and cau_t <= 1e-4:
                dyn_chosen = cand_pick
                ttt_status = f"enabled:{dyn_chosen.get('name')}(gain={best_gain:.5f})"
            else:
                ttt_status = f"rejected_causality:{cau_t:.3e}"
        else:
            ttt_status = "kept_static"

        # If an active TTT (or `copy_eval_scale != 1.0`) was accepted, refresh `hold_post_ttt` for Step D RenderCopy!
        if best_idx > 0 and ttt_status.startswith("enabled:"):
            conj_chosen = w_helper._dir_lut if str(dyn_chosen.get("conj_mode", "bij")) == "dir" else w_helper._bij_lut
            bits_post_ttt = torch.zeros((n_docs,), dtype=torch.float64, device=device)
            with torch.no_grad():
                for i_hw, (d_idx, sf, ids_1d, _, sel_mask, x_mid_w, h_mlp_w, cand_ids_c, cand_feats_w, w_tgt, w_np, reset_np) in enumerate(cached_pre):
                    if has_last_mlp:
                        lg_ttt, h_ttt = M.dyn_swiglu_and_3ts_from_pre_mlp(
                            model, Wh0, x_mid_w, h_mlp_w, ids_1d, w_tgt, w_np, reset_np,
                            head_fisher, swiglu_grms, dyn_chosen,
                            bij_lut=conj_chosen, cand_ids=cand_ids_c, cand_feats=cand_feats_w,
                        )
                    else:
                        h_ttt = x_mid_w
                        dc_w = (
                            model.copy_gate(h_ttt, Wh0, cand_ids_c, cand_feats_w)
                            if (model.copy_gate is not None and cand_ids_c is not None)
                            else None
                        )
                        lg_ttt = M.dyn_logits_from_h_static(
                            Wh0, h_ttt, ids_1d, w_tgt, w_np, reset_np, head_fisher, dyn_chosen,
                            bij_lut=conj_chosen, cand_ids=cand_ids_c, delta_copy=dc_w,
                        )
                    T_w = int(ids_1d.shape[0])
                    nll_v = F.cross_entropy(lg_ttt[:-1], ids_1d[1:], reduction="none") / ln2
                    pc_w = hold_post_ttt[i_hw]["pos_call"]
                    if pc_w.numel() > 0:
                        lg_call_new = lg_ttt.index_select(0, pc_w).contiguous()
                        if oof_ptr_mods is not None and ptr_alpha_cal > 0.0:
                            lg_call_new = _apply_ptr_rows_from_tensors(
                                oof_ptr_mods[d_idx % 2], ids_1d, h_ttt, pc_w, lg_call_new, ptr_alpha_cal, ptr_temp_cal
                            )
                        m_lt = pc_w < (T_w - 1)
                        if bool(m_lt.any()):
                            pc_v = pc_w[m_lt]
                            nll_v[pc_v] = F.cross_entropy(
                                lg_call_new[m_lt].float(), ids_1d[pc_v + 1], reduction="none"
                            ) / ln2
                    else:
                        lg_call_new = hold_post_ttt[i_hw]["lg_call"]
                    del lg_ttt
                    hold_post_ttt[i_hw]["nll_vec"] = nll_v
                    hold_post_ttt[i_hw]["lg_call"] = lg_call_new
                    hold_post_ttt[i_hw]["h_ttt"] = h_ttt
                    bits_post_ttt[d_idx] += float(nll_v[sf - 1 : T_w - 1][sel_mask].double().sum().item())
            if use_ddp:
                dist.all_reduce(bits_post_ttt, op=dist.ReduceOp.SUM)
            bpb_post_ptr = float(bits_post_ttt[valid_d].sum().item() / total_bytes)
            doc_bpb_post_ptr = (bits_post_ttt[valid_d] / doc_bytes[valid_d]).cpu().numpy()
        else:
            bpb_post_ptr = bpb_static_ptr
            doc_bpb_post_ptr = doc_bpb_static_ptr
    else:
        bpb_post_ptr = bpb_static_ptr
        doc_bpb_post_ptr = doc_bpb_static_ptr

    del cached_pre
    del oof_ptr_mods
    bpb_post_ttt = bpb_post_ptr
    ttt_s = round(time.perf_counter() - t_ttt0, 2)

    # -------------------- Step D: 2-Fold Cross-Fitted `RenderCopyBonus` (`rendercopy_v2`) --------------------
    t_rc0 = time.perf_counter()
    rc_scores = {}
    rc_status = "disabled"
    if bool(args.use_rendercopy_v2):
        rc_recs = []
        with torch.no_grad():
            for i_hw, hw in enumerate(hold_post_ttt):
                T_w = int(hw["ids_1d"].shape[0])
                pc = hw["pos_call"]
                if pc.numel() == 0:
                    continue
                pos_np, cc_np, ff_np = PV2.rendercopy_candidates(hw["ids_list"], ctok)
                if len(pos_np) == 0:
                    continue
                valid_rc = pos_np < (T_w - 1)
                if not bool(valid_rc.any()):
                    continue
                pos_np = pos_np[valid_rc]
                cc_np = cc_np[valid_rc]
                ff_np = ff_np[valid_rc]
                row_map = torch.full((T_w,), -1, dtype=torch.long, device=device)
                row_map[pc] = torch.arange(int(pc.numel()), dtype=torch.long, device=device)
                z_t = torch.as_tensor(pos_np, dtype=torch.long, device=device)
                r_call = row_map[z_t]
                keep_m = r_call >= 0
                if not bool(keep_m.any()):
                    continue
                z_t = z_t[keep_m]
                r_call = r_call[keep_m]
                c_t = torch.as_tensor(cc_np, dtype=torch.long, device=device)[keep_m]
                f_t = torch.as_tensor(ff_np, dtype=torch.float32, device=device)[keep_m]
                rows_lg = hw["lg_call"].index_select(0, r_call).float()
                f_en, lse_rc, lp_rc = PV2.enrich_rendercopy(rows_lg, c_t, f_t)
                tgt_t = hw["ids_1d"][z_t + 1]
                lp_tgt = rows_lg.gather(1, tgt_t[:, None])[:, 0] - lse_rc[:, 0]
                good_t = f_t[:, :, 0] != 0
                hit_t = good_t & (c_t == tgt_t[:, None])
                has_hit_t = hit_t.any(dim=1)
                rc_recs.append({
                    "i_hw": i_hw,
                    "d_idx": hw["d_idx"],
                    "z_t": z_t,
                    "f_en": f_en,
                    "lp_tgt": lp_tgt,
                    "good": good_t,
                    "hit": hit_t,
                    "has_hit": has_hit_t,
                })

        torch.manual_seed(m_seed + 6161)
        rc_net = PV2.RenderCopyBonus().to(device)
        rc_init_sd = {k: v.detach().clone() for k, v in rc_net.state_dict().items()}
        rc_params = list(rc_net.parameters())
        rc_numel = sum(p.numel() for p in rc_params)
        rc_gbuf = torch.zeros(rc_numel, dtype=torch.float32, device=device)

        def _sync_rc_grads():
            if not use_ddp or world <= 1:
                return
            off_r = 0
            for p in rc_params:
                nm = p.numel()
                if p.grad is not None:
                    rc_gbuf[off_r : off_r + nm].copy_(p.grad.reshape(-1))
                else:
                    rc_gbuf[off_r : off_r + nm].zero_()
                off_r += nm
            dist.all_reduce(rc_gbuf, op=dist.ReduceOp.AVG)
            off_r = 0
            for p in rc_params:
                nm = p.numel()
                p.grad = rc_gbuf[off_r : off_r + nm].view_as(p).clone()
                off_r += nm

        def _rc_exact_nll_nats(net_m: PV2.RenderCopyBonus, rec: dict, scale: float = 1.0) -> torch.Tensor:
            b = net_m(rec["f_en"])
            if abs(float(scale) - 1.0) > 1e-6:
                b = b + math.log(max(float(scale), 1e-8))
            z_rel = 1.0 + torch.where(rec["good"], torch.exp(b), torch.zeros_like(b)).sum(dim=1)
            hit_b = torch.where(rec["hit"], b, torch.full_like(b, -1e9)).max(dim=1).values
            num_lp = torch.where(rec["has_hit"], torch.logaddexp(rec["lp_tgt"], hit_b), rec["lp_tgt"])
            return torch.log(z_rel) - num_lp

        def _fit_rc(fold_filter, n_rc_steps: int):
            rc_net.load_state_dict(rc_init_sd)
            rc_net.train()
            rc_opt = torch.optim.AdamW(rc_params, lr=float(args.rc_lr), weight_decay=1e-2)
            tr_recs = [r for r in rc_recs if (fold_filter is None or (r["d_idx"] % 2) == fold_filter)]
            for _ in range(n_rc_steps):
                rc_opt.zero_grad(set_to_none=True)
                if tr_recs:
                    tot_nll = sum(_rc_exact_nll_nats(rc_net, r, 1.0).sum() for r in tr_recs)
                    tot_cnt = sum(int(r["z_t"].numel()) for r in tr_recs)
                    loss_r = tot_nll / float(max(1, tot_cnt))
                else:
                    loss_r = sum(p.sum() * 0.0 for p in rc_params)
                loss_r.backward()
                _sync_rc_grads()
                torch.nn.utils.clip_grad_norm_(rc_params, 1.0)
                rc_opt.step()
            rc_net.eval()

        n_rc_st = 6 if smoke_mode else int(args.rc_steps)
        if n_valid >= 2:
            rc_scales = (0.70, 1.00)
            d_bits_rc = {sc: torch.zeros((n_docs,), dtype=torch.float64, device=device) for sc in rc_scales}
            rec_by_hw = {r["i_hw"]: r for r in rc_recs}
            oof_nll_rc = {sc: {} for sc in rc_scales}
            for f_tr in (0, 1):
                _fit_rc(fold_filter=f_tr, n_rc_steps=n_rc_st)
                f_ev = 1 - f_tr
                with torch.no_grad():
                    for r in rc_recs:
                        if (r["d_idx"] % 2) == f_ev:
                            for sc in rc_scales:
                                oof_nll_rc[sc][r["i_hw"]] = _rc_exact_nll_nats(rc_net, r, sc) / ln2
            with torch.no_grad():
                for sc in rc_scales:
                    for i_hw, hw in enumerate(hold_post_ttt):
                        T_w = int(hw["ids_1d"].shape[0])
                        nll_v = hw["nll_vec"].clone()
                        if i_hw in oof_nll_rc[sc]:
                            nll_v[rec_by_hw[i_hw]["z_t"]] = oof_nll_rc[sc][i_hw]
                        d_bits_rc[sc][hw["d_idx"]] += float(
                            nll_v[hw["sf"] - 1 : T_w - 1][hw["sel_mask"]].double().sum().item()
                        )
                    if use_ddp:
                        dist.all_reduce(d_bits_rc[sc], op=dist.ReduceOp.SUM)

            best_rc_sc = 0.0
            best_rc_gain = 0.0
            for sc in rc_scales:
                bpb_r = float(d_bits_rc[sc][valid_d].sum().item() / total_bytes)
                doc_bpb_r = (d_bits_rc[sc][valid_d] / doc_bytes[valid_d]).cpu().numpy()
                rc_scores[f"rc_s{int(round(sc*100)):03d}"] = round(bpb_r, 6)
                gain_r = bpb_post_ptr - bpb_r
                wins_r = float(np.mean(doc_bpb_r < doc_bpb_post_ptr - 1e-6))
                if gain_r >= 0.00012 and wins_r >= 0.55 and gain_r > best_rc_gain:
                    best_rc_gain = gain_r
                    best_rc_sc = sc
            if smoke_mode and bool(args.force_enable_post_smoke) and best_rc_sc == 0.0:
                best_rc_sc = 0.70

            if best_rc_sc > 0.0:
                _fit_rc(fold_filter=None, n_rc_steps=n_rc_st)
                rc_out = rc_net
                rc_cfg_out = {"enabled": True, "scale": float(best_rc_sc)}
                rc_status = f"enabled:s{best_rc_sc:.2f}(gain={best_rc_gain:.5f})"
            else:
                rc_status = "kept_disabled"
    rc_s = round(time.perf_counter() - t_rc0, 2)
    del hold_post_ttt

    # -------------------- Step E: Full-Stack Causality Verification & Fallback Guard --------------------
    cau_full = verify_full_stack_causality(
        model, ctok, device, seq_len, dyn_chosen, head_fisher,
        swiglu_grms=swiglu_grms, pointer=pointer_out, ptr_cfg=ptr_cfg_out,
        rc_bonus=rc_out, rc_cfg=rc_cfg_out,
    )
    if not (math.isfinite(cau_full) and cau_full <= 1e-4):
        if rc_out is not None:
            rc_out = None
            rc_cfg_out = {"enabled": False, "scale": 0.0}
            rc_status = f"disabled_causality:{cau_full:.2e}"
            cau_full = verify_full_stack_causality(
                model, ctok, device, seq_len, dyn_chosen, head_fisher,
                swiglu_grms=swiglu_grms, pointer=pointer_out, ptr_cfg=ptr_cfg_out,
            )
        if not (math.isfinite(cau_full) and cau_full <= 1e-4) and pointer_out is not None:
            pointer_out = None
            ptr_cfg_out = {"enabled": False, "alpha": 0.0, "temp": 1.0}
            ptr_status = f"disabled_causality:{cau_full:.2e}"
            cau_full = verify_full_stack_causality(
                model, ctok, device, seq_len, dyn_chosen, head_fisher, swiglu_grms=swiglu_grms,
            )
        if not (math.isfinite(cau_full) and cau_full <= 1e-4):
            dyn_chosen = dict(static_cfg)
            ttt_status = f"disabled_causality:{cau_full:.2e}"
            cau_full = verify_full_stack_causality(model, ctok, device, seq_len, dyn_chosen, head_fisher)

    info = {
        "n_valid_docs": n_valid,
        "total_arg_bytes": int(round(total_bytes)),
        "swa_choice": swa_choice,
        "swa_n": int(opt.swa_n),
        "swa_scores": swa_scores,
        "bpb_static_raw": round(bpb_static_raw, 6),
        "ptr_status": ptr_status,
        "ptr_scores": ptr_scores,
        "bpb_static_ptr": round(bpb_static_ptr, 6),
        "ptr_delta": round(bpb_static_ptr - bpb_static_raw, 6),
        "ttt_status": ttt_status,
        "ttt_raw_scores": ttt_raw_scores,
        "ttt_scores": ttt_scores,
        "bpb_post_ttt": round(bpb_post_ttt, 6),
        "ttt_delta_post_ptr": round(bpb_post_ttt - bpb_static_ptr, 6),
        "rc_status": rc_status,
        "rc_scores": rc_scores,
        "causal_max_diff": float(cau_full),
        "step_s": {"swa": swa_s, "pre": pre_s, "ptr": ptr_s, "ttt": ttt_s, "rc": rc_s},
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return head_fisher, dyn_chosen, swiglu_grms, pointer_out, ptr_cfg_out, rc_out, rc_cfg_out, info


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


def run_pre_cuda_fused_setup(args, rank: int, world: int, t_start_epoch: float):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU before NCCL init."""
    global _FUSED_SETUP_CTX
    train_dir = os.path.join(args.data, "train")
    tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
    src_toks, src_offs = load_source_tokens(train_dir)
    src_dec = SourceDecoder(tok_src_path)
    ready_flag = os.path.join(args.out, "_setup_ready.json")
    err_flag = os.path.join(args.out, "_setup_err.txt")
    use_post_cal = bool(args.dyn_eval or args.use_pointer_v2 or args.use_rendercopy_v2)

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        for fp in (ready_flag, err_flag):
            if os.path.exists(fp):
                try:
                    os.unlink(fp)
                except OSError:
                    pass
        try:
            # 1. Launch `pigz/gzip -dc` streaming metadata scanner IMMEDIATELY in background
            meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)

            # 2. Fit IsoHomoCopyTikTok BPE (`HOMO_V8_SYM_QUOTE_PAT`) across all CPU cores
            t_tok0 = time.perf_counter()
            pre_hold_src = set()
            if use_post_cal and args.dyn_holdout_docs > 0 and len(src_offs) >= 128:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(len(src_offs), size=min(96, len(src_offs) // 8), replace=False)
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

            # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 10-cat pretag + hashes`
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
        except BaseException as exc:
            try:
                with open(err_flag, "w", encoding="utf-8") as f_ef:
                    f_ef.write(f"{time.time()}\t{exc!r}\n")
            except Exception:
                pass
            raise
    else:
        meta_scanner = None
        repo_fb_list = None
        t_wait0 = time.perf_counter()
        ready_info = None
        while time.perf_counter() - t_wait0 < 480.0:
            if os.path.isfile(err_flag):
                try:
                    err_txt = open(err_flag, "r", encoding="utf-8").read().strip()
                    parts_e = err_txt.split("\t", 1)
                    if len(parts_e) == 2 and float(parts_e[0]) >= t_start_epoch - 5.0:
                        raise RuntimeError(f"Rank-0 pre-CUDA setup failed: {parts_e[1]}")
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
        repo_fb_list, meta_scanner, tmp_dir, ready_info, use_post_cal,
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
            repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats, use_post_cal,
        ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        t_tok_fit = float(retok_stats["tok_fit_s"])
        pretag_s = 0.0

        # Initialize CUDA + NCCL AFTER forked CPU workers have cleanly exited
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

        if rank == 0:
            for fn_cl in ("_setup_ready.json", "_setup_err.txt"):
                fp_cl = os.path.join(args.out, fn_cl)
                if os.path.exists(fp_cl):
                    try:
                        os.unlink(fp_cl)
                    except OSError:
                        pass

        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        # 4. Poll fast `pigz/gzip -dc` metadata scan + Within-Repo PPS + Unseen Holdout Split
        if rank == 0:
            shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                prompt_hashes, args.stratify_shards, args.seed + 1000
            )
            raw_meta, meta_s, meta_err = meta_scanner.try_join(max_wait_s=1.0, force_kill=False)
            meta_pending = (meta_err == "running")
            if raw_meta is not None:
                active_meta = _slice_raw_meta(raw_meta)
            else:
                active_meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))

            k_hold = int(args.dyn_holdout_docs) if use_post_cal else 0
            if 0 < args.max_steps <= 16 and use_post_cal:
                k_hold = min(4, max(2, len(offs) // 16))
            holdout_docs = pick_unseen_holdout_docs(offs, active_meta, prompt_hashes, k_hold, args.seed, args.seq_len)
            holdout_set = set(holdout_docs)
            p_inc, repo_ids, sel_stats = compute_selection_plan(
                offs, active_meta, prompt_hashes, holdout_set,
                T=args.seq_len,
                one_win_per_sess=bool(args.one_win_per_sess),
                tier_a_frac=args.tier_a_frac,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
            )
            sel_stats["meta_pending_s1"] = bool(meta_pending)
            plan_pkg = (
                shard_of, n_prompts, eff_shards, holdout_docs, p_inc, repo_ids, sel_stats,
                round(meta_s, 2), meta_err, bool(meta_pending),
            )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        shard_of, n_prompts, eff_shards, holdout_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending = plan_pkg
        holdout_set = set(holdout_docs)

        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)]

        holdout_texts = []
        for d_i in holdout_docs:
            src_i = int(doc_indices[d_i])
            slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
            s_txt, hb, _ = src_dec.decode_body(src_toks, slo, shi)
            holdout_texts.append(("<|begin_of_text|>" + s_txt) if hb else s_txt)

        # 5. Build Native-32K 3-Stage Critical-Batch Schedule (`(16K, 2B, 0.20) -> (32K, B, 0.70) -> (32K, stage3_b_mult*B, 2.0)`)
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        s3_mult = max(1, int(args.stage3_b_mult))
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(256, T_final // 2)
            B1 = B_final * 2
            T2 = T_final
            B2 = B_final
            T3 = T_final
            B3 = B_final * s3_mult
            stages = [
                (T1, B1, float(args.stage1_end)),
                (T2, B2, float(args.stage2_end)),
                (T3, B3, 2.0),
            ]
        else:
            stages = [(T_final, B_final, 2.0)]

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
            cw = min(int(args.ctx_warmup), T_stage // 3)
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=layer_windows,
                bos_align=bool(args.bos_align),
            )

        epoch_cache = {}
        for (T_s, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        # 6. Shared Tokenizer / TransCopy / DenseBF16CE / Schedule LUT Infrastructure across Member(s)
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        use_copy = bool(args.use_copy_lookahead) or bool(args.use_copy_gate)
        tc_meta = TC.TransCopyTokenizerMeta(ctok, ctok.vocab_size, ctok.bos_id, ctok.eos_id) if use_copy else None
        tc_ext = TC.TransCopyGPUExtractor(tc_meta, device, max_tokens=max_local_toks) if use_copy else None

        mcfg = dict(
            M.CONFIG,
            vocab=ctok.vocab_size,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            eot_id=eot_id,
            layers=args.layers,
            hidden=args.hidden,
            heads=args.heads,
            kv_heads=args.kv_heads,
            gate_groups=args.gate_groups,
            head_dim=args.head_dim,
            rope_dim=args.rope_dim,
            use_mlp=bool(args.use_mlp),
            mlp_dim=int(args.mlp_dim),
            bos_align=bool(args.bos_align),
            use_copy_lookahead=bool(args.use_copy_lookahead),
            use_copy_gate=bool(args.use_copy_gate),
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
        )
        _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if args.smem_ce else False

        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()

        rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, args.rope_theta, device)
        use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
        mtp_cap = min(int(args.mtp_cap), max_local_toks)

        # 11-Category LUTs (`0:tool_dead, 1:sys, 2:user, 3:think_dead, 4:reply, 5:tc_shell, 6:args_synth, 7:args_copy, 8:copy_src, 9:think_loop_masked, 10:args_copy_orphan`)
        orphan_s = float(args.orphan_scale) if bool(args.orphan_damp) else 1.0
        w_dead_lut = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, orphan_s],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.0, orphan_s],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, True, True, True, False, True],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]

        base_scale = (512.0 / args.hidden) ** 0.5 * args.lr_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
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

        is_speedrun = os.environ.get("NANOTB_MODE") == "speedrun"
        if not is_speedrun:
            clock.init(args.out)

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()
        t_shared_setup_done = time.perf_counter() - t_wall0

        n_ens = max(1, int(args.ensemble_members))
        ens_subdirs = []
        ens_summaries = []

        for m_idx in range(n_ens):
            m_seed = int(args.seed) + m_idx * 10007
            m_out_dir = args.out if n_ens == 1 else os.path.join(args.out, f"member_{m_idx}")
            if n_ens > 1:
                ens_subdirs.append(f"member_{m_idx}")

            torch.manual_seed(m_seed)
            model = M.MHGAU(mcfg).to(device)
            model.reset_parameters(m_seed)

            opt = OZ.ShardedSplitMuonH(
                model, rank=rank, world=world,
                horizon_b2=bool(args.horizon_b2),
                mom_warm_steps=200,
            )
            if m_idx == 0 and args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()

            if use_mtp:
                mtp_mod = ToolCallMTPAdapter(args.hidden, eps=mcfg["eps"]).to(device)
                mtp_mod.init_weights(m_seed)
                mtp_params = list(mtp_mod.parameters())
                mtp_flat_numel = sum(p.numel() for p in mtp_params)
                mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32, device=device)
                mtp_flat_views = []
                off_m = 0
                for p in mtp_params:
                    nm = p.numel()
                    fv = mtp_flat_buf[off_m : off_m + nm].view_as(p)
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

            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=world
            )
            head_works = []

            def run_step(
                batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
                t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None,
            ):
                ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid, tc_aux = batch_tuple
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
                a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 10)).to(torch.float32) * vf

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

                c_drop = 0.0
                if use_copy and tc_ext is not None and tc_aux is not None:
                    aux_toks_g, aux_segs_g, b_bounds_g = tc_aux
                    bl_cur = int(b_bounds_g.shape[0])
                    ids_2d_g = ids.view(bl_cur, ids.numel() // max(1, bl_cur))
                    cand_ids, cand_feats = tc_ext.extract_from_aux(ids_2d_g, aux_toks_g, aux_segs_g, b_bounds_g)
                    if args.copy_drop_p > 0.0 and t_frac_cur < 0.88:
                        c_drop = float(args.copy_drop_p) * min(1.0, max(0.0, (0.88 - t_frac_cur) / 0.22))
                else:
                    cand_ids = cand_feats = None

                r_drop = 0.0
                if args.resid_drop_p > 0.0 and t_frac_cur < 0.80:
                    r_drop = float(args.resid_drop_p) * min(1.0, max(0.0, (0.80 - t_frac_cur) / 0.16))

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
                        cand_ids=cand_ids, cand_feats=cand_feats,
                        copy_drop_p=c_drop, resid_drop_p=r_drop,
                    )
                else:
                    h = model.hidden(
                        ids, cos, sin, doc_keep, cu, mx,
                        log_pos=log_pos, sink_local=sink_local,
                        cand_ids=cand_ids, cand_feats=cand_feats,
                        copy_drop_p=c_drop, resid_drop_p=r_drop,
                    )
                if do_prof:
                    ev1.record()

                if model.copy_gate is not None and cand_ids is not None:
                    delta_copy = model.copy_gate(h, opt.head_act, cand_ids, cand_feats, copy_drop_p=c_drop)
                else:
                    delta_copy = None

                loss_main = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True,
                    cand_ids, delta_copy,
                )

                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
                    emb_det = model.embed.weight.detach()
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
                        if w_gu_leaf is not None and getattr(blk, "w_gate", None) is not None and getattr(blk, "w_up", None) is not None:
                            w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                        if w_down_leaf is not None and getattr(blk, "w_down", None) is not None:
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
                        f"[prof_cuda_events {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                        f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                        f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                        flush=True,
                    )
                if not use_direct_leaf:
                    opt.sync_fp32_to_model()
                return loss_main, st

            # 7. Fast unclocked kernel/allocator warmup on member 0 (slowrun mode only)
            if (not is_speedrun) and m_idx == 0:
                init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
                for s_i, (T_s, B_s, _) in enumerate(stages):
                    if device.type != "cuda" and s_i > 0:
                        break
                    n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
                    warm_tf = 0.05 if s_i < 2 else 0.80
                    warm_loader = StageLoader(
                        toks, cats_mmap, T_s, B_s, rank, world, m_seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        tc_meta=tc_meta,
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

            orphan_prefix_eff = int(args.orphan_prefix) if bool(args.orphan_damp) else 0
            cur_stage_idx = 0
            cur_T, cur_B, cur_end_frac = stages[0]
            base_bt = float(max(1, stages[1][0] * stages[1][1]) if len(stages) >= 2 else max(1, cur_T * cur_B))
            cur_batch_mult = float(cur_T * cur_B) / base_bt
            start_ep_m = m_idx
            loader = StageLoader(
                toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                tc_meta=tc_meta, start_ep=start_ep_m, start_frac=0.0, orphan_prefix=orphan_prefix_eff,
            )
            first_batch = loader.next(device)

            if rank == 0 and m_idx == 0:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                print(
                    f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                    f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                    f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                    f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={conj_stats} "
                    f"params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) ens={n_ens} "
                    f"FA3=(glob={fa3_glob},win={fa3_win}) triton_trunk={M.TK._HAS_TRITON} copy={use_copy} "
                    f"smem_ce={smem_ok}(chunk={ce_chunk_eff},fp32_mm={ce_ws.use_mm_fp32_out},addmm={ce_ws.use_addmm_fp32_out}) "
                    f"probe10={[int(x) for x in probe_counts.tolist()]} "
                    f"stages={[(t, b, e) for (t, b, e) in stages]} sel={sel_stats}",
                    flush=True,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
            cal_save_reserve_s = 34.0 if use_post_cal else 5.0
            if is_speedrun:
                now_wall = time.perf_counter() - t_wall0
                rem_members = max(1, n_ens - m_idx)
                per_member_wall = (float(args.train_wall_s) - now_wall) / float(rem_members)
                budget_s = max(12.0, per_member_wall - cal_save_reserve_s)
                if rank == 0:
                    ctrl_t[0] = float(budget_s)
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                budget_s = float(ctrl_t.item())
                t_loop0 = time.perf_counter()
                clock_base = 0.0
                if rank == 0:
                    print(
                        f"[speedrun_pace m={m_idx+1}/{n_ens}] wall_now={now_wall:.2f}s target_train_wall_s={args.train_wall_s:.1f}s "
                        f"loop_budget_s={budget_s:.2f}s reserve_s={cal_save_reserve_s:.1f}s",
                        flush=True,
                    )
            else:
                clock_base = float(clock.total())
                rem_members = max(1, n_ens - m_idx)
                budget_s = max(10.0, (float(clock.budget_seconds()) - clock_base) / float(rem_members))
                t_loop0 = time.perf_counter()

            # 8. Zero-Sync Speedrun Loop (or Clocked Loop when `NANOTB_MODE != 'speedrun'`)
            step = 0
            stage_steps = 0
            stage_start_s = 0.0
            total_tokens = 0
            stage_log = []
            elapsed_s = 0.0
            avg_dt = 0.08
            last_sync_step = 0
            last_sync_tot = 0.0
            post_calibrated = False
            head_fisher = None
            dyn_cfg = {"enabled": False, "lr_head": 0.0, "copy_eval_scale": 1.0}
            swiglu_grms = {}
            pointer_mod = None
            ptr_cfg = {"enabled": False, "alpha": 0.0, "temp": 1.0}
            rc_mod = None
            rc_cfg = {"enabled": False, "scale": 0.0}
            post_info = {"status": "disabled" if not use_post_cal else "pending"}
            smoke_mode = 0 < args.max_steps <= 16

            def _read_elapsed_r0() -> float:
                return float(time.perf_counter() - t_loop0) if is_speedrun else float(clock.total() - clock_base)

            while True:
                step += 1
                stage_steps += 1
                total_tokens += cur_B * cur_T
                batch_cur = first_batch if step == 1 else loader.next(device)
                if step == 1:
                    first_batch = None

                if not is_speedrun:
                    clock.start()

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

                prof_tag = f"m={m_idx} stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
                loss, st = run_step(
                    batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                )

                # Accumulate Tail-SWA across final cooldown (`t_frac >= swa_start`) with zero extra communication!
                do_swa = (
                    int(args.swa_every) > 0
                    and (
                        (t_frac_sched >= float(args.swa_start) and (step % int(args.swa_every) == 0))
                        or (smoke_mode and step >= max(1, args.max_steps - 1))
                    )
                )
                if do_swa:
                    opt.accumulate_swa(weight=1.0)

                # In non-speedrun clocked mode, calibrate strictly inside `clock.start()/stop()`!
                should_cal_now = (
                    (not is_speedrun)
                    and use_post_cal
                    and (not post_calibrated)
                    and (
                        (args.max_steps > 0 and step == args.max_steps)
                        or (args.max_steps == 0 and elapsed_s >= max(0.0, budget_s - 30.0))
                    )
                )
                if should_cal_now:
                    (
                        head_fisher, dyn_cfg, swiglu_grms, pointer_mod, ptr_cfg, rc_mod, rc_cfg, post_info
                    ) = calibrate_post_loop_stack(
                        model, opt, ctok, toks, offs, holdout_set, holdout_texts,
                        args, m_seed, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode,
                    )
                    post_calibrated = True

                if is_speedrun:
                    go = True
                else:
                    go = clock.stop()

                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (not go)
                    or should_cal_now
                    or (args.max_steps > 0 and step >= args.max_steps)
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (args.max_steps == 0 and elapsed_s >= max(0.0, budget_s - 32.0))
                )
                if near_boundary:
                    if rank == 0:
                        ctrl_t[0] = _read_elapsed_r0()
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_tot = float(ctrl_t.item())
                    if step > last_sync_step and not should_cal_now:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot
                    if args.max_steps == 0 and elapsed_s >= budget_s:
                        go = False
                else:
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt
                    if args.max_steps == 0 and elapsed_s >= budget_s:
                        if rank == 0:
                            ctrl_t[0] = _read_elapsed_r0()
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t.item())
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        if elapsed_s >= budget_s:
                            go = False

                if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0 = _read_elapsed_r0()
                    stg_dt = max(1e-6, tot_r0 - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    print(
                        f"m={m_idx} step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} swa={opt.swa_n} "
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
                        if rank == 0:
                            ctrl_t[0] = _read_elapsed_r0()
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
                        if meta_pending:
                            upd_pkg = None
                            if rank == 0 and meta_scanner is not None:
                                raw_m2, ms2, merr2 = meta_scanner.try_join(max_wait_s=0.05, force_kill=False)
                                if raw_m2 is not None:
                                    p_inc2, repo_ids2, sel_stats2 = compute_selection_plan(
                                        offs, _slice_raw_meta(raw_m2), prompt_hashes, holdout_set,
                                        T=args.seq_len,
                                        one_win_per_sess=bool(args.one_win_per_sess),
                                        tier_a_frac=args.tier_a_frac,
                                        repo_alpha=args.repo_alpha,
                                        res0_rel=args.res0_rel,
                                        dup_rel=args.dup_rel,
                                    )
                                    upd_pkg = (True, p_inc2, repo_ids2, sel_stats2, round(ms2, 2))
                                elif merr2 != "running":
                                    upd_pkg = (False, None, None, None, round(ms2, 2))
                            if use_ddp:
                                obj_u = [upd_pkg]
                                dist.broadcast_object_list(obj_u, src=0)
                                upd_pkg = obj_u[0]
                            if upd_pkg is not None:
                                meta_pending = False
                                if upd_pkg[0]:
                                    _, p_inc, repo_ids, sel_stats, meta_s = upd_pkg
                                    resampler_box[0] = GoldenEpochResampler(
                                        p_inc, repo_ids, holdout_set, seed=args.seed + 777
                                    )
                                    epoch_cache.clear()
                                    if rank == 0:
                                        print(f"[meta_hotswap] resolved metadata ready in {meta_s:.2f}s -> updated PPS!", flush=True)
                        cur_stage_idx += 1
                        cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_start_s = elapsed_s
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            tc_meta=tc_meta, start_ep=ep_next, start_frac=frac_next, orphan_prefix=orphan_prefix_eff,
                        )
                        if rank == 0:
                            print(
                                f"[m={m_idx} stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                                flush=True,
                            )

            loader.stop()
            loader = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train_done = _read_elapsed_r0() if rank == 0 else elapsed_s

            del ce_ws
            if mtp_ws is not None:
                del mtp_ws
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # 9. Post-Loop Calibration (`Tail-SWA` + `SwiGLU+3TS TTT` + `SessionPointerV2` + `RenderCopyBonus`)
            if not post_calibrated:
                (
                    head_fisher, dyn_cfg, swiglu_grms, pointer_mod, ptr_cfg, rc_mod, rc_cfg, post_info
                ) = calibrate_post_loop_stack(
                    model, opt, ctok, toks, offs, holdout_set, holdout_texts,
                    args, m_seed, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode,
                )
                post_calibrated = True

            if rank == 0:
                os.makedirs(m_out_dir, exist_ok=True)
                ctok.save(os.path.join(m_out_dir, "custom_tok.json"))
                torch.save(model.state_dict(), os.path.join(m_out_dir, "model.pt"))
                torch.save(head_fisher.cpu(), os.path.join(m_out_dir, "head_fisher.pt"))
                if pointer_mod is not None and ptr_cfg.get("enabled", False):
                    torch.save(pointer_mod.state_dict(), os.path.join(m_out_dir, "pointer_v2.pt"))
                if rc_mod is not None and rc_cfg.get("enabled", False):
                    torch.save(rc_mod.state_dict(), os.path.join(m_out_dir, "rendercopy_v2.pt"))
                mean_step_s = t_train_done / max(1, step)
                overall_tok_s = total_tokens / max(1e-6, t_train_done)
                m_summary = {
                    "member": m_idx,
                    "seed": m_seed,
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
                    "post_calibration": post_info,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                }
                ens_summaries.append(m_summary)
                cfg_out = {
                    "model": mcfg,
                    "tokenizer_path": tok_src_path,
                    "dyn_eval": dyn_cfg,
                    "swiglu_grms": swiglu_grms,
                    "pointer_v2": ptr_cfg,
                    "rendercopy_v2": rc_cfg,
                    "train_summary": m_summary,
                }
                with open(os.path.join(m_out_dir, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                print(
                    f"[done m={m_idx+1}/{n_ens}] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                    f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                    f"stages={stage_log} post_cal={post_info}",
                    flush=True,
                )

            if use_ddp:
                dist.barrier()
            del model, opt, pointer_mod, rc_mod
            if mtp_mod is not None:
                del mtp_mod, mtp_opt, mtp_flat_buf
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if rank == 0 and n_ens > 1:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            root_cfg = {
                "ensemble_members": ens_subdirs,
                "tokenizer_path": tok_src_path,
                "shared_setup_s": round(t_shared_setup_done, 2),
                "total_wall_s": round(time.perf_counter() - t_wall0, 2),
                "members": ens_summaries,
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(root_cfg, f, indent=2)
            print(
                f"[ensemble_done] n_members={n_ens} total_wall_s={time.perf_counter()-t_wall0:.2f}s dirs={ens_subdirs}",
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
