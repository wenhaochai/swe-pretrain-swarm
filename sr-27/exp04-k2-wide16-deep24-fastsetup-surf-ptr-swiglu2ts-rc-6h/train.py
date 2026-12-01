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
import multiprocessing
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
import lexical
import model as M
import optim_zero1 as OZ
import pointer as PTR
import rendercopy as RC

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
    ap.add_argument("--lr_mult", type=float, default=0.97)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=4096)
    ap.add_argument("--surface_emb", type=int, default=1)
    ap.add_argument("--use_swiglu_tta", type=int, default=1)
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
    # 3-Stage Native-32K Critical-Batch + SDE Step/Beta2 Scaling + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=-1)
    ap.add_argument("--stage1_end", type=float, default=0.18)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD (pure fraction, zero split-fitted constants)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--use_fast_setup", type=int, default=1)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.88)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.35)
    ap.add_argument("--dup_rel", type=float, default=0.30)
    ap.add_argument("--meta_timeout_s", type=float, default=90.0)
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
    ap.add_argument("--dyn_eval", type=int, default=1)
    ap.add_argument("--dyn_holdout_docs", type=int, default=140)
    ap.add_argument("--dyn_chunk", type=int, default=512)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--use_pointer", type=int, default=1)
    ap.add_argument("--pointer_steps", type=int, default=180)
    ap.add_argument("--use_rendercopy", type=int, default=1)
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_wide_start", type=float, default=0.80)
    ap.add_argument("--swa_start", type=float, default=0.91)
    ap.add_argument("--swa_every", type=int, default=20)
    ap.add_argument("--train_dropout", type=float, default=0.03)
    ap.add_argument("--wd_emb", type=float, default=0.025)
    ap.add_argument("--ensemble_mode", type=int, default=2)
    ap.add_argument("--target_train_wall", type=float, default=20600.0)
    ap.add_argument("--post_reserve_s", type=float, default=110.0)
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
    import shutil as _sh, subprocess as _sp
    for _cmd in ("pigz", "/usr/bin/gzip", "gzip"):
        if _sh.which(_cmd):
            try:
                _p = _sp.Popen([_cmd, "-dc", file_path], stdout=_sp.PIPE, stderr=_sp.DEVNULL)
                try:
                    while True:
                        buf = _p.stdout.read(4194304)
                        if not buf:
                            break
                        yield buf
                finally:
                    _p.stdout.close()
                    _p.wait()
                if _p.returncode == 0:
                    return
            except Exception:
                pass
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


def _extract_repo_name_str(s: str, user_start: int = 0) -> str:
    scan = s[user_start:user_start + 32768] if user_start > 0 else s[:32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    return c.most_common(1)[0][0] if c else ""


def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = M.PAT_TRUE_SYM,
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
            n_always = 0
            while n_always < len(grp) and float(p_inc[grp[n_always]]) >= 0.999:
                always_list.append(grp[n_always])
                n_always += 1
            u0 = float(rng.random())
            if n_always < len(grp):
                r_idxs = np.asarray(grp[n_always:], dtype=np.int64)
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
            idx_rot = (int(epoch) + hv) % n_win
            if n_win >= 3:
                n_evens = (n_win + 1) // 2
                w = (2 * idx_rot) if (idx_rot < n_evens) else (2 * (idx_rot - n_evens) + 1)
            else:
                w = idx_rot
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


def lpt_shard_indices(holdout_texts: list, rank: int, world: int) -> list:
    """Longest-Processing-Time bin-packing of holdout docs across ranks to eliminate straggler imbalance."""
    order = sorted(range(len(holdout_texts)), key=lambda i: len(holdout_texts[i]), reverse=True)
    loads = [0] * max(1, world)
    buckets = [[] for _ in range(max(1, world))]
    for d in order:
        r_min = min(range(len(loads)), key=lambda r: loads[r])
        buckets[r_min].append(d)
        loads[r_min] += len(holdout_texts[d])
    return buckets[rank]


def verify_full_causality(
    model,
    ctok: M.CopyTikTok,
    device: torch.device,
    seq_len: int,
    dyn_cfg: dict,
    head_fisher,
    pointer=None,
    bonus=None,
) -> float:
    """Runs exact prefix-perturbation causality check (`nanotb.bpb.causal_check` logic) with DynEval + SessionPointer
    + RenderCopy ALL active simultaneously, including `<tool_response>`, `<tool_call>`, `<eos>`, and non-chunk-aligned `cut`.
    """
    c_sz = max(64, int(dyn_cfg.get("chunk", 256)))
    T_chk = min(int(seq_len), max(c_sz * 3 + 73, 640))
    if T_chk < 32:
        return 0.0
    w_wrap = M._M(
        model, ctok, device, seq_len,
        dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=pointer, bonus=bonus,
    )
    g = torch.Generator().manual_seed(4242)
    V = int(model.c["vocab"])
    x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    sp = getattr(ctok, "special_tokens", {})
    tr_o = sp.get("<tool_response>", -1)
    tr_c = sp.get("</tool_response>", -1)
    tc_o = sp.get("<tool_call>", -1)
    tc_c = sp.get("</tool_call>", -1)
    eos_id = int(model.c["eos_id"])
    # Exercise RenderCopy span closure + SessionPointer open tool_call + `<eos>` reset before `cut`
    if T_chk >= 160:
        if tr_o >= 0 and tr_c >= 0:
            x[0, 8] = tr_o
            x[0, 40] = tr_c
        if tc_o >= 0:
            x[0, 48] = tc_o
            # Repeat tokens from 12..32 inside tool_call so both SessionPointer & RenderCopy trigger
            x[0, 52:68] = x[0, 12:28]
        if tc_c >= 0:
            x[0, 80] = tc_c
        x[0, T_chk // 3] = eos_id
        if tr_o >= 0 and tr_c >= 0 and (T_chk // 3 + 45) < (T_chk // 2):
            x[0, T_chk // 3 + 5] = tr_o
            x[0, T_chk // 3 + 25] = tr_c
        if tc_o >= 0 and (T_chk // 3 + 35) < (T_chk // 2):
            x[0, T_chk // 3 + 30] = tc_o
    y = x.clone()
    cut = min(T_chk - 4, max(16, T_chk // 2 + 17))
    y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    return float((lx - ly).abs().max().item())


def verify_dyn_causality(model, ctok: M.CopyTikTok, device: torch.device, seq_len: int, dyn_cfg: dict, head_fisher) -> float:
    return verify_full_causality(model, ctok, device, seq_len, dyn_cfg, head_fisher)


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
    """Fast LPT-sharded static `tool_args` BPB evaluation on unseen holdout docs (for Final vs Hyperball-SWA selection)."""
    if not holdout_texts:
        return float("inf")
    w_helper = M._M(model, ctok, device, seq_len)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    W_dt = model.lm_head.weight.detach()
    tot = torch.zeros(2, dtype=torch.float64, device=device)
    my_docs = lpt_shard_indices(holdout_texts, rank, world)
    for d_idx in my_docs:
        text = holdout_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 12:
            text = text[:seq_len * 12]
        ids_list = w_helper.tokenize(text)
        if len(ids_list) < 16:
            continue
        offs_list = w_helper.token_offsets(text)
        a_spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        a_mask = model_output_mask(text, np.asarray(offs_list, dtype=np.int64), a_spans)
        tot[1] += float(a_bytes)
        S = max(1, seq_len // 2)
        lo, prev, n_tok = 0, 0, len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids = ids_list[lo:hi]
            win_mask = a_mask[lo:hi]
            if len(win_ids) > sf and bool(win_mask[sf:].any()):
                ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
                cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                ids_1d = ids_2d.reshape(-1)
                h = model.hidden(
                    ids_1d, rope_cos.index_select(0, pos_r), rope_sin.index_select(0, pos_r),
                    dk_r, cu_r, len(win_ids),
                    log_pos=torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0)),
                    sink_local=(~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r),
                )
                sel_idx = torch.from_numpy(np.flatnonzero(win_mask[sf:len(win_ids)]) + sf).to(device=device, dtype=torch.long)
                w_h = W_dt.to(h.dtype)
                for q0 in range(0, int(sel_idx.numel()), 1024):
                    q_sl = sel_idx[q0:q0 + 1024]
                    lg = (h.index_select(0, q_sl - 1) @ w_h.t()).float()
                    tot[0] += float(F.cross_entropy(lg, ids_1d.index_select(0, q_sl), reduction="sum").item()) / ln2
            if hi == n_tok:
                break
            prev = hi
            lo += S
    if use_ddp:
        dist.all_reduce(tot, op=dist.ReduceOp.SUM)
    return float(tot[0].item() / max(1.0, tot[1].item()))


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
    pointer=None,
    use_swiglu_tta: bool = True,
):
    """LPT-sharded 8-GPU parallel calibration of non-tilted fast (`C=256 / 512`) 2TS/3TS Krause-RMS Spherical DynEval
    AND zero-autograd zero-KV-staleness joint `SwiGLU + 3TS Head` DynEval, composed with `SessionPointer` on unseen repos.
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
        "eta_mlp": 0.0,
        "gamma_conj": 0.0,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
        "lr_head": 0.0,
    }
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return static_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    can_swiglu = bool(use_swiglu_tta) and (len(model.layers) > 0) and (model.layers[-1].mlp_dim > 0)

    # Fast non-tilted C=512 & C=256 candidates: clean 2TS, 3TS+conj, and joint Zero-Staleness SwiGLU+{2TS, 3TS}
    candidates = [
        static_cfg,
        {"name": "2ts_512_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.28, "eta_slow": 0.11, "dec_fast": 0.15, "dec_slow": 0.014, "max_rel_tan": 0.24, "eta_mlp": 0.0, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_512_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.42, "eta_slow": 0.16, "dec_fast": 0.14, "dec_slow": 0.014, "max_rel_tan": 0.30, "eta_mlp": 0.0, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "2ts_256_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.14, "dec_fast": 0.10, "dec_slow": 0.009, "max_rel_tan": 0.30, "eta_mlp": 0.0, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_512_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.24, "eta_fast": 0.38, "eta_slow": 0.16, "dec_ultra": 0.48, "dec_fast": 0.15, "dec_slow": 0.014, "max_rel_tan": 0.32, "eta_mlp": 0.0, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.22, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "eta_mlp": 0.0, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
    ]
    if can_swiglu:
        candidates.extend([
            {"name": "swiglu_2ts_512_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.28, "eta_slow": 0.11, "dec_fast": 0.15, "dec_slow": 0.014, "max_rel_tan": 0.24, "eta_mlp": 0.0045, "dec_mlp": 0.05, "max_rel_mlp": 0.03, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "swiglu_3ts_512_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.16, "eta_fast": 0.26, "eta_slow": 0.11, "dec_ultra": 0.48, "dec_fast": 0.15, "dec_slow": 0.014, "max_rel_tan": 0.24, "eta_mlp": 0.0045, "dec_mlp": 0.05, "max_rel_mlp": 0.03, "gamma_conj": 0.12, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "swiglu_2ts_512_lo", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.42, "eta_slow": 0.16, "dec_fast": 0.14, "dec_slow": 0.014, "max_rel_tan": 0.30, "eta_mlp": 0.008, "dec_mlp": 0.05, "max_rel_mlp": 0.04, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "swiglu_2ts_512_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.42, "eta_slow": 0.16, "dec_fast": 0.14, "dec_slow": 0.014, "max_rel_tan": 0.30, "eta_mlp": 0.016, "dec_mlp": 0.05, "max_rel_mlp": 0.05, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "swiglu_2ts_256_lo", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.14, "dec_fast": 0.10, "dec_slow": 0.009, "max_rel_tan": 0.30, "eta_mlp": 0.007, "dec_mlp": 0.04, "max_rel_mlp": 0.04, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "swiglu_3ts_512_lo", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.24, "eta_fast": 0.38, "eta_slow": 0.16, "dec_ultra": 0.48, "dec_fast": 0.15, "dec_slow": 0.014, "max_rel_tan": 0.32, "eta_mlp": 0.008, "dec_mlp": 0.05, "max_rel_mlp": 0.04, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "swiglu_3ts_256_lo", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.22, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "eta_mlp": 0.007, "dec_mlp": 0.04, "max_rel_mlp": 0.04, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        ])
    if smoke_mode:
        candidates = [candidates[0], candidates[2]] + ([candidates[5], candidates[7]] if can_swiglu else [candidates[1]])

    n_cand = len(candidates)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher, pointer=pointer)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    enter_id = int(w_helper._enter_id)
    leave_id = int(w_helper._leave_id)
    ln2 = math.log(2.0)
    Wh0 = model.lm_head.weight.detach().float()
    min_doc_toks = max(64, min(int(dyn_chunk), 256))

    doc_bits_lm = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bits_ptr = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)

    need_pre_mlp = any(float(c.get("eta_mlp", 0.0)) > 0.0 for c in candidates)
    blk_last = model.layers[-1] if need_pre_mlp else None
    eps_m = float(model.c["eps"])

    my_docs = lpt_shard_indices(holdout_texts, rank, world)
    cached_windows = []
    _prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if device.type == "cuda" else True
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
      with torch.no_grad():
        for d_idx in my_docs:
            text = holdout_texts[d_idx]
            if not text:
                continue
            if smoke_mode and len(text) > seq_len * 12:
                text = text[:seq_len * 12]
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
                    want_mid = pointer is not None
                    h_mid_r = None
                    if need_pre_mlp:
                        if want_mid:
                            x_mid_r, h_mlp_r, h_mid_r = model.hidden(
                                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                                log_pos=log_pos_r, sink_local=sink_r, return_pre_last_mlp=True, return_mid=True,
                            )
                        else:
                            x_mid_r, h_mlp_r = model.hidden(
                                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                                log_pos=log_pos_r, sink_local=sink_r, return_pre_last_mlp=True,
                            )
                        dt_r = x_mid_r.dtype
                        wg0_f = blk_last.w_gate.weight.detach().float()
                        wu0_f = blk_last.w_up.weight.detach().float()
                        wd0_f = blk_last.w_down.weight.detach().float()
                        w_post_r = blk_last.post_mlp_layernorm.detach().float()
                        w_norm_r = model.norm.detach().float()
                        T_w = int(x_mid_r.shape[0])
                        h_static = torch.empty((T_w, int(x_mid_r.shape[1])), dtype=dt_r, device=device)
                        for i0 in range(0, T_w, 4096):
                            xm_i = x_mid_r[i0:i0 + 4096].float()
                            hm_i = h_mlp_r[i0:i0 + 4096].float()
                            act_i = F.silu(F.linear(hm_i, wg0_f)) * F.linear(hm_i, wu0_f)
                            om_i = F.linear(act_i, wd0_f)
                            rp_i = torch.rsqrt(om_i.square().mean(dim=-1, keepdim=True) + float(blk_last.eps))
                            x_i = xm_i + (om_i * rp_i * w_post_r)
                            rn_i = torch.rsqrt(x_i.square().mean(dim=-1, keepdim=True) + eps_m)
                            h_static[i0:i0 + 4096] = (x_i * rn_i * w_norm_r).to(dt_r)
                    else:
                        x_mid_r = h_mlp_r = None
                        if want_mid:
                            h_static, h_mid_r = model.hidden(
                                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                                log_pos=log_pos_r, sink_local=sink_r, return_mid=True,
                            )
                        else:
                            h_static = model.hidden(
                                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                                log_pos=log_pos_r, sink_local=sink_r,
                            )
                    w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
                    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                    sel_mask = torch.from_numpy(win_mask_np[sf:len(win_ids_list)]).to(device=device, dtype=torch.bool)
                    cached_windows.append((d_idx, sf, ids_1d, sel_mask, h_static, h_mid_r, x_mid_r, h_mlp_r, w_tgt, w_np, reset_np))
                if hi == n_tok:
                    break
                prev = hi
                lo += S

        for c_idx, c_cfg in enumerate(candidates):
            use_sw = float(c_cfg.get("eta_mlp", 0.0)) > 0.0
            for (d_idx, sf, ids_1d, sel_mask, h_static, h_mid_r, x_mid_r, h_mlp_r, w_tgt, w_np, reset_np) in cached_windows:
                if use_sw:
                    logits = M.swiglu_3ts_logits_from_pre_mlp(
                        model, x_mid_r, h_mlp_r, ids_1d, w_tgt, w_np, reset_np,
                        head_fisher, c_cfg, bij_lut=w_helper._bij_lut, return_h_static=False,
                    )
                else:
                    logits = M.dyn_logits_from_h_static(
                        Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, c_cfg,
                        bij_lut=w_helper._bij_lut,
                    )
                T_w = ids_1d.shape[0]
                nll_lm = F.cross_entropy(logits[sf - 1:T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                doc_bits_lm[c_idx, d_idx] += float(nll_lm[sel_mask].double().sum().item())
                if pointer is not None:
                    logits_p = pointer.apply_to_logits(
                        ids_1d, h_static, logits, enter_id, leave_id, eot_id_h, eos=eos_id, h_mid=h_mid_r
                    )
                    nll_p = F.cross_entropy(logits_p[sf - 1:T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                    doc_bits_ptr[c_idx, d_idx] += float(nll_p[sel_mask].double().sum().item())
                else:
                    doc_bits_ptr[c_idx, d_idx] += float(nll_lm[sel_mask].double().sum().item())
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = _prev_tf32

    del cached_windows
    if use_ddp:
        dist.all_reduce(doc_bits_lm, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bits_ptr, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)

    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid == 0 or total_bytes <= 0:
        return static_cfg, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    cand_bpb_lm = (doc_bits_lm[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    cand_bpb = (doc_bits_ptr[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    per_doc_bpb = (doc_bits_ptr[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    base_bpb = cand_bpb[0]

    doc_w_np = (doc_bytes[valid_d] / total_bytes).cpu().numpy()
    passing = []
    for c_idx in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_idx]
        diff_d = per_doc_bpb[c_idx] - per_doc_bpb[0]
        act_m = np.abs(diff_d) > 1e-7
        act_w = float(doc_w_np[act_m].sum())
        wins_byte = float(doc_w_np[diff_d < -1e-6].sum()) / act_w if act_w > 1e-9 else 0.0
        n_win_docs = int(np.sum(diff_d < -1e-6))
        min_win_docs = 1 if smoke_mode else min(2, int(np.sum(act_m)))
        if gain >= 0.00018 and wins_byte >= 0.55 and n_win_docs >= min_win_docs:
            passing.append((gain, wins_byte, c_idx))
    passing.sort(key=lambda x: x[0], reverse=True)

    best_idx = 0
    best_gain = 0.0
    best_win_rate = 0.0
    chosen = static_cfg
    cau_diff = 0.0
    status = "kept_static"
    if rank == 0:
        if passing:
            rejected = []
            for gain, wins, c_idx in passing:
                cand_try = dict(candidates[c_idx])
                shrink = 0.94
                for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "eta_mlp", "lr_head"):
                    if k_lr in cand_try and float(cand_try[k_lr]) > 0.0:
                        cand_try[k_lr] = round(float(cand_try[k_lr]) * shrink, 6)
                c_diff = verify_full_causality(model, ctok, device, seq_len, cand_try, head_fisher, pointer=pointer)
                if math.isfinite(c_diff) and c_diff <= 1e-4:
                    best_idx = c_idx
                    best_gain = gain
                    best_win_rate = wins
                    chosen = cand_try
                    cau_diff = c_diff
                    status = f"enabled:{chosen.get('name', best_idx)}"
                    break
                rejected.append(f"{cand_try.get('name', c_idx)}:{c_diff:.2e}")
            if best_idx == 0:
                cau_diff = verify_full_causality(model, ctok, device, seq_len, static_cfg, head_fisher, pointer=pointer)
                status = f"rejected_causality:{','.join(rejected[:3])}"
        else:
            cau_diff = verify_full_causality(model, ctok, device, seq_len, static_cfg, head_fisher, pointer=pointer)
            status = "kept_static"
    if use_ddp:
        dyn_pkg = [chosen, int(best_idx), float(best_gain), float(best_win_rate), float(cau_diff), str(status)]
        dist.broadcast_object_list(dyn_pkg, src=0)
        chosen, best_idx, best_gain, best_win_rate, cau_diff, status = dyn_pkg

    info = {
        "status": status,
        "n_valid_docs": n_valid,
        "total_arg_bytes": int(round(total_bytes)),
        "static_lm_bpb": round(cand_bpb_lm[0], 6),
        "static_ptr_bpb": round(base_bpb, 6),
        "ptr_only_gain_bpb": round(cand_bpb_lm[0] - base_bpb, 6),
        "best_cand_idx": int(best_idx),
        "best_cand_name": str(candidates[best_idx].get("name", best_idx)),
        "best_lm_bpb": round(cand_bpb_lm[best_idx], 6),
        "best_ptr_bpb": round(cand_bpb[best_idx], 6),
        "best_gain_over_static_ptr": round(best_gain, 6),
        "best_win_rate": round(best_win_rate, 3),
        "cand_scores_lm": {str(c.get("name", i)): round(cand_bpb_lm[i], 6) for i, c in enumerate(candidates)},
        "cand_scores_ptr": {str(c.get("name", i)): round(cand_bpb[i], 6) for i, c in enumerate(candidates)},
        "causal_max_diff": float(cau_diff),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return chosen, info


@torch.no_grad()
def optimize_ensemble_weights(
    member_dirs: list,
    ctok: M.CopyTikTok,
    eval_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """LPT-sharded 8-GPU exact calibration of `(weights, member_temps)` on disjoint unseen `hold_val` docs."""
    K_m = len(member_dirs)
    members = [M._load_single(d, device, shared_tok=ctok) for d in member_dirs]
    if K_m == 1 or not eval_texts:
        return [1.0 / max(1, K_m)] * K_m, [1.0] * K_m, {"status": "uniform"}

    tau_vals = [0.96, 1.00, 1.04] if smoke_mode else [0.95, 0.98, 1.00, 1.02, 1.05]
    tau_idx_1 = tau_vals.index(1.00)
    n_tau = len(tau_vals)
    inv_tau_t = torch.tensor([1.0 / t for t in tau_vals], dtype=torch.float32, device=device)

    w_grid = []
    if K_m == 2:
        step_n = 10 if smoke_mode else 40
        for i in range(1, step_n):
            w0 = i / float(step_n)
            w_grid.append([w0, 1.0 - w0])
        w_grid.extend([[1.0, 0.0], [0.0, 1.0]])
        combos = [(wi, t0, t1) for wi in range(len(w_grid)) for t0 in range(n_tau) for t1 in range(n_tau)]
    else:
        for i in range(0, 11):
            for j in range(0, 11 - i):
                k = 10 - i - j
                g = [max(1e-6, i / 10.0), max(1e-6, j / 10.0), max(1e-6, k / 10.0)]
                w_grid.append([x / sum(g) for x in g])
        combos = [(wi,) + (tau_idx_1,) * K_m for wi in range(len(w_grid))]

    n_c = len(combos)
    log_w_c = torch.tensor(
        np.log(np.clip(np.asarray([w_grid[c[0]] for c in combos], dtype=np.float64), 1e-8, 1.0)),
        dtype=torch.float32,
        device=device,
    )
    tau_sel_c = torch.tensor([c[1:] for c in combos], dtype=torch.long, device=device)  # [n_c, K_m]
    grid_bits = torch.zeros(n_c, dtype=torch.float64, device=device)
    mem_bits = torch.zeros(K_m, dtype=torch.float64, device=device)
    tot_bytes = torch.zeros(1, dtype=torch.float64, device=device)
    ln2 = math.log(2.0)

    my_docs = lpt_shard_indices(eval_texts, rank, world)
    for d_idx in my_docs:
        txt = eval_texts[d_idx]
        if not txt:
            continue
        if smoke_mode and len(txt) > seq_len * 12:
            txt = txt[:seq_len * 12]
        ids_list = ctok.encode(txt)
        if len(ids_list) < 16:
            continue
        offs_list = ctok.token_offsets(txt)
        a_spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
        a_bytes = span_bytes(txt, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        a_mask = model_output_mask(txt, np.asarray(offs_list, dtype=np.int64), a_spans)
        tot_bytes[0] += float(a_bytes)
        S = max(1, seq_len // 2)
        lo, prev, n_tok = 0, 0, len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids = ids_list[lo:hi]
            win_mask = a_mask[lo:hi]
            if len(win_ids) > sf and bool(win_mask[sf:].any()):
                ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
                sel_idx = torch.from_numpy(np.flatnonzero(win_mask[sf:len(win_ids)]) + sf).to(device=device, dtype=torch.long)
                tgt = ids_2d[0].index_select(0, sel_idx)
                n_sel = int(sel_idx.numel())
                lp_tgt = torch.empty((K_m, n_tau, n_sel), dtype=torch.float32, device=device)
                for m_i, mem in enumerate(members):
                    lg = mem.logits(ids_2d)[0].index_select(0, sel_idx - 1).float()
                    for t_i in range(n_tau):
                        sc_lg = lg * inv_tau_t[t_i]
                        lse = torch.logsumexp(sc_lg, dim=-1)
                        lp_t = sc_lg.gather(1, tgt[:, None]).squeeze(1) - lse
                        lp_tgt[m_i, t_i] = lp_t
                        if t_i == tau_idx_1:
                            mem_bits[m_i] += float((-lp_t).double().sum().item()) / ln2
                    del lg
                # Vectorized exact log-mixture evaluation over all (w, tau_0, tau_1) combos
                parts = []
                for m_i in range(K_m):
                    parts.append(log_w_c[:, m_i : m_i + 1] + lp_tgt[m_i].index_select(0, tau_sel_c[:, m_i]))
                mix_lp = torch.logsumexp(torch.stack(parts, dim=1), dim=1)
                grid_bits += (-mix_lp).double().sum(dim=1) / ln2
            if hi == n_tok:
                break
            prev = hi
            lo += S

    if use_ddp:
        dist.all_reduce(grid_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(mem_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(tot_bytes, op=dist.ReduceOp.SUM)

    raw_tb = float(tot_bytes[0].item())
    if raw_tb <= 0.0:
        del members
        return [1.0 / max(1, K_m)] * K_m, [1.0] * K_m, {"status": "zero_arg_bytes", "total_arg_bytes": 0}
    tb = raw_tb
    gb = (grid_bits / tb).cpu().tolist()
    mb = (mem_bits / tb).cpu().tolist()
    best_c = int(np.argmin(gb))
    wi_best = combos[best_c][0]
    best_w = [round(float(x), 4) for x in w_grid[wi_best]]
    best_w = [x / sum(best_w) for x in best_w]
    best_temps = [round(float(tau_vals[t_i]), 4) for t_i in combos[best_c][1:]]
    info = {
        "member_bpb": [round(x, 6) for x in mb],
        "ensemble_bpb": round(gb[best_c], 6),
        "gain_vs_best_member": round(min(mb) - gb[best_c], 6),
        "weights": [round(x, 4) for x in best_w],
        "member_temps": best_temps,
        "total_arg_bytes": int(round(tb)),
    }
    del members
    return best_w, best_temps, info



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


def partition_unseen_holdout(offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_total: int, seed: int, seq_len: int):
    """Selects `k_total` unseen singleton-repo docs and partitions them into strictly repo- & prompt-disjoint
    `(hold_fit_docs, hold_val_docs, train_excl_set)` (80% fit / 20% val).
    """
    n = len(offs)
    if k_total <= 0 or n < 8:
        return [], [], set()
    raw_hold = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_total, seed, seq_len)
    if not raw_hold:
        return [], [], set()
    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)
    rng_sp = np.random.default_rng((int(seed), 88881))
    shuf = list(raw_hold)
    rng_sp.shuffle(shuf)
    k_val = max(1, len(shuf) // 5) if len(shuf) >= 5 else max(1, len(shuf) // 2)
    val_docs = sorted(int(x) for x in shuf[:k_val])
    val_repos = {repos[d] for d in val_docs if repos[d]}
    val_phs = {int(prompt_hashes[d]) for d in val_docs}
    fit_docs = sorted(
        int(x) for x in shuf[k_val:]
        if (not repos[int(x)] or repos[int(x)] not in val_repos)
        and (int(prompt_hashes[int(x)]) not in val_phs)
    )
    if not fit_docs:
        fit_docs = list(val_docs)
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


def run_pre_cuda_fused_setup(args, rank: int, world: int, t_start_epoch: float, need_holdout: bool):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU."""
    global _FUSED_SETUP_CTX
    train_dir = os.path.join(args.data, "train")
    tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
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
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)
        t_tok0 = time.perf_counter()
        pre_hold_src = set()
        if need_holdout and args.dyn_holdout_docs > 0 and len(src_offs) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(
                len(src_offs), size=min(max(64, int(args.dyn_holdout_docs) * 2), len(src_offs) // 8), replace=False
            )
            pre_hold_src = set(int(x) for x in cand_pool)
        ctok = fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            pat_str=M.PAT_TRUE_SYM,
            exclude_src_set=pre_hold_src,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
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
    loader = None
    _run_ok = False
    try:
        need_holdout = bool(
            args.dyn_eval or args.use_pointer or args.use_rendercopy or args.use_swa or args.ensemble_mode >= 2
        )
        if bool(args.use_fast_setup):
            (
                tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
                toks, cats_mmap, offs, doc_indices, prompt_hashes_pre, sess_hashes_pre,
                repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
            ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch, need_holdout)
            t_tok_fit = float(retok_stats["tok_fit_s"])
            pretag_s = 0.0
        else:
            prompt_hashes_pre = sess_hashes_pre = repo_fb_list = meta_scanner = None

        if use_ddp:
            _pg_timeout = datetime.timedelta(seconds=1800)
            if torch.cuda.is_available():
                local_rank = int(os.environ["LOCAL_RANK"])
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                dist.init_process_group("nccl", device_id=device, timeout=_pg_timeout)
            else:
                dist.init_process_group("gloo", timeout=_pg_timeout)
                device = torch.device("cpu")
            rank, world = dist.get_rank(), dist.get_world_size()
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if rank == 0 and bool(args.use_fast_setup):
            ready_flag = os.path.join(args.out, "_setup_ready.json")
            if os.path.exists(ready_flag):
                try:
                    os.unlink(ready_flag)
                except OSError:
                    pass

        torch.manual_seed(args.seed)
        try:
            torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        except Exception:
            pass
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        if not bool(args.use_fast_setup):
            train_dir = os.path.join(args.data, "train")
            tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
            src_toks, src_offs = load_source_tokens(train_dir)
            src_dec = SourceDecoder(tok_src_path)
            meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None
            pre_hold_src = set()
            if need_holdout and args.dyn_holdout_docs > 0 and len(src_offs) >= 128:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(
                    len(src_offs), size=min(max(64, int(args.dyn_holdout_docs) * 2), len(src_offs) // 8), replace=False
                )
                pre_hold_src = set(int(x) for x in cand_pool)
            t_tok0 = time.perf_counter()
            if rank == 0:
                os.makedirs(args.out, exist_ok=True)
                ctok = fit_copy_tokenizer(
                    src_toks, src_offs, src_dec,
                    target_vocab=args.target_vocab,
                    fit_docs=args.tok_fit_docs,
                    seed=args.seed,
                    pat_str=M.PAT_TRUE_SYM,
                    exclude_src_set=pre_hold_src,
                    slice_toks=args.tok_fit_slice_toks,
                    max_mb=args.tok_fit_max_mb,
                    tc_frac=args.tok_fit_tc_frac,
                )
                ctok.save(os.path.join(args.out, "custom_tok.json"))
            if use_ddp:
                dist.barrier()
            if rank != 0:
                ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
            t_tok_fit = time.perf_counter() - t_tok0
            toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
                src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
            )
            tagger = ToolArgsTokenTagger(ctok)
            cats_mmap, pretag_s = pretag_corpus_parallel(
                toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
            )

        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join overlapped metadata scan + Within-Repo PPS + Strictly Disjoint (hold_fit, hold_val) Split
        if rank == 0:
            raw_meta, meta_s, meta_err = meta_scanner.join()
            if raw_meta is not None and len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_meta
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            else:
                meta = raw_meta
            if meta is None and repo_fb_list is not None and len(repo_fb_list) == len(offs):
                meta = (np.full(len(offs), -1, dtype=np.int8), list(repo_fb_list), [""] * len(offs))
            elif meta is not None and repo_fb_list is not None and len(repo_fb_list) == len(offs):
                repos_m = [r if r else repo_fb_list[i] for i, r in enumerate(meta[1])]
                meta = (meta[0], repos_m, meta[2])

            if prompt_hashes_pre is not None and sess_hashes_pre is not None:
                prompt_hashes, sess_hashes = prompt_hashes_pre, sess_hashes_pre
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
            else:
                prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                    toks, offs, tagger, args.stratify_shards, args.seed + 1000
                )

            k_hold = int(args.dyn_holdout_docs) if need_holdout else 0
            if 0 < args.max_steps <= 16 and need_holdout:
                k_hold = min(8, max(3, len(offs) // 8))
            hold_fit_docs, hold_val_docs, holdout_set = partition_unseen_holdout(
                offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len
            )
            p_inc, repo_ids, sel_stats = compute_selection_plan(
                offs, meta, prompt_hashes, holdout_set,
                T=args.seq_len,
                one_win_per_sess=bool(args.one_win_per_sess),
                tier_a_frac=args.tier_a_frac,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
            )
            rng_ptr_tr = np.random.default_rng((int(args.seed), 60606))
            seen_cands = [i for i in range(len(offs)) if i not in holdout_set and (int(offs[i, 1]) - int(offs[i, 0])) >= 256]
            n_ptr_tr = min(len(seen_cands), 16 if (0 < args.max_steps <= 16) else 256)
            ptr_train_docs = (
                sorted(int(x) for x in rng_ptr_tr.choice(seen_cands, size=n_ptr_tr, replace=False))
                if n_ptr_tr > 0 else []
            )
            plan_pkg = (
                sess_hashes, shard_of, n_prompts, eff_shards,
                hold_fit_docs, hold_val_docs, sorted(int(x) for x in holdout_set), ptr_train_docs,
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
            hold_fit_docs, hold_val_docs, holdout_excl_list, ptr_train_docs,
            p_inc, repo_ids, sel_stats, meta_s, meta_err,
        ) = plan_pkg
        holdout_set = set(holdout_excl_list)
        holdout_docs = list(hold_fit_docs) + [d for d in hold_val_docs if d not in set(hold_fit_docs)]

        resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)

        hold_fit_texts = []
        hold_val_texts = []
        if need_holdout:
            for d_i in hold_fit_docs:
                src_i = int(doc_indices[d_i])
                slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                hold_fit_texts.append(s_txt)
            for d_i in hold_val_docs:
                src_i = int(doc_indices[d_i])
                slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                hold_val_texts.append(s_txt)
        holdout_texts = hold_fit_texts + hold_val_texts

        # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule + Member Specs
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            if T_final <= 32768:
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
            base_stages = [
                (T1, B1, float(args.stage1_end)),
                (T2, B2, float(args.stage2_end)),
                (T3, B3, 2.0),
            ]
        else:
            base_stages = [(T_final, B_final, 2.0)]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in base_stages)
        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        smoke_mode = 0 < args.max_steps <= 16

        if args.ensemble_mode >= 3:
            if args.layers >= 8:
                member_specs = [
                    {"name": "member_0", "layers": args.layers, "hidden": args.hidden, "mlp_dim": args.mlp_dim,
                     "window_schedule": args.window_schedule, "rope_theta": args.rope_theta,
                     "holo_gammas": holo_gammas, "seed": args.seed},
                    {"name": "member_1", "layers": args.layers + 8, "hidden": args.hidden,
                     "mlp_dim": max(1536, args.mlp_dim // 2),
                     "window_schedule": "512,1024,2048,4096,8192,-1", "rope_theta": args.rope_theta * 0.5,
                     "holo_gammas": (0.30, 0.60, 0.80), "seed": args.seed + 101},
                    {"name": "member_2", "layers": args.layers, "hidden": args.hidden,
                     "mlp_dim": max(1024, (args.mlp_dim * 2) // 3),
                     "window_schedule": "1024,4096,-1,-1", "rope_theta": args.rope_theta * 2.0,
                     "holo_gammas": (0.25, 0.55, 0.85), "seed": args.seed + 202},
                ]
            else:
                member_specs = [
                    {"name": "member_0", "layers": args.layers, "hidden": args.hidden, "mlp_dim": args.mlp_dim,
                     "window_schedule": args.window_schedule, "rope_theta": args.rope_theta,
                     "holo_gammas": holo_gammas, "seed": args.seed},
                    {"name": "member_1", "layers": args.layers, "hidden": args.hidden, "mlp_dim": args.mlp_dim,
                     "window_schedule": "1024,2048,-1", "rope_theta": args.rope_theta * 0.5,
                     "holo_gammas": (0.30, 0.60, 0.80), "seed": args.seed + 101},
                    {"name": "member_2", "layers": args.layers, "hidden": args.hidden, "mlp_dim": args.mlp_dim,
                     "window_schedule": "1024,-1", "rope_theta": args.rope_theta * 2.0,
                     "holo_gammas": (0.25, 0.55, 0.85), "seed": args.seed + 202},
                ]
        elif args.ensemble_mode == 2:
            if args.layers >= 8:
                member_specs = [
                    {"name": "member_0", "layers": args.layers, "hidden": args.hidden, "mlp_dim": args.mlp_dim,
                     "window_schedule": args.window_schedule, "rope_theta": args.rope_theta,
                     "holo_gammas": holo_gammas, "surface_variant": 0, "time_share": 0.475, "seed": args.seed},
                    {"name": "member_1", "layers": args.layers + 8, "hidden": args.hidden,
                     "mlp_dim": max(1536, (args.mlp_dim * 3) // 4),
                     "window_schedule": "768,2048,-1,1536,4096,-1", "rope_theta": args.rope_theta * 0.5,
                     "holo_gammas": (0.25, 0.55, 0.78), "surface_variant": 1, "time_share": 0.525, "seed": args.seed + 101},
                ]
            else:
                member_specs = [
                    {"name": "member_0", "layers": args.layers, "hidden": args.hidden, "mlp_dim": args.mlp_dim,
                     "window_schedule": args.window_schedule, "rope_theta": args.rope_theta,
                     "holo_gammas": holo_gammas, "surface_variant": 0, "time_share": 0.475, "seed": args.seed},
                    {"name": "member_1", "layers": args.layers, "hidden": args.hidden, "mlp_dim": args.mlp_dim,
                     "window_schedule": "1024,2048,-1", "rope_theta": args.rope_theta * 0.5,
                     "holo_gammas": (0.25, 0.55, 0.78), "surface_variant": 1, "time_share": 0.525, "seed": args.seed + 101},
                ]
        else:
            member_specs = [
                {"name": "single", "layers": args.layers, "hidden": args.hidden, "mlp_dim": args.mlp_dim,
                 "window_schedule": args.window_schedule, "rope_theta": args.rope_theta,
                 "holo_gammas": holo_gammas, "seed": args.seed},
            ]

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if args.smem_ce else False
        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        n_members = len(member_specs)

        def train_one_member(m_idx: int, m_spec: dict, member_out_dir: str):
            nonlocal loader
            if hasattr(torch, "_dynamo"):
                try:
                    torch._dynamo.reset()
                    torch._dynamo.config.recompile_limit = 64
                    if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
                        torch._dynamo.config.accumulated_recompile_limit = 256
                except Exception:
                    pass
            m_layers = int(m_spec["layers"])
            m_hidden = int(m_spec["hidden"])
            m_mlp_dim = int(m_spec["mlp_dim"])
            m_win_str = str(m_spec["window_schedule"])
            m_rope_theta = float(m_spec["rope_theta"])
            m_seed = int(m_spec["seed"])
            m_name = str(m_spec["name"])

            torch.manual_seed(m_seed)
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

            m_resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=m_seed + 777)

            def pack_fn(T_stage: int, ep: int):
                cw = min(int(args.ctx_warmup), T_stage // 4)
                return pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, m_resampler, sess_hashes,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=layer_windows,
                )

            # Native-32K step-count & HBM guard (`sr-37/exp03` #1 overall): keep `B = B_final` (`32K x 8` across 8 GPUs)
            # whenever `m_layers >= 16` or `stage3_double_batch == 0` or `est_act_64k_gib > 56.0`, preserving maximum
            # orthogonalized Muon updates during cooldown, `<42 GiB` VRAM, and avoiding a 3rd `torch.compile` shape.
            stages = list(base_stages)
            est_act_kib_per_tok = float(m_layers) * (32.6 + 6.0 + 0.006 * float(m_mlp_dim)) * (float(m_hidden) / 1024.0)
            if len(stages) >= 3 and stages[-1][0] >= 32768 and (stages[-1][1] // max(1, world)) >= 2:
                est_act_64k_gib = est_act_kib_per_tok * float(stages[-1][0] * (stages[-1][1] // max(1, world))) / (1024.0 ** 2)
                keep_b_final = (
                    int(args.stage3_double_batch) == 0
                    or (int(args.stage3_double_batch) < 0 and (m_layers >= 16 or est_act_64k_gib > 56.0))
                )
                if keep_b_final:
                    stages = [(stages[0][0], stages[0][1], stages[0][2]), (T_final, B_final, 2.0)]
            m_max_local_toks = max((B_s // max(1, world)) * T_s for (T_s, B_s, _) in stages)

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
                heads=args.heads,
                kv_heads=args.kv_heads,
                gate_groups=args.gate_groups,
                head_dim=args.head_dim,
                rope_dim=args.rope_dim,
                seq_len=T_final,
                short_window=args.short_window,
                window_pattern=args.window_pattern,
                window_schedule=win_sched,
                rope_theta=m_rope_theta,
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
                holo_gammas=tuple(m_spec.get("holo_gammas", holo_gammas)),
                atom_init=float(args.atom_init),
            )
            model = M.MHGAU(mcfg).to(device)
            model.reset_parameters(m_seed)
            m_surf_var = int(m_spec.get("surface_variant", 0))
            if bool(args.surface_emb):
                s_rows = lexical.surface_rows(
                    ctok.pb, tagger.canon_lut, ctok.special_tokens.values(), variant=m_surf_var
                )
                model.surface_rows = s_rows.to(device)
                if rank == 0:
                    print(
                        f"[lexical {m_name} v={m_surf_var}] grouped row cardinalities={[int(torch.unique(s_rows[:, j]).numel()) for j in range(3)]}",
                        flush=True,
                    )
            _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

            opt = OZ.ShardedSplitMuonH(
                model, rank=rank, world=world,
                horizon_b2=bool(args.horizon_b2),
                mom_warm_steps=200,
                wd_emb=args.wd_emb,
            )
            if args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()
            rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, m_rope_theta, device)

            use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
            mtp_cap = min(int(args.mtp_cap), m_max_local_toks)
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

            orphan_w = float(args.orphan_scale) if bool(args.orphan_damp) else 1.0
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
            w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
            w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w], dtype=torch.float32, device=device)
            mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w], dtype=torch.float32, device=device)
            conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True], dtype=torch.bool, device=device)
            phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
            n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
            conj_stats = tagger.conj_stats
            has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)

            ce_chunk_cap = 8192 if m_layers >= 20 else int(args.ce_chunk)
            ce_chunk_eff = min(ce_chunk_cap, m_max_local_toks)
            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=world
            )
            args_stats_out = [
                torch.zeros((), dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.float32, device=device),
            ]

            base_scale = (512.0 / m_hidden) ** 0.5 * (12.0 / max(12, m_layers)) ** 0.25 * args.lr_mult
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
                if do_prof:
                    ev1.record()

                loss_main = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True,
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
                            None, 0.0, False,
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
                        w_uvqk_leaf.grad = g_uvqk.to(w_uvqk_leaf.dtype)
                        wo_leaf.grad = blk.w_o.weight.grad.to(wo_leaf.dtype)
                        if blk.mlp_dim > 0 and w_gu_leaf is not None:
                            w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0).to(w_gu_leaf.dtype)
                            w_down_leaf.grad = blk.w_down.weight.grad.to(w_down_leaf.dtype)
                    if opt.w_ve_all_leaf is not None:
                        opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0).to(opt.w_ve_all_leaf.dtype)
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
                        f"[prof_cuda_events {m_name} {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                        f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                        f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                        flush=True,
                    )
                if not use_direct_leaf:
                    opt.sync_fp32_to_model()
                return loss_main, st

            # Fast unclocked kernel/allocator warmup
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
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            )
            first_batch = loader.next(device)

            if rank == 0:
                n_params = sum(p.numel() for p in model.parameters())
                n_mtp_p = sum(p.numel() for p in mtp_params)
                print(
                    f"[setup {m_name}] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                    f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                    f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                    f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={conj_stats} "
                    f"L={m_layers} D={m_hidden} mlp={m_mlp_dim} params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"FA3=(glob={fa3_glob},win={fa3_win}) smem_ce={smem_ok} holdout={len(holdout_texts)} "
                    f"stages={[(t, b, e) for (t, b, e) in stages]}",
                    flush=True,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            wall_so_far = time.perf_counter() - t_wall0
            tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(tw_t, src=0)
            wall_so_far = float(tw_t.item())
            n_rem = n_members - m_idx
            eff_target = min(raw_budget_s, float(args.target_train_wall)) if args.target_train_wall > 0.0 else raw_budget_s
            ens_res = 105.0 if n_members > 1 else 0.0
            rem_train = max(30.0 * n_rem, eff_target - wall_so_far - float(args.post_reserve_s) * n_rem - ens_res)
            rem_shares = sum(float(member_specs[j].get("time_share", 1.0)) for j in range(m_idx, n_members))
            my_share = float(m_spec.get("time_share", 1.0))
            budget_s = rem_train * (my_share / max(1e-6, rem_shares))
            clock_base_s = float(clock.total()) if rank == 0 else 0.0
            cb_t = torch.tensor([clock_base_s], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(cb_t, src=0)
            clock_base_s = float(cb_t.item())

            if rank == 0:
                print(
                    f"[clock {m_name}] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                    f"wall_so_far={wall_so_far:.1f}s member_train_budget={budget_s:.1f}s post_reserve={args.post_reserve_s:.1f}s",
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
            swa_acc = None
            swa_n = 0
            swa_wide_acc = None
            swa_wide_n = 0
            swa_wide_every = max(1, int(args.swa_every) * 2)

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
                if t_frac_sched < 0.60:
                    model.train_drop_p = float(args.train_dropout)
                elif t_frac_sched >= 0.85:
                    model.train_drop_p = 0.0
                else:
                    cd_p = (t_frac_sched - 0.60) / 0.25
                    model.train_drop_p = float(args.train_dropout) * (1.0 - cd_p)

                prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
                loss, st = run_step(
                    batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                )

                # Dual-Window Cooldown SWA snapshot accumulation (`wide [0.80, 1.00]` + `tight [0.91, 1.00]`, CPU FP32)
                take_tight = (
                    bool(args.use_swa)
                    and (
                        (smoke_mode and step >= max(1, args.max_steps - 2))
                        or ((not smoke_mode) and t_frac_sched >= float(args.swa_start) and (step % max(1, int(args.swa_every)) == 0))
                    )
                )
                take_wide = (
                    bool(args.use_swa)
                    and (
                        (smoke_mode and step >= max(1, args.max_steps - 3))
                        or ((not smoke_mode) and t_frac_sched >= float(args.swa_wide_start) and (step % swa_wide_every == 0))
                    )
                )
                take_swa = take_tight or take_wide
                if take_swa:
                    opt.sync_fp32_to_model()
                    if rank == 0:
                        if take_tight:
                            if swa_acc is None:
                                swa_acc = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                            else:
                                for k, v in model.state_dict().items():
                                    swa_acc[k].add_(v.detach().float().cpu())
                            swa_n += 1
                        if take_wide:
                            if swa_wide_acc is None:
                                swa_wide_acc = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                            else:
                                for k, v in model.state_dict().items():
                                    swa_wide_acc[k].add_(v.detach().float().cpu())
                            swa_wide_n += 1

                go = clock.stop()

                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (not go)
                    or take_swa
                    or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (args.max_steps == 0 and elapsed_s >= max(0.0, budget_s - 20.0))
                )
                if near_boundary:
                    if rank == 0:
                        ctrl_t[0] = max(0.0, float(clock.total()) - clock_base_s)
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_tot = float(ctrl_t.item())
                    if step > last_sync_step and not take_swa:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot
                else:
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

                if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0 = max(0.0, float(clock.total()) - clock_base_s)
                    stg_dt = max(1e-6, tot_r0 - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    print(
                        f"[{m_name}] step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} swa={swa_n} "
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
                if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                    if args.max_steps == 0 and not near_boundary:
                        if rank == 0:
                            ctrl_t[0] = max(0.0, float(clock.total()) - clock_base_s)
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
                        cur_stage_idx += 1
                        cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_start_s = elapsed_s
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next,
                            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                        )
                        if rank == 0:
                            print(
                                f"[stage-> {m_name} S{cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                                f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                                flush=True,
                            )

            loader.stop()
            loader = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train_done = max(0.0, float(clock.total()) - clock_base_s) if rank == 0 else elapsed_s

            # Final FP32 gather before freeing optimizer/workspaces
            model.train_drop_p = 0.0
            model.eval()
            row_nu_final = opt.sync_fp32_to_model()
            head_fisher = build_head_fisher_precond(
                row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
            )

            del ce_ws, opt
            if mtp_ws is not None:
                del mtp_ws, mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views
            if device.type == "cuda":
                torch.cuda.empty_cache()

            val_holdout_texts = hold_val_texts if hold_val_texts else holdout_texts

            # Fold SurfaceEmbedding FIRST (slice gather is linear!) so embed.weight norm reprojection is exact per-token
            surf_rows_cpu = model.surface_rows.detach().cpu() if model.surface_rows is not None else None
            model.fold_surface_rows()

            def _build_swa_cand_sd(fin_sd_c: dict, avg_acc_c: dict, n_sn: int, alpha: float, reproject: bool):
                out_sd = {}
                denom = float(n_sn + 1)
                for k_p, v_fin in fin_sd_c.items():
                    f_fin = v_fin.float()
                    w_raw = avg_acc_c[k_p]
                    if k_p == "embed.weight" and surf_rows_cpu is not None:
                        ids_all = torch.arange(w_raw.shape[0], dtype=torch.long)
                        w_raw = lexical.embed(ids_all, w_raw, surf_rows_cpu)
                    w_avg = (w_raw + f_fin) / denom
                    w_mix = (1.0 - alpha) * f_fin + alpha * w_avg
                    if reproject and w_mix.ndim == 2 and w_mix.numel() > 0:
                        if k_p in ("embed.weight", "lm_head.weight"):
                            rn_fin = f_fin.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                            rn_mix = w_mix.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                            w_mix = w_mix * (rn_fin / rn_mix)
                        else:
                            fn_fin = float(torch.linalg.matrix_norm(f_fin).item())
                            fn_mix = float(torch.linalg.matrix_norm(w_mix).item())
                            if fn_fin > 1e-8 and fn_mix > 1e-8:
                                w_mix = w_mix * (fn_fin / fn_mix)
                    out_sd[k_p] = w_mix.to(dtype=v_fin.dtype, device=device)
                return out_sd

            # Post-train Stage A: Dual-Window (`wide [0.80,1.0]` vs `tight [0.91,1.0]`) Chord + Fold-First Hyperball SWA
            swa_info = {"enabled": False, "n_snaps_tight": int(swa_n), "n_snaps_wide": int(swa_wide_n)}
            swa_counts_t = torch.tensor([swa_n, swa_wide_n], dtype=torch.long, device=device)
            if use_ddp:
                dist.broadcast(swa_counts_t, src=0)
            swa_n_all = int(swa_counts_t[0].item())
            swa_wide_all = int(swa_counts_t[1].item())
            if bool(args.use_swa) and (swa_n_all >= 1 or swa_wide_all >= 1) and val_holdout_texts:
                t_swa0 = time.perf_counter()
                bpb_final = eval_static_holdout_bpb(
                    model, ctok, val_holdout_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode
                )
                final_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if rank == 0 else None
                cand_specs = []
                if swa_wide_all >= 1:
                    cand_specs.append(("wide_chord", "wide", 1.0, False))
                    if not smoke_mode:
                        cand_specs.append(("wide_hyperball", "wide", 1.0, True))
                if swa_n_all >= 1:
                    cand_specs.append(("tight_hyperball_1.0", "tight", 1.0, True))
                    if not smoke_mode:
                        cand_specs.append(("tight_hyperball_0.6", "tight", 0.60, True))
                        cand_specs.append(("tight_chord", "tight", 1.0, False))

                arm_bpbs = {"final": bpb_final}
                best_spec = None
                best_bpb = bpb_final
                for c_name, c_win, c_alpha, c_reproj in cand_specs:
                    if rank == 0:
                        acc_use = swa_wide_acc if c_win == "wide" else swa_acc
                        n_use = swa_wide_n if c_win == "wide" else swa_n
                        cand_sd = _build_swa_cand_sd(final_sd_cpu, acc_use, n_use, c_alpha, c_reproj)
                        model.load_state_dict(cand_sd)
                        del cand_sd
                    if use_ddp:
                        for p in model.state_dict().values():
                            dist.broadcast(p, src=0)
                    model._ws_dirty = True
                    bpb_c = eval_static_holdout_bpb(
                        model, ctok, val_holdout_texts, T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode
                    )
                    arm_bpbs[c_name] = bpb_c
                    if bpb_c < best_bpb - 1e-5:
                        best_bpb = bpb_c
                        best_spec = (c_name, c_win, c_alpha, c_reproj)

                if best_spec is None:
                    if rank == 0:
                        model.load_state_dict({k: v.to(device=device) for k, v in final_sd_cpu.items()})
                    if use_ddp:
                        for p in model.state_dict().values():
                            dist.broadcast(p, src=0)
                    model._ws_dirty = True
                elif best_spec[0] != cand_specs[-1][0]:
                    if rank == 0:
                        _, b_win, b_alpha, b_reproj = best_spec
                        acc_use = swa_wide_acc if b_win == "wide" else swa_acc
                        n_use = swa_wide_n if b_win == "wide" else swa_n
                        best_sd = _build_swa_cand_sd(final_sd_cpu, acc_use, n_use, b_alpha, b_reproj)
                        model.load_state_dict(best_sd)
                        del best_sd
                    if use_ddp:
                        for p in model.state_dict().values():
                            dist.broadcast(p, src=0)
                    model._ws_dirty = True

                swa_info = {
                    "enabled": best_spec is not None,
                    "best_arm": best_spec[0] if best_spec is not None else "final",
                    "n_snaps_tight": int(swa_n_all + 1) if swa_n_all >= 1 else 0,
                    "n_snaps_wide": int(swa_wide_all + 1) if swa_wide_all >= 1 else 0,
                    "arm_bpbs": {str(k_a): round(v_a, 6) for k_a, v_a in arm_bpbs.items()},
                    "final_bpb": round(bpb_final, 6),
                    "best_bpb": round(best_bpb, 6),
                    "gain_bpb": round(bpb_final - best_bpb, 6),
                    "swa_s": round(time.perf_counter() - t_swa0, 2),
                }
                if rank == 0:
                    print(f"[swa {m_name}] {swa_info}", flush=True)
                del final_sd_cpu
            swa_acc = None
            swa_wide_acc = None

            # Post-train Stage B: Dual-Arm (pure_oos vs T=1.75 warm_oos) Early-Stopped 5-View 10-Order SessionPointer
            pointer = None
            ptr_info = {"enabled": False}
            if bool(args.use_pointer):
                t_ptr0 = time.perf_counter()
                p_steps = min(6, int(args.pointer_steps)) if smoke_mode else int(args.pointer_steps)
                ptr_hold_ordered = list(hold_val_docs) + list(hold_fit_docs)
                pointer, ptr_info = PTR.fit_session_pointer(
                    model, ctok, toks, cats_mmap, offs, tagger,
                    rank=rank, world=world, seed=m_seed, holdout=ptr_hold_ordered,
                    out_dir=member_out_dir, n_steps=p_steps,
                    train_docs=ptr_train_docs,
                    n_val_override=len(hold_val_docs),
                )
                ptr_info["enabled"] = pointer is not None
                ptr_info["fit_s"] = round(time.perf_counter() - t_ptr0, 2)

            # Post-train Stage C: Joint Non-Tilted 2TS/3TS + Zero-Staleness SwiGLU DynEval + SessionPointer Calibration
            dyn_cfg = {"enabled": False, "lr_head": 0.0}
            dyn_info = {"status": "disabled"}
            if bool(args.dyn_eval) and val_holdout_texts:
                dyn_cfg, dyn_info = calibrate_dynamic_eval(
                    model, ctok, head_fisher, val_holdout_texts,
                    seq_len=T_final, dyn_chunk=args.dyn_chunk,
                    device=device, rank=rank, world=world, use_ddp=use_ddp,
                    smoke_mode=smoke_mode, pointer=pointer,
                    use_swiglu_tta=bool(args.use_swiglu_tta),
                )
                # Gate SessionPointer cleanly if it failed to improve disjoint unseen holdout BPB!
                dis_ptr = int(pointer is not None and dyn_info.get("ptr_only_gain_bpb", 0.0) <= 0.0 and (not smoke_mode))
                if use_ddp:
                    dp_t = torch.tensor([dis_ptr], dtype=torch.long, device=device)
                    dist.broadcast(dp_t, src=0)
                    dis_ptr = int(dp_t.item())
                if dis_ptr:
                    if rank == 0:
                        print(f"[pointer {m_name}] disabled due to non-positive holdout gain ({dyn_info.get('ptr_only_gain_bpb')})", flush=True)
                        ptr_f = os.path.join(member_out_dir, "pointer.pt")
                        if os.path.isfile(ptr_f):
                            os.remove(ptr_f)
                    pointer = None
                    ptr_info["enabled"] = False
                    dyn_cfg, dyn_info = calibrate_dynamic_eval(
                        model, ctok, head_fisher, val_holdout_texts,
                        seq_len=T_final, dyn_chunk=args.dyn_chunk,
                        device=device, rank=rank, world=world, use_ddp=use_ddp,
                        smoke_mode=smoke_mode, pointer=None,
                        use_swiglu_tta=bool(args.use_swiglu_tta),
                    )

            # Post-train Stage D: Fit RenderCopy Bonus (per-member only in single-model mode; ensemble fits ONCE post-mix)
            bonus_sd = None
            rc_info = {"enabled": False, "deferred_to_ensemble": (n_members > 1)}
            if (n_members == 1) and bool(args.use_rendercopy) and holdout_texts:
                t_rc0 = time.perf_counter()
                wrap_cur = M._M(
                    model, ctok, device, T_final,
                    dyn_cfg=dyn_cfg, head_fisher=head_fisher, pointer=pointer,
                )
                bonus_sd, rc_info = RC.fit_rendercopy_bonus(
                    wrap_cur, ctok, hold_fit_texts if hold_fit_texts else holdout_texts, T_final,
                    device=device, rank=rank, world=world, use_ddp=use_ddp,
                    eos_id=ctok.eos_id, smoke_mode=smoke_mode,
                    val_texts=hold_val_texts if hold_val_texts else None,
                )
                rc_info["fit_s"] = round(time.perf_counter() - t_rc0, 2)
                if bonus_sd is not None:
                    b_mod = RC.Bonus().to(device)
                    b_mod.load_state_dict({k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in bonus_sd.items()})
                    b_mod.eval()
                    cau_full = verify_full_causality(
                        model, ctok, device, T_final, dyn_cfg, head_fisher, pointer=pointer, bonus=b_mod
                    )
                    rc_info["causal_max_diff"] = float(cau_full)
                    if not (math.isfinite(cau_full) and cau_full <= 1e-4):
                        bonus_sd = None
                        rc_info["enabled"] = False
                        rc_info["rejected"] = f"causality:{cau_full:.3e}"

            # Final end-to-end causality check with exact saved config
            b_final = None
            if bonus_sd is not None:
                b_final = RC.Bonus().to(device)
                b_final.load_state_dict({k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in bonus_sd.items()})
                b_final.eval()
            full_cau = verify_full_causality(
                model, ctok, device, T_final, dyn_cfg, head_fisher, pointer=pointer, bonus=b_final
            )

            if rank == 0:
                os.makedirs(member_out_dir, exist_ok=True)
                ctok.save(os.path.join(member_out_dir, "custom_tok.json"))
                torch.save(model.state_dict(), os.path.join(member_out_dir, "model.pt"))
                torch.save(head_fisher.cpu(), os.path.join(member_out_dir, "head_fisher.pt"))
                mean_step_s = t_train_done / max(1, step)
                overall_tok_s = total_tokens / max(1e-6, t_train_done)
                cfg_out = {
                    "model": mcfg,
                    "tokenizer_path": tok_src_path,
                    "dyn_eval": dyn_cfg,
                    "rendercopy_bonus": bonus_sd,
                    "train_summary": {
                        "member": m_name,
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
                        "pointer": ptr_info,
                        "dyn_calibration": dyn_info,
                        "rendercopy": rc_info,
                        "full_causal_max_diff": float(full_cau),
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                    },
                }
                with open(os.path.join(member_out_dir, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                print(
                    f"[done {m_name}] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                    f"tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                    f"swa={swa_info} ptr={ptr_info} dyn={dyn_info} rc={rc_info} full_cau={full_cau:.2e}",
                    flush=True,
                )

            del model, head_fisher, pointer, b_final
            try:
                torch._dynamo.reset()
            except Exception:
                pass
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if use_ddp:
                dist.barrier()

        if n_members == 1:
            train_one_member(0, member_specs[0], args.out)
        else:
            member_dirs = []
            member_names = []
            for m_idx, m_spec in enumerate(member_specs):
                m_sub = str(m_spec["name"])
                m_dir = os.path.join(args.out, m_sub)
                train_one_member(m_idx, m_spec, m_dir)
                member_dirs.append(m_dir)
                member_names.append(m_sub)
            val_ens_texts = hold_val_texts if hold_val_texts else holdout_texts
            weights, member_temps, ens_info = optimize_ensemble_weights(
                member_dirs, ctok, val_ens_texts, T_final,
                device=device, rank=rank, world=world, use_ddp=use_ddp, smoke_mode=smoke_mode,
            )
            ens_bonus_sd = None
            ens_rc_info = {"enabled": False}
            if bool(args.use_rendercopy) and holdout_texts:
                t_rc0 = time.perf_counter()
                ens_members = [M._load_single(d, device, shared_tok=ctok) for d in member_dirs]
                ens_wrap = M._EnsembleM(
                    ens_members, weights, ctok, device, T_final, member_temps=member_temps, post_temp=1.0
                )
                ens_bonus_sd, ens_rc_info = RC.fit_rendercopy_bonus(
                    ens_wrap, ctok, hold_fit_texts if hold_fit_texts else holdout_texts, T_final,
                    device=device, rank=rank, world=world, use_ddp=use_ddp,
                    eos_id=ctok.eos_id, smoke_mode=smoke_mode,
                    val_texts=hold_val_texts if hold_val_texts else None,
                )
                ens_rc_info["fit_s"] = round(time.perf_counter() - t_rc0, 2)
                if ens_bonus_sd is not None:
                    b_ens = RC.Bonus().to(device)
                    b_ens.load_state_dict({k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in ens_bonus_sd.items()})
                    b_ens.eval()
                    ens_wrap.bonus = b_ens
                    # Strict end-to-end ensemble causality check (with tool_response + tool_call + <eos>)
                    T_chk = min(int(T_final), 640)
                    g_c = torch.Generator().manual_seed(4242)
                    V_c = int(ctok.vocab_size)
                    x_c = torch.randint(0, max(2, V_c - 16), (1, T_chk), generator=g_c, dtype=torch.long)
                    sp_c = getattr(ctok, "special_tokens", {})
                    if T_chk >= 160:
                        if sp_c.get("<tool_response>", -1) >= 0 and sp_c.get("</tool_response>", -1) >= 0:
                            x_c[0, 8] = sp_c["<tool_response>"]
                            x_c[0, 40] = sp_c["</tool_response>"]
                        if sp_c.get("<tool_call>", -1) >= 0:
                            x_c[0, 48] = sp_c["<tool_call>"]
                            x_c[0, 52:68] = x_c[0, 12:28]
                        if sp_c.get("</tool_call>", -1) >= 0:
                            x_c[0, 80] = sp_c["</tool_call>"]
                        x_c[0, T_chk // 3] = int(ctok.eos_id)
                    y_c = x_c.clone()
                    cut_c = min(T_chk - 4, max(16, T_chk // 2 + 17))
                    y_c[:, cut_c:] = torch.randint(0, max(2, V_c - 16), (1, T_chk - cut_c), generator=g_c, dtype=torch.long)
                    cau_ens = float((ens_wrap.logits(x_c)[:, :cut_c] - ens_wrap.logits(y_c)[:, :cut_c]).abs().max().item())
                    ens_rc_info["causal_max_diff"] = cau_ens
                    if not (math.isfinite(cau_ens) and cau_ens <= 1e-4):
                        ens_bonus_sd = None
                        ens_rc_info["enabled"] = False
                        ens_rc_info["rejected"] = f"causality:{cau_ens:.3e}"
                del ens_members, ens_wrap
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if rank == 0:
                ctok.save(os.path.join(args.out, "custom_tok.json"))
                ecfg = {
                    "members": member_names,
                    "weights": weights,
                    "member_temps": member_temps,
                    "post_temp": 1.0,
                    "ensemble_info": ens_info,
                    "rendercopy_bonus": ens_bonus_sd,
                    "rendercopy": ens_rc_info,
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                }
                with open(os.path.join(args.out, "ensemble_cfg.json"), "w", encoding="utf-8") as f:
                    json.dump(ecfg, f, indent=2)
                print(f"[ensemble done] {ecfg}", flush=True)
        _run_ok = True
    finally:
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
