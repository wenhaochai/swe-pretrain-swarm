"""Orthogonal Dual-Trunk AttnRes-DeltaCopy + MultiScale-GAU Ensemble + SurfaceEmb + OOF DualPointer5V + RenderCopyV2 + 3TS DynEval
(`sr-02/exp02-ortho-deltacopy-ensemble-ptr-32k`):
- Member 0 (`AttnRes-DeltaCopy-16L`, ~269M): `4 x [Local Copy-GAU(1024), Holo Copy-GAU(2048), NegEig-GDN + SiTU-GLU(3072), Global-32K Copy-GAU(-1) + SiTU-GLU(3072)]`
- Member 1 (`AttnRes-MultiScale-Hybrid-16L`, ~277M): `4 x [Local Copy-GAU(1024), Holo Copy-GAU(2048), Medium-Holo Copy-GAU(4096) + SwiGLU(3072), Global-32K Copy-GAU(-1) + SwiGLU(3072)]`
- Compile-away 4-channel `SurfaceEmbedding`, Hyperball-Retracted FP32 Cooldown SWA, 2-Stage Wolpert OOF `DualSessionPointer5V`,
  `<eos>`-Safe `RenderCopyV2`, and LPT-Calibrated Post-Pointer Triton-Fused 3TS Krause-RMS Spherical `DynEval`.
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

if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
    torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config, "recompile_limit", 8)))

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
import fit_pointer as FP
import lexical as LX
import model as M
import optim_zero1 as OZ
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
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="512,1536,4096,-1")
    ap.add_argument("--m1_window_schedule", type=str, default="1024,2048,8192,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--m1_rope_theta", type=float, default=500000.0)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--m1_layers", type=int, default=24)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--d_ff", type=int, default=3072)
    ap.add_argument("--m1_d_ff", type=int, default=2048)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--res_block", type=int, default=2)
    ap.add_argument("--use_attn_res", type=int, default=0)
    ap.add_argument("--bos_align", type=int, default=1)
    ap.add_argument("--unet_skips", type=int, default=1)
    ap.add_argument("--global_shift_nope", type=int, default=1)
    ap.add_argument("--diag_beta_low", type=float, default=0.05)
    ap.add_argument("--diag_beta_high", type=float, default=0.80)
    ap.add_argument("--use_ctw_isocopy", type=int, default=1)
    ap.add_argument("--use_holo", type=int, default=1)
    ap.add_argument("--use_lexmix_v", type=int, default=1)
    ap.add_argument("--use_ssmax", type=int, default=1)
    ap.add_argument("--use_ptr_sink", type=int, default=1)
    ap.add_argument("--use_recency", type=int, default=1)
    ap.add_argument("--use_lexsym_init", type=int, default=1)
    ap.add_argument("--s_iso_init", type=float, default=0.25)
    ap.add_argument("--ctw0_diag_init", type=float, default=0.5)
    ap.add_argument("--ctw0_bias_init", type=float, default=-2.0)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)
    # 3-Stage Critical-Batch Progressive Context + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.18)
    ap.add_argument("--stage2_end", type=float, default=0.58)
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
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=110.0)
    # IsoHomoCopyTikTok Repo-Stratified `3600 x 4K` + `10% <tool_call>` BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=3600)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=52.0)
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
    ap.add_argument("--anneal_min", type=float, default=0.30)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Stage-2 Orthogonal Dual-Trunk Ensemble + SurfaceEmb + SWA + OOF Pointer + RenderCopyV2 + 3TS DynEval
    ap.add_argument("--ensemble_mode", type=int, default=2)
    ap.add_argument("--synth_prior", type=int, default=1)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--ffn_dropout", type=float, default=0.0)
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.92)
    ap.add_argument("--swa_every", type=int, default=8)
    ap.add_argument("--use_pointer", type=int, default=1)
    ap.add_argument("--use_rendercopy", type=int, default=1)
    ap.add_argument("--oof_docs", type=int, default=128)
    ap.add_argument("--cal_docs", type=int, default=40)
    ap.add_argument("--preflight", type=int, default=1)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--dyn_eval", type=int, default=1)
    ap.add_argument("--dyn_holdout_docs", type=int, default=40)
    ap.add_argument("--dyn_chunk", type=int, default=256)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--target_train_wall", type=float, default=8380.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    if args.layers < 16 and args.m1_layers == 24:
        args.m1_layers = args.layers
    if args.d_ff < 1024 and args.m1_d_ff == 2048:
        args.m1_d_ff = args.d_ff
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
        self._tt_dec = None
        try:
            import tiktoken
            mr = {}
            all_unique = True
            for idx_p, b_p in enumerate(pb):
                if not b_p or b_p in mr:
                    all_unique = False
                    break
                mr[b_p] = idx_p
            if all_unique and mr:
                self._tt_dec = tiktoken.Encoding(
                    name="src_fast_dec", pat_str=r".", mergeable_ranks=mr, special_tokens={}
                ).decode_bytes
        except Exception:
            self._tt_dec = None

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        tt_dec = self._tt_dec
        if tt_dec is not None:
            raw_b = tt_dec(toks[lo:hi].tolist())
        else:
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
    n_cpu_fit = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    prev_tp = os.environ.get("TOKENIZERS_PARALLELISM")
    prev_rt = os.environ.get("RAYON_NUM_THREADS")
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(max(4, min(64, n_cpu_fit)))
    try:
        tok.train_from_iterator(chunks, trainer=trainer)
    finally:
        if prev_tp is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = prev_tp
        if prev_rt is None:
            os.environ.pop("RAYON_NUM_THREADS", None)
        else:
            os.environ["RAYON_NUM_THREADS"] = prev_rt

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

    dec_workers = max(1, min(int(threads_per_rank), 8))

    def _dec_one(idx_d):
        return src_dec.decode_body(src_toks, int(src_offs[idx_d, 0]), int(src_offs[idx_d, 1]))

    with open(shard_path, "wb") as f_sh, ThreadPoolExecutor(max_workers=dec_workers) as dec_ex:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = my_docs[i0:i0 + bs_enc]
            if dec_workers > 1 and len(batch_idx) >= 4:
                dec_res = list(dec_ex.map(_dec_one, batch_idx))
            else:
                dec_res = [_dec_one(idx) for idx in batch_idx]
            texts = [r[0] for r in dec_res]
            flags = [(r[1], r[2]) for r in dec_res]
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
        self._dec_bytes = tok._enc.decode_bytes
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
                    b_raw = self._dec_bytes(body_ids.tolist())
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
        tag_workers = max(1, min(8, (os.cpu_count() or 16) // max(1, world)))

        def _tag_one(s_idx: int):
            slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
            L = shi - slo
            if L <= 0:
                return None
            has_eos = int(toks[shi - 1]) == eos_id
            ids_no_eos = np.asarray(toks[slo:shi - int(has_eos)], dtype=np.int64)
            return tagger.tag_session_slice(ids_no_eos, 0, L)

        fd_out = os.open(cats_path, os.O_WRONLY)
        try:
            buf_parts = []
            buf_start = int(offs[d0, 0])
            buf_bytes = 0
            bs_tag = 64
            with ThreadPoolExecutor(max_workers=tag_workers) as tag_ex:
                for b0 in range(d0, d1, bs_tag):
                    b1 = min(d1, b0 + bs_tag)
                    if tag_workers > 1 and (b1 - b0) >= 4:
                        chunk_tags = list(tag_ex.map(_tag_one, range(b0, b1)))
                    else:
                        chunk_tags = [_tag_one(s_i) for s_i in range(b0, b1)]
                    for c_arr in chunk_tags:
                        if c_arr is None:
                            continue
                        buf_parts.append(c_arr)
                        buf_bytes += len(c_arr)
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
    if k_holdout <= 0 or n < max(32, k_holdout * 4):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(256, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.92))))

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

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int, u_offset: float = 0.0):
        self.N = len(p_inc)
        self.u_offset = float(u_offset)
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
            u = (self.rest_u0 + self.u_offset + float(epoch) * self.PHI) % 1.0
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
    bos_align: bool = False,
):
    """Packs `<=T` sessions intact and `>T` sessions via 1-Window Rotating Eval-Aligned FFD (`L=T` or `T-1`, `S=L//2`)."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    use_ba = bool(bos_align) and (T >= 4)
    L_cont = (T - 1) if use_ba else T
    S = max(1, L_cont // 2)
    warm = min(max(0, int(ctx_warmup)), L_cont // 4)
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
            n_win = (n - T + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            w = (int(epoch) + hv) % n_win
            if w == 0:
                full_bins.append([(s_idx, slo, slo + T, 0, False)])
            elif w == n_win - 1:
                full_bins.append([(s_idx, shi - L_cont, shi, warm, use_ba)])
            else:
                lo = w * S
                full_bins.append([(s_idx, slo + lo, slo + lo + L_cont, warm, use_ba)])
        else:
            lo, prev = 0, 0
            while True:
                prep = use_ba and (lo > 0)
                cap = L_cont if prep else T
                hi = min(n, lo + cap)
                seg_len = (hi - lo) + int(prep)
                sf = max(0, prev - lo)
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf, prep)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + lo, slo + hi, sf, prep))
                if hi >= n:
                    break
                prev = hi
                lo += S

    short_segs.sort()
    packed_bins = []
    heap = []
    for neg_len, s_idx, a_lo, a_hi, sf, prep in short_segs:
        seg_len = -neg_len
        if heap and heap[0][0] + seg_len <= T:
            used, b_idx = heapq.heappop(heap)
            packed_bins[b_idx].append((s_idx, a_lo, a_hi, sf, prep))
            if used + seg_len < T:
                heapq.heappush(heap, (used + seg_len, b_idx))
        else:
            b_idx = len(packed_bins)
            packed_bins.append([(s_idx, a_lo, a_hi, sf, prep)])
            if seg_len < T:
                heapq.heappush(heap, (seg_len, b_idx))

    return full_bins + packed_bins


def compute_bin_costs(bins, T: int, layer_windows=None) -> np.ndarray:
    """Exact L-layer causal FA3 attention-area cost (accounting for sliding-window vs global vs linear GDN layers)."""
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
        for seg in segs:
            a_lo, a_hi = seg[1], seg[2]
            prep = bool(seg[4]) if len(seg) > 4 else False
            L = (a_hi - a_lo) + int(prep)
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
    bos_align: bool = False,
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


def assemble_and_tag_bin_fast(toks: np.ndarray, cats_mmap: np.ndarray, segs, T: int, bos_id: int, eos_id: int):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` (with exact `bos_align` continuation prepending)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for seg in segs:
        s_idx, a_lo, a_hi, sf = seg[0], seg[1], seg[2], seg[3]
        prep = bool(seg[4]) if len(seg) > 4 else False
        if prep and pos < T:
            ids[pos] = bos_id
            pos += 1
        L = min(a_hi - a_lo, T - pos)
        if L <= 0:
            break
        ids[pos:pos + L] = toks[a_lo:a_lo + L]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_lo + L]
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
            self._thr.join(timeout=15.0)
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


def build_lpt_cal_windows(
    cal_texts: list,
    ctok: M.CopyTikTok,
    bos_align: bool,
    seq_len: int,
    min_doc_toks: int = 128,
    smoke_mode: bool = False,
):
    """Builds exact eval-strided calibration windows across `cal_texts` and sorts Longest-Processing-Time-first (LPT)
    so `all_wins[rank::world]` eliminates rank imbalance (`KNOWN_FAILURES.md` #2).
    """
    n_docs = len(cal_texts)
    doc_bytes_np = np.zeros(n_docs, dtype=np.float64)
    bos_id = int(ctok.bos_id) if bos_align else None
    L_win = max(2, int(seq_len) - 1) if (bos_id is not None) else int(seq_len)
    S = max(1, L_win // 2)
    all_wins = []

    for d_idx, text in enumerate(cal_texts):
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 24:
            text = text[:seq_len * 24]
        ids_list = ctok.encode(text)
        if len(ids_list) <= min_doc_toks:
            continue
        offs_list = ctok.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        doc_bytes_np[d_idx] = float(a_bytes)

        lo, prev = 0, 0
        n_tok = len(ids_list)
        while lo < n_tok:
            hi = min(lo + L_win, n_tok)
            prep = (bos_id is not None) and (lo > 0 or ids_list[0] != bos_id)
            sf = max(0 if prep else 1, prev - lo)
            sf_eff = sf + (1 if prep else 0)
            win_ids_list = ([bos_id] + ids_list[lo:hi]) if prep else ids_list[lo:hi]
            win_mask_sel = a_mask[lo + sf:hi]
            if len(win_ids_list) > sf_eff and len(win_mask_sel) > 0 and bool(win_mask_sel.any()):
                all_wins.append((len(win_ids_list), d_idx, sf_eff, win_ids_list, win_mask_sel))
            if hi == n_tok:
                break
            prev = hi
            lo += S

    all_wins.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    return all_wins, doc_bytes_np


@torch.no_grad()
def eval_single_trunk_bpb(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    all_cal_wins: list,
    doc_bytes_np: np.ndarray,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
) -> float:
    """Fast LPT-balanced single-trunk `tool_args` BPB evaluation on `cal_docs` for SWA gating."""
    tot_bytes = float(doc_bytes_np.sum())
    if not all_cal_wins or tot_bytes <= 0.0:
        return 0.0
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id = int(model.c.get("eot_id", -1))
    W = model.lm_head.weight.detach()
    ln2 = math.log(2.0)

    my_wins = all_cal_wins[rank::world]
    bits_t = torch.zeros((), dtype=torch.float64, device=device)
    for _, _, sf_eff, win_ids_list, win_mask_sel in my_wins:
        ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        cos_r = rope_cos.index_select(0, pos_r)
        sin_r = rope_sin.index_select(0, pos_r)
        ids_1d = ids_2d.reshape(-1)
        lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sl_r = (~dk_r) | (ids_1d == eot_id) if eot_id >= 0 else (~dk_r)
        h = model.hidden(ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)), log_pos=lp_r, sink_local=sl_r, n_seqs=1)
        T_w = ids_1d.numel()
        sel_mask = torch.from_numpy(win_mask_sel).to(device=device, dtype=torch.bool)
        q_idx = torch.nonzero(sel_mask).reshape(-1) + (sf_eff - 1)
        t_idx = q_idx + 1
        hq = h.index_select(0, q_idx)
        tg = ids_1d.index_select(0, t_idx)
        W_dt = W.to(hq.dtype)
        for a0 in range(0, hq.shape[0], 2048):
            lg = (hq[a0:a0 + 2048] @ W_dt.t()).float()
            bits_t += (F.cross_entropy(lg, tg[a0:a0 + 2048], reduction="none") / ln2).double().sum()

    if use_ddp and dist.is_initialized():
        dist.all_reduce(bits_t, op=dist.ReduceOp.SUM)
    return float(bits_t.item()) / tot_bytes


def fit_rendercopy_bonus(
    models: list,
    member_weights: list,
    pointer,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    oof_docs: list,
    cal_docs: list,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int,
    out_dir: str,
    smoke_mode: bool = False,
):
    """Fits `RC.Bonus` MLP post-pointer on unseen-repo `oof_docs` via exact analytical partition function
    (`log(1 + sum_k exp(b_k))`) and gates on disjoint `cal_docs` (`gain_bpb > 0.00005`).
    """
    t0 = time.perf_counter()
    device = models[0].embed.weight.device
    T = int(models[0].c["seq_len"])
    zids = M.build_zone_ids(ctok)
    eos_id = int(zids["eos"])
    eot_id = int(zids["eot"])
    ropelist = [
        M.rope_tables(T, int(m.c.get("rope_dim", m.c["head_dim"] // 2)), m.c["rope_theta"], device)
        for m in models
    ]
    log_ws = [math.log(max(1e-8, float(w))) for w in member_weights]

    def _build_doc_wins(doc_list, max_wins_per_doc: int = 3):
        wins = []
        for doc in doc_list:
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            length = hi - lo
            if length < 16:
                continue
            if length <= T:
                wins.append((length, doc, lo, hi))
            elif max_wins_per_doc <= 1:
                # Tail window captures multi-turn `<tool_response> -> <tool_call>` edits even at short smoke `T`
                w0 = hi - T
                wins.append((T, doc, w0, hi))
            else:
                span_start = hi - T
                n_w = min(max_wins_per_doc, max(2, (length + (T // 2) - 1) // max(1, T // 2)))
                for k_w in range(n_w):
                    w0 = lo + int(round((span_start - lo) * (k_w / float(max(1, n_w - 1)))))
                    wins.append((T, doc, w0, w0 + T))
        wins.sort(key=lambda x: x[0], reverse=True)
        return wins

    @torch.no_grad()
    def _extract_rc_records(win_list):
        f_parts, tgt_lp_parts, hit_parts, byte_parts = [], [], [], []
        n_m = len(models)
        W_dt = [m.lm_head.weight.detach() for m in models]
        for _, _, w_lo, w_hi in win_list:
            ids_np = np.array(toks[w_lo:w_hi], dtype=np.int64)
            ids_list = ids_np.tolist()
            pos_rc, cc_rc, ff_rc = RC.candidates(ids_list, ctok)
            if len(pos_rc) == 0:
                continue
            tags_next = np.array(cats[w_lo + 1:w_hi], dtype=np.uint8)
            valid_q = (pos_rc < len(ids_np) - 1)
            if not np.any(valid_q):
                continue
            pos_rc = pos_rc[valid_q]
            cc_rc = cc_rc[valid_q]
            ff_rc = ff_rc[valid_q]
            is_arg = (tags_next[pos_rc] == 6) | (tags_next[pos_rc] == 7)
            if not np.any(is_arg):
                continue
            pos_rc = pos_rc[is_arg]
            cc_rc = cc_rc[is_arg]
            ff_rc = ff_rc[is_arg]

            ids_1d = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_1d[None], eos_id=eos_id)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_1d == eot_id) if eot_id >= 0 else (~dk_r)
            h_list = []
            for m, (rcos, rsin) in zip(models, ropelist):
                hm = m.hidden(
                    ids_1d, rcos.index_select(0, pos_r), rsin.index_select(0, pos_r),
                    dk_r, cu_r, max(1, len(ids_np)), log_pos=lp_r, sink_local=sl_r, n_seqs=1,
                )
                h_list.append(hm)

            z_t = torch.as_tensor(pos_rc, dtype=torch.long, device=device)
            c_t = torch.as_tensor(cc_rc, dtype=torch.long, device=device)
            f_t = torch.as_tensor(ff_rc, dtype=torch.float32, device=device)

            if n_m == 1:
                rows = (h_list[0].index_select(0, z_t) @ W_dt[0].to(h_list[0].dtype).t()).float()
            else:
                rows = None
                for m_i in range(n_m):
                    lg = (h_list[m_i].index_select(0, z_t) @ W_dt[m_i].to(h_list[m_i].dtype).t()).float()
                    lp_m = F.log_softmax(lg, dim=-1) + log_ws[m_i]
                    rows = lp_m if rows is None else torch.logaddexp(rows, lp_m)

            if pointer is not None:
                h_cat = M.concat_member_hidden(h_list)
                state = pointer.prepare(ids_1d, h_cat)
                for q0 in range(0, z_t.numel(), 256):
                    sl_q = slice(q0, q0 + 256)
                    rows[sl_q] = pointer(ids_1d, h_cat, z_t[sl_q], rows[sl_q], state)

            f_en, lse, _ = RC.enrich(rows, c_t, f_t)
            tgt = ids_1d.index_select(0, z_t + 1)
            tgt_lp = (rows.gather(1, tgt[:, None]) - lse)[:, 0]
            hit_mask = (c_t == tgt[:, None]) & (f_en[:, :, 0] != 0)
            b_lens = torch.from_numpy(ctok.pb_lens[tgt.cpu().numpy()].astype(np.float32)).to(device)

            f_parts.append(f_en.detach())
            tgt_lp_parts.append(tgt_lp.detach())
            hit_parts.append(hit_mask.detach())
            byte_parts.append(b_lens.detach())

        if not f_parts:
            return (
                torch.empty((0, RC.K, RC.NF + 2), dtype=torch.float32, device=device),
                torch.empty((0,), dtype=torch.float32, device=device),
                torch.empty((0, RC.K), dtype=torch.bool, device=device),
                torch.empty((0,), dtype=torch.float32, device=device),
            )
        return (
            torch.cat(f_parts, dim=0),
            torch.cat(tgt_lp_parts, dim=0),
            torch.cat(hit_parts, dim=0),
            torch.cat(byte_parts, dim=0),
        )

    oof_wins = _build_doc_wins(oof_docs if oof_docs else list(range(min(32, len(offs)))), max_wins_per_doc=1 if smoke_mode else 2)
    cal_wins = _build_doc_wins(cal_docs if cal_docs else oof_docs[:8], max_wins_per_doc=1 if smoke_mode else 4)

    tr_f, tr_tlp, tr_hit, _ = _extract_rc_records(oof_wins[rank::world])
    va_f, va_tlp, va_hit, va_bytes = _extract_rc_records(cal_wins[rank::world])

    tot_tr = torch.tensor([float(tr_f.shape[0])], dtype=torch.float64, device=device)
    if use_ddp and dist.is_initialized():
        dist.all_reduce(tot_tr, op=dist.ReduceOp.SUM)
    if float(tot_tr.item()) < 32.0:
        return None, {"enabled": False, "status": "too_few_rc_queries", "fit_s": round(time.perf_counter() - t0, 2)}

    torch.manual_seed(int(seed) + 888)
    net = RC.Bonus().to(device)
    if use_ddp and dist.is_initialized():
        for p in net.parameters():
            dist.broadcast(p.data, src=0)

    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=0.008, weight_decay=0.01)
    n_steps = 12 if smoke_mode else 72

    def _exact_rc_nll(f_en_b, tlp_b, hit_b):
        if f_en_b.shape[0] == 0:
            return sum(p.sum() * 0.0 for p in params), torch.empty((0,), dtype=torch.float32, device=device)
        b = net(f_en_b)
        good = f_en_b[:, :, 0] != 0
        # Exact partition function: Z_new / Z_old = 1 + sum_{k: good} exp(b_k)
        b_safe = b.masked_fill(~good, -80.0)
        lse_b = torch.logsumexp(b_safe, dim=1)
        has_any = good.any(dim=1)
        log_z = torch.where(has_any, F.softplus(lse_b), torch.zeros_like(lse_b))
        # Target numerator: if hit at unique k*, logaddexp(tgt_lp, b_{k*}), else tgt_lp
        b_hit = b.masked_fill(~hit_b, -80.0).amax(dim=1)
        any_hit = hit_b.any(dim=1)
        num_lp = torch.where(any_hit, torch.logaddexp(tlp_b, b_hit), tlp_b)
        nll_vec = log_z - num_lp
        return nll_vec.mean(), nll_vec

    net.train()
    for st_i in range(n_steps):
        prog = st_i / float(max(1, n_steps - 1))
        opt.param_groups[0]["lr"] = 0.001 + 0.5 * (0.008 - 0.001) * (1.0 + math.cos(math.pi * prog))
        loss_rc, _ = _exact_rc_nll(tr_f, tr_tlp, tr_hit)
        opt.zero_grad(set_to_none=True)
        loss_rc.backward()
        if use_ddp and dist.is_initialized():
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()

    net.eval()
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    with torch.no_grad():
        if va_f.shape[0] > 0:
            _, nll_after = _exact_rc_nll(va_f, va_tlp, va_hit)
            nll_before = -va_tlp
            stats[0] += nll_after.double().sum()
            stats[1] += nll_before.double().sum()
            stats[2] += float(va_f.shape[0])
            stats[3] += va_bytes.double().sum()
    if use_ddp and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    tot_after, tot_before, q_cnt, b_cnt = stats.cpu().tolist()
    ln2 = math.log(2.0)
    # Normalize gain over total `cal_docs` tool_args bytes so gain is in true corpus BPB units
    cal_arg_bytes = 0.0
    for doc in (cal_docs if cal_docs else oof_docs[:8]):
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        tags_d = np.array(cats[lo:hi], dtype=np.uint8)
        m_arg = (tags_d == 6) | (tags_d == 7)
        if np.any(m_arg):
            ids_arg = np.array(toks[lo:hi], dtype=np.int64)[m_arg]
            cal_arg_bytes += float(ctok.pb_lens[ids_arg].sum())
    denom_b = max(1.0, cal_arg_bytes, b_cnt)
    gain_bpb = ((tot_before - tot_after) / ln2) / denom_b
    enabled = bool(q_cnt >= 8 and gain_bpb > 0.00005)
    info = {
        "enabled": enabled,
        "gain_bpb": round(gain_bpb, 6),
        "val_rc_queries": int(round(q_cnt)),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[rendercopy cal] {info}", flush=True)
        if enabled:
            torch.save(net.state_dict(), os.path.join(out_dir, "rendercopy.pt"))
    return (net if enabled else None), info


def verify_ensemble_causality(
    models: list,
    member_weights: list,
    ctok: M.CopyTikTok,
    device: torch.device,
    seq_len: int,
    dyn_cfg: dict,
    head_fishers: list,
    pointer=None,
    rc_bonus=None,
) -> float:
    """Strict prefix-perturbation causality check across ALL active inference components:
    1-or-2 trunks + 3TS `DynEval` + `DualSessionPointer5V` + `RenderCopyV2`, including `<eos>`, `<tool_response>`,
    `<think>`, and `<tool_call>` spans both before and after a non-chunk-aligned `cut`.
    """
    c_sz = max(64, int(dyn_cfg.get("chunk", 128)))
    T_chk = min(int(seq_len), max(c_sz * 3 + 53, 520))
    if T_chk < 32:
        return 0.0
    w_wrap = M._M(
        models,
        ctok,
        device,
        seq_len,
        member_weights=member_weights,
        dyn_cfg=dyn_cfg,
        head_fishers=head_fishers,
        pointer=pointer,
        rc_bonus=rc_bonus,
    )
    sample_a = (
        "<|start_header_id|>user<|end_header_id|>\nFix bug in app.py<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n<think>Inspecting app.py</think>"
        '<tool_call>{"name": "str_replace_editor", "arguments": {"command": "view", "path": "/testbed/app.py"}}</tool_call><|eot_id|>'
        "<|start_header_id|>user<|end_header_id|>\n<tool_response>\n     1\tdef compute_value(alpha_beta):\n     2\t    return alpha_beta + 1\n</tool_response><|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n<think>Updating alpha_beta</think>"
        '<tool_call>{"name": "str_replace_editor", "arguments": {"command": "str_replace", "path": "/testbed/app.py", '
        '"old_str": "def compute_value(alpha_beta):\\n    return alpha_beta + 1", '
        '"new_str": "def compute_value(alpha_beta):\\n    return alpha_beta * 2"}}</tool_call><|eot_id|>'
    )
    toks_a = ctok.encode(sample_a)
    rep = (T_chk // max(1, len(toks_a) + 1)) + 2
    seq_full = []
    for r_i in range(rep):
        if r_i > 0:
            seq_full.append(int(ctok.eos_id))
        seq_full.extend(toks_a)
    x = torch.tensor([seq_full[:T_chk]], dtype=torch.long)
    cut = T_chk // 2 + 17
    alt_suffix = ctok.encode(
        '<tool_response>\n     1\tdef DIFFERENT_SYMBOL(zzz_999):\n</tool_response><|eot_id|>'
        '<tool_call>{"name": "bash", "arguments": {"command": "pytest -q zzz_999"}}</tool_call><|eot_id|>'
    )
    while len(alt_suffix) < (T_chk - cut):
        alt_suffix = alt_suffix + alt_suffix
    y = x.clone()
    y[0, cut:] = torch.tensor(alt_suffix[: T_chk - cut], dtype=torch.long)
    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    return float((lx - ly).abs().max().item())


def calibrate_ensemble_and_dyneval(
    models: list,
    ctok: M.CopyTikTok,
    head_fishers: list,
    pointer,
    rc_bonus,
    all_cal_wins: list,
    doc_bytes_np: np.ndarray,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    enable_dyn: bool = True,
    smoke_mode: bool = False,
):
    """LPT Window-Balanced Calibration on `cal_docs`:
      1. Optimizes trunk probability-mixture weights `(w_0, w_1)` when `len(models) == 2`.
      2. Jointly calibrates post-pointer + post-RenderCopy Per-Trunk 3TS Krause-RMS Spherical + Escape-Conjugate `DynEval`.
      3. Verifies strict causality (`<= 1e-4`) on the full `_M` wrapper before enabling `DynEval`.
    """
    t0 = time.perf_counter()
    n_m = len(models)
    default_weights = [1.0 / float(n_m)] * n_m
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
    n_docs = len(doc_bytes_np)
    total_bytes = float(doc_bytes_np.sum())
    if not all_cal_wins or total_bytes <= 0.0:
        return default_weights, static_cfg, {"status": "no_cal_windows", "cal_s": 0.0}

    w_helper = M._M(
        models, ctok, device, seq_len,
        member_weights=default_weights, dyn_cfg=static_cfg, head_fishers=head_fishers,
        pointer=pointer, rc_bonus=rc_bonus,
    )
    ropelist = [
        M.rope_tables(seq_len, int(m.c.get("rope_dim", m.c["head_dim"] // 2)), m.c["rope_theta"], device)
        for m in models
    ]
    Wh0_list = [m.lm_head.weight.detach().float() for m in models]
    eos_id = int(models[0].c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)

    my_wins = all_cal_wins[rank::world]
    cached_wins = []
    with torch.no_grad():
        for _, d_idx, sf_eff, win_ids_list, win_mask_sel in my_wins:
            ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            ids_1d = ids_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
            h_list = []
            for m, (rcos, rsin) in zip(models, ropelist):
                hm = m.hidden(
                    ids_1d, rcos.index_select(0, pos_r), rsin.index_select(0, pos_r),
                    dk_r, cu_r, max(1, len(win_ids_list)), log_pos=lp_r, sink_local=sl_r, n_seqs=1,
                )
                h_list.append(hm)
            w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            sel_mask = torch.from_numpy(win_mask_sel).to(device=device, dtype=torch.bool)
            cached_wins.append((d_idx, sf_eff, ids_1d, win_ids_list, sel_mask, h_list, w_tgt, w_np, reset_np))

        # Step 1: Optimize trunk mixture weights `(w_0, w_1)` on `cal_docs` when `n_m == 2`
        best_weights = list(default_weights)
        weight_scores = {}
        if n_m == 2:
            w_grid = [(0.50, 0.50), (0.425, 0.575), (0.575, 0.425), (0.35, 0.65), (0.65, 0.35)]
            if smoke_mode:
                w_grid = [(0.50, 0.50), (0.425, 0.575), (0.575, 0.425)]
            w_bits = torch.zeros(len(w_grid), dtype=torch.float64, device=device)
            W_dt = [m.lm_head.weight.detach() for m in models]
            for (d_idx, sf, ids_1d, ids_list, sel_mask, h_list, _, _, _) in cached_wins:
                T_w = ids_1d.numel()
                V = W_dt[0].shape[0]
                for g_i, (w0, w1) in enumerate(w_grid):
                    lw0, lw1 = math.log(w0), math.log(w1)
                    out_w = torch.empty((T_w, V), dtype=torch.float32, device=device)
                    for c0 in range(0, T_w, 4096):
                        c1 = min(T_w, c0 + 4096)
                        lp0 = F.log_softmax((h_list[0][c0:c1] @ W_dt[0].to(h_list[0].dtype).t()).float(), dim=-1) + lw0
                        lp1 = F.log_softmax((h_list[1][c0:c1] @ W_dt[1].to(h_list[1].dtype).t()).float(), dim=-1) + lw1
                        out_w[c0:c1] = torch.logaddexp(lp0, lp1)
                    out_w = w_helper._apply_pointer_and_rendercopy(ids_1d, ids_list, h_list, out_w)
                    lg_sel = out_w[sf - 1:T_w - 1][sel_mask]
                    tg_sel = ids_1d[sf:T_w][sel_mask]
                    for a0 in range(0, lg_sel.shape[0], 4096):
                        w_bits[g_i] += (F.cross_entropy(lg_sel[a0:a0 + 4096], tg_sel[a0:a0 + 4096], reduction="none") / ln2).double().sum()
                    del out_w
            if use_ddp and dist.is_initialized():
                dist.all_reduce(w_bits, op=dist.ReduceOp.SUM)
            w_bpbs = (w_bits / total_bytes).cpu().tolist()
            best_g = int(np.argmin(w_bpbs))
            best_weights = [float(w_grid[best_g][0]), float(w_grid[best_g][1])]
            weight_scores = {f"{w0:.3f}_{w1:.3f}": round(b, 6) for (w0, w1), b in zip(w_grid, w_bpbs)}

        if not enable_dyn:
            cau_static = verify_ensemble_causality(
                models, best_weights, ctok, device, seq_len, static_cfg, head_fishers, pointer=pointer, rc_bonus=rc_bonus
            )
            return best_weights, static_cfg, {
                "status": "dyn_disabled",
                "member_weights": best_weights,
                "weight_scores": weight_scores,
                "causal_max_diff": float(cau_static),
                "cal_s": round(time.perf_counter() - t0, 2),
            }

        # Step 2: Post-Pointer + Post-RenderCopy Per-Trunk 2TS/3TS DynEval Calibration (`chunk=256/512`, zero dead-end tilt)
        candidates = [
            static_cfg,
            {"name": "2ts_256_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.0, "eta_fast": 0.34, "eta_slow": 0.12, "dec_fast": 0.13, "dec_slow": 0.010, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "2ts_512_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.0, "eta_fast": 0.38, "eta_slow": 0.14, "dec_fast": 0.24, "dec_slow": 0.020, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "3ts_256_conserv_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.20, "eta_fast": 0.26, "eta_slow": 0.10, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.28, "gamma_conj": 0.12, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "3ts_256_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.34, "eta_slow": 0.13, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "3ts_512_bal_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "eta_ultra": 0.28, "eta_fast": 0.38, "eta_slow": 0.15, "dec_ultra": 0.60, "dec_fast": 0.22, "dec_slow": 0.020, "max_rel_tan": 0.32, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        ]
        if smoke_mode:
            candidates = [candidates[0], candidates[1], candidates[4]]

        n_cand = len(candidates)
        log_bw = [math.log(max(1e-8, w)) for w in best_weights]
        doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)

        for c_idx, c_cfg in enumerate(candidates):
            for (d_idx, sf, ids_1d, ids_list, sel_mask, h_list, w_tgt, w_np, reset_np) in cached_wins:
                T_w = ids_1d.numel()
                if n_m == 1:
                    out_c = M.dyn_logits_from_h_static(
                        Wh0_list[0], h_list[0], ids_1d, w_tgt, w_np, reset_np, head_fishers[0], c_cfg,
                        bij_lut=w_helper._bij_lut,
                    )
                else:
                    out_c = None
                    for m_i in range(n_m):
                        lg_m = M.dyn_logits_from_h_static(
                            Wh0_list[m_i], h_list[m_i], ids_1d, w_tgt, w_np, reset_np, head_fishers[m_i], c_cfg,
                            bij_lut=w_helper._bij_lut,
                        )
                        lw_m = log_bw[m_i]
                        for s0 in range(0, T_w, 4096):
                            s1 = min(T_w, s0 + 4096)
                            lp_s = F.log_softmax(lg_m[s0:s1], dim=-1) + lw_m
                            if m_i == 0:
                                lg_m[s0:s1] = lp_s
                            else:
                                out_c[s0:s1] = torch.logaddexp(out_c[s0:s1], lp_s)
                        if m_i == 0:
                            out_c = lg_m
                        else:
                            del lg_m
                out_c = w_helper._apply_pointer_and_rendercopy(ids_1d, ids_list, h_list, out_c)
                lg_sel = out_c[sf - 1:T_w - 1][sel_mask]
                tg_sel = ids_1d[sf:T_w][sel_mask]
                bits_acc = 0.0
                for a0 in range(0, lg_sel.shape[0], 4096):
                    bits_acc += float((F.cross_entropy(lg_sel[a0:a0 + 4096], tg_sel[a0:a0 + 4096], reduction="none") / ln2).double().sum().item())
                doc_bits[c_idx, d_idx] += bits_acc
                del out_c, lg_sel, tg_sel

    del cached_wins
    if use_ddp and dist.is_initialized():
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)

    doc_bytes_t = torch.from_numpy(doc_bytes_np).to(device=device, dtype=torch.float64)
    valid_d = doc_bytes_t > 0
    n_valid = int(valid_d.sum().item())
    if n_valid == 0:
        return best_weights, static_cfg, {"status": "zero_valid_docs", "cal_s": round(time.perf_counter() - t0, 2)}

    cand_bpb = (doc_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    per_doc_bpb = (doc_bits[:, valid_d] / doc_bytes_t[valid_d].unsqueeze(0)).cpu().numpy()
    base_bpb = cand_bpb[0]

    best_idx = 0
    best_gain = 0.0
    best_win_rate = 0.0
    for c_idx in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_idx]
        wins = float(np.mean(per_doc_bpb[c_idx] < per_doc_bpb[0] - 1e-6))
        if gain >= 0.00012 and wins >= 0.55 and gain > best_gain:
            best_idx = c_idx
            best_gain = gain
            best_win_rate = wins

    cau_probe_cfg = dict(candidates[best_idx] if best_idx > 0 else candidates[min(2, len(candidates) - 1)])
    if best_idx > 0:
        chosen = dict(candidates[best_idx])
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head"):
            if k_lr in chosen and float(chosen[k_lr]) > 0.0:
                chosen[k_lr] = round(float(chosen[k_lr]) * 0.94, 6)
        cau_diff = verify_ensemble_causality(
            models, best_weights, ctok, device, seq_len, chosen, head_fishers, pointer=pointer, rc_bonus=rc_bonus
        )
        if not (math.isfinite(cau_diff) and cau_diff <= 1e-4):
            chosen = static_cfg
            status = f"rejected_causality:{cau_diff:.3e}"
        else:
            status = f"enabled:{chosen.get('name', best_idx)}"
    else:
        chosen = static_cfg
        cau_diff = verify_ensemble_causality(
            models, best_weights, ctok, device, seq_len, cau_probe_cfg if smoke_mode else static_cfg,
            head_fishers, pointer=pointer, rc_bonus=rc_bonus,
        )
        status = "kept_static"

    info = {
        "status": status,
        "member_weights": [round(w, 4) for w in best_weights],
        "weight_scores": weight_scores,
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
    return best_weights, chosen, info


def _stage3_batch_for_layers(B_final: int, world: int, T_final: int, m_layers: int) -> int:
    """Member 0 (`<=16L`, `352.4M`) runs full `B_final=16` (`524K` tok/step, `55GB` VRAM, `1.4M tok/s`);
    Member 1 (`24L`, `419.6M`) halves Stage-3 batch to `8` (`262K` tok/step, `36.5GB` VRAM) for >43GB HBM safety.
    """
    if T_final >= 16384 and m_layers > 16 and B_final >= 2 * world:
        return max(world, B_final // 2)
    return B_final


def make_member_model_config(args, member_idx: int, vocab_size: int, bos_id: int, eos_id: int, eot_id: int):
    """Builds architecturally orthogonal SM90 `MHGAU` configs (`772.0M` total) with 0% `world=8` Muon shard padding:
      - Member 0 (`member_idx == 0`): `Wide-MultiScale-16L` (`352.4M`, `L=16`, `d_ff=3072` on all 16 layers,
        `512,1536,4096,-1`, `rope_theta=1e6`, `holo=(0.25,0.55,0.80)`, `u_offset=0.0`)
      - Member 1 (`member_idx == 1`): `Deep-Compositional-24L` (`419.6M`, `L=24`, `d_ff=2048` on all 24 layers,
        `1024,2048,8192,-1`, `rope_theta=5e5`, `holo=(0.35,0.65,0.85)`, `SSMax+PtrSink`, `u_offset=0.5`)
    """
    if member_idx == 0:
        m_layers = int(args.layers)
        m_dff = int(args.d_ff)
        w_str = args.window_schedule
        r_theta = float(args.rope_theta)
        holo_gammas = (0.25, 0.55, 0.80)
        use_ssmax = False
        use_ptr_sink = False
        arch_name = f"Wide-MultiScale-{m_layers}L"
    else:
        m_layers = int(args.m1_layers) if int(args.m1_layers) > 0 else int(args.layers)
        m_dff = int(args.m1_d_ff) if int(args.m1_d_ff) > 0 else int(args.d_ff)
        w_str = args.m1_window_schedule
        r_theta = float(args.m1_rope_theta)
        holo_gammas = (0.35, 0.65, 0.85)
        use_ssmax = bool(args.use_ssmax)
        use_ptr_sink = bool(args.use_ptr_sink)
        arch_name = f"Deep-Compositional-{m_layers}L"

    layer_types = ["gau" for _ in range(m_layers)]
    ffn_layers = list(range(m_layers))
    ffn_act = "silu"

    win_sched = [int(x.strip()) for x in w_str.split(",") if x.strip()] if w_str else None
    layer_windows = []
    for l_i in range(m_layers):
        if win_sched:
            w_raw = int(win_sched[l_i % len(win_sched)])
            layer_windows.append(-1 if (w_raw < 0 or l_i == m_layers - 1) else w_raw)
        else:
            pat = args.window_pattern.upper()
            is_long = (pat[l_i % len(pat)] == "L") or (l_i == m_layers - 1)
            layer_windows.append(-1 if is_long else int(args.short_window))

    mcfg = dict(
        M.CONFIG,
        arch_name=arch_name,
        vocab=int(vocab_size),
        bos_id=int(bos_id),
        eos_id=int(eos_id),
        eot_id=int(eot_id),
        layers=m_layers,
        hidden=int(args.hidden),
        d_ff=m_dff,
        ffn_layers=ffn_layers,
        ffn_act=ffn_act,
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        gate_groups=int(args.gate_groups),
        head_dim=int(args.head_dim),
        rope_dim=int(args.rope_dim),
        seq_len=int(args.seq_len),
        short_window=int(args.short_window),
        window_pattern=args.window_pattern,
        window_schedule=win_sched,
        layer_types=layer_types,
        res_block=int(args.res_block),
        use_attn_res=bool(args.use_attn_res),
        bos_align=bool(args.bos_align),
        rope_theta=r_theta,
        unet_skips=bool(args.unet_skips),
        global_shift_nope=bool(args.global_shift_nope),
        diag_beta_low=float(args.diag_beta_low),
        diag_beta_high=float(args.diag_beta_high),
        use_ctw_isocopy=bool(args.use_ctw_isocopy),
        use_holo=bool(args.use_holo),
        use_lexmix_v=bool(args.use_lexmix_v),
        use_ssmax=use_ssmax,
        use_ptr_sink=use_ptr_sink,
        use_recency=bool(args.use_recency),
        use_lexsym_init=bool(args.use_lexsym_init),
        s_iso_init=float(args.s_iso_init),
        ctw0_diag_init=float(args.ctw0_diag_init),
        ctw0_bias_init=float(args.ctw0_bias_init),
        holo_gammas=holo_gammas,
        atom_init=float(args.atom_init),
    )
    return mcfg, layer_windows


def run_peak_preflight(args, device: torch.device, rank: int, world: int, use_ddp: bool):
    """Runs a 1-step synthetic forward + CE + backward at peak `(T_max, B_loc_max)` BEFORE CPU tokenization
    so any FA3 or Stage-3 `T=32,768` OOM surfaces in `< 2.5 s` (`KNOWN_FAILURES.md` #6).
    """
    if device.type != "cuda" or not bool(args.preflight):
        return
    t0 = time.perf_counter()
    T_max = int(args.seq_len)
    B_final = max(world, (int(args.batch) // world) * world)
    V = int(args.target_vocab)

    n_chk = 2 if int(args.ensemble_mode) >= 2 else 1
    torch.cuda.reset_peak_memory_stats(device)
    b_locs = []
    for m_idx in range(n_chk):
        mcfg, _ = make_member_model_config(args, m_idx, V, M.BOS_ID, M.EOS_ID, -1)
        B3_m = _stage3_batch_for_layers(B_final, world, T_max, int(mcfg["layers"])) if args.prog_3stage else B_final
        B_loc = max(1, B3_m // world)
        N_loc = B_loc * T_max
        b_locs.append((int(mcfg["layers"]), B_loc, N_loc))
        m_tmp = M.MHGAU(mcfg).to(device)
        _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])
        if not fa3_glob:
            raise RuntimeError("FA3 varlen kernel not active on CUDA — check flash-attn3 offline kernel load!")
        opt_tmp = OZ.ShardedSplitMuonH(m_tmp, rank=rank, world=world, horizon_b2=bool(args.horizon_b2))
        rcos, rsin = M.rope_tables(T_max, int(args.rope_dim), float(mcfg["rope_theta"]), device)
        ids_2d = torch.randint(0, V - 16, (B_loc, T_max), device=device, dtype=torch.long)
        cu, mx, pos_ids, dk = M.doc_boundaries_and_pos(ids_2d, eos_id=M.EOS_ID)
        ids_flat = ids_2d.reshape(-1)
        lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        opt_tmp.zero_grads()
        h = m_tmp.hidden(
            ids_flat, rcos.index_select(0, pos_ids), rsin.index_select(0, pos_ids),
            dk, cu, mx, log_pos=lp, sink_local=~dk,
            bf16_layer_views=opt_tmp.bf16_layer_views,
            bf16_ffn_views=opt_tmp.bf16_ffn_views,
            w_ve_all_leaf=opt_tmp.w_ve_all_leaf,
            n_seqs=B_loc,
        )
        ce_c = min(int(args.ce_chunk), N_loc)
        ws_tmp = CK.DenseBF16CEWorkspace(chunk=ce_c, vocab=V, hidden=int(args.hidden), device=device, world=world)
        w_tot = torch.ones(N_loc, dtype=torch.float32, device=device)
        a_m = torch.zeros(N_loc, dtype=torch.float32, device=device)
        w_sum = torch.tensor(float(N_loc), dtype=torch.float32, device=device)
        hw = []
        loss = CK.FusedDenseBF16CE.apply(
            h, opt_tmp.head_act, ids_flat, w_tot, a_m,
            w_sum, None, 1.0, ws_tmp, opt_tmp.g_head_sh, hw, None, None, 0.0, True,
        )
        loss.backward()
        for wk in hw:
            wk.wait()
        del loss, h, ws_tmp, opt_tmp, m_tmp, rcos, rsin, ids_2d, ids_flat
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    if use_ddp and dist.is_initialized():
        dist.barrier()
    if rank == 0:
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        print(
            f"[preflight] OK T={T_max} shapes={b_locs} members_checked={n_chk} "
            f"peak_vram={peak_gb:.2f}GB dt={time.perf_counter()-t0:.2f}s",
            flush=True,
        )


def train_single_trunk(
    member_idx: int,
    n_members: int,
    trunk_budget_s: float,
    t_wall0: float,
    args,
    ctok: M.CopyTikTok,
    surf_rows: torch.Tensor,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    shard_of: np.ndarray,
    eff_shards: int,
    sess_hashes: np.ndarray,
    p_inc: np.ndarray,
    repo_ids: np.ndarray,
    holdout_set: set,
    tagger,
    w_tc_shell: float,
    w_reply: float,
    anneal_min: float,
    all_cal_wins: list,
    cal_doc_bytes_np: np.ndarray,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    is_speedrun: bool,
):
    """Trains one trunk (`member_idx`) end-to-end with constant 32K tok/GPU 3-stage curriculum, `SurfaceEmbedding`,
    annealed FFN dropout, sharded FP32 Hyperball-retracted SWA (gated on `cal_docs`), and `fold_surface_rows()`.
    """
    t_m0 = time.perf_counter()
    m_seed = int(args.seed) + (137 * int(member_idx))
    u_off = 0.5 * float(member_idx % 2)
    ep_off = 101 * int(member_idx)
    resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777, u_offset=u_off)

    eot_id_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
    mcfg, layer_windows = make_member_model_config(args, member_idx, ctok.vocab_size, ctok.bos_id, ctok.eos_id, eot_id)

    T_final = int(args.seq_len)
    B_final = max(world, (int(args.batch) // world) * world)
    if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
        T1 = max(128, T_final // 4)
        B1 = B_final * 2
        T2 = max(256, T_final // 2)
        B2 = B_final
        T3 = T_final
        B3 = _stage3_batch_for_layers(B_final, world, T_final, int(mcfg["layers"]))
        stages = [
            (T1, B1, float(args.stage1_end)),
            (T2, B2, float(args.stage2_end)),
            (T3, B3, 2.0),
        ]
    else:
        stages = [(T_final, B_final, 2.0)]

    max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

    def pack_fn(T_stage: int, ep: int):
        cw = min(int(args.ctx_warmup), T_stage // 4)
        return pack_epoch_sharded_bins(
            offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
            one_win_per_sess=bool(args.one_win_per_sess),
            ctx_warmup=cw,
            epoch=ep + ep_off,
            layer_windows=layer_windows,
            bos_align=bool(args.bos_align),
        )

    epoch_cache = {}
    for (T_s, _, _) in stages:
        if (T_s, 0) not in epoch_cache:
            epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

    torch.manual_seed(m_seed)
    model = M.MHGAU(mcfg).to(device)
    model.reset_parameters(m_seed)
    if surf_rows is not None:
        model.set_surface_rows(surf_rows)
    _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

    if not args.smem_ce and device.type == "cuda":
        CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
    smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if args.smem_ce else False

    opt = OZ.ShardedSplitMuonH(
        model, rank=rank, world=world,
        horizon_b2=bool(args.horizon_b2),
        mom_warm_steps=200,
    )
    if args.compile and device.type == "cuda" and member_idx == 0:
        opt.warmup_compiled_helpers()
    rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, float(mcfg["rope_theta"]), device)

    use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
    mtp_cap = min(int(args.mtp_cap), max_local_toks)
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
            fv = mtp_flat_buf[off_m:off_m + nm].view_as(p)
            mtp_flat_views.append(fv)
            p.grad = fv
            off_m += nm
        mtp_opt = torch.optim.AdamW(
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
            fused=torch.cuda.is_available(),
        )
        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=mtp_cap, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
    else:
        mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
        mtp_params = []

    w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True], dtype=torch.bool, device=device)

    from pointer import tables as _ptr_tables
    from suffix_prior import target_odds as _target_odds
    if bool(args.synth_prior):
        _can_cpu, _em_cpu = _ptr_tables(ctok, tagger.canon_lut)
        can_gpu = _can_cpu.to(device=device, dtype=torch.long)
        em_gpu = _em_cpu.to(device=device, dtype=torch.long)
        del _can_cpu, _em_cpu
    else:
        can_gpu = em_gpu = None

    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
    has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)

    ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=world
    )
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]

    depth_lr_scale = (16.0 / max(16.0, float(mcfg["layers"]))) ** 0.25
    base_scale = (512.0 / args.hidden) ** 0.5 * args.lr_mult * depth_lr_scale
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    head_works = []
    anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
    anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
    use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

    def run_step(
        batch, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
        t_frac_cur: float = 0.0, batch_mult: float = 1.0, n_seqs: int = 1, prof_tag=None,
    ):
        ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch
        do_prof = (prof_tag is not None) and (rank == 0) and (device.type == "cuda")
        if do_prof:
            ev0, ev1, ev2, ev3, ev4 = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            ev0.record()

        # Annealed FFN dropout (`ffn_dropout -> 0.0` over `[0.75, 0.90]` before cooldown/SWA)
        if args.ffn_dropout > 0.0:
            if t_frac_cur >= 0.90:
                p_drop = 0.0
            elif t_frac_cur <= 0.75:
                p_drop = float(args.ffn_dropout)
            else:
                p_drop = float(args.ffn_dropout) * (0.90 - t_frac_cur) / 0.15
            model.set_dropout(p_drop)

        if anneal_min < 0.999:
            prog = max(0.0, min(1.0, (1.0 - af_cur) / max(1e-6, 1.0 - anneal_min)))
        else:
            prog = 0.0
        af_dead = 1.0 - (1.0 - anneal_min_dead) * prog
        af_src = 1.0 - (1.0 - anneal_min_src) * prog
        w_synth_cur = args.w_args_synth - (args.w_args_synth - args.w_args) * prog
        w_copy_cur = args.w_args_copy + (args.w_args - args.w_args_copy) * prog
        val_f = valid.to(torch.float32)
        cat_l = cat_tgt.to(torch.long)
        w_lut_step = (
            af_dead * w_dead_lut
            + af_cur * w_ctx_lut
            + af_src * w_src_lut
            + w_synth_cur * w_synth_lut
            + w_copy_cur * w_copy_lut
        )
        w_tot = w_lut_step.index_select(0, cat_l) * val_f
        a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * val_f

        odds = None
        if bool(args.synth_prior) and can_gpu is not None and (t_frac_cur > 0.16 or (0 < args.max_steps <= 16 and t_frac_cur > 0.30)):
            odds = _target_odds(ids, tgt, pos_ids, can_gpu, em_gpu)
            a_mask = a_mask * (1.0 + odds)

        # Anneal HomoConj-CE to exact 0.0 by WSD cooldown (`wsd_decay = 0.78`) so final & SWA iterates are unsmoothed
        conj_decay = max(0.0, min(1.0, (float(args.wsd_decay) - t_frac_cur) / max(1e-6, float(args.wsd_decay))))
        beta_conj_cur = float(args.beta_conj_max) * conj_decay if has_conj_vocab else 0.0
        if beta_conj_cur > 1e-6:
            raw_conj = phi_lut_gpu.index_select(0, tgt)
            elig_conj = conj_cat_lut.index_select(0, cat_l) & valid
            if odds is not None:
                elig_conj = elig_conj & (a_mask <= 1.0)
            conj_tgt = torch.where(elig_conj, raw_conj, -1)
        else:
            conj_tgt = None
            beta_conj_cur = 0.0

        mtp_decay = max(0.0, min(1.0, (0.78 - t_frac_cur) / 0.16)) if t_frac_cur > 0.62 else 1.0
        lam2_cur = float(args.mtp2_weight) * mtp_decay
        lam3_cur = float(args.mtp3_weight) * mtp_decay
        mtp_active = use_mtp and (lam2_cur > 1e-6 or lam3_cur > 1e-6) and ids.numel() >= 4
        idx2 = idx3 = w2_sel = w3_sel = None
        w2_sum = torch.zeros((), dtype=torch.float32, device=device)
        w3_sum = torch.zeros((), dtype=torch.float32, device=device)
        if mtp_active:
            N_tok = ids.numel()
            m_w = mtp_cat_lut.index_select(0, cat_l) * val_f
            elig2 = valid[:-1] & valid[1:] & (m_w[1:] > 0.0)
            cand2 = torch.nonzero(elig2).reshape(-1)
            if cand2.numel() > mtp_cap:
                stride2 = max(1, cand2.numel() // mtp_cap)
                cand2 = cand2[::stride2][:mtp_cap]
            idx2 = cand2
            if idx2.numel() > 0:
                w2_sel = m_w.index_select(0, idx2 + 1)
                w2_sum = w2_sel.sum()
            if lam3_cur > 1e-6:
                elig3 = valid[:-2] & valid[1:-1] & valid[2:] & (m_w[2:] > 0.0)
                cand3 = torch.nonzero(elig3).reshape(-1)
                if cand3.numel() > mtp_cap:
                    stride3 = max(1, cand3.numel() // mtp_cap)
                    cand3 = cand3[::stride3][:mtp_cap]
                idx3 = cand3
                if idx3.numel() > 0:
                    w3_sel = m_w.index_select(0, idx3 + 2)
                    w3_sum = w3_sel.sum()

        w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if (use_ddp and world > 1) else None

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
                bf16_ffn_views=opt.bf16_ffn_views,
                w_ve_all_leaf=opt.w_ve_all_leaf,
                n_seqs=n_seqs,
            )
        else:
            h = model.hidden(
                ids, cos, sin, doc_keep, cu, mx,
                log_pos=log_pos, sink_local=sink_local,
                n_seqs=n_seqs,
            )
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
                w_cat_leaf, wo_leaf = opt.bf16_layer_views[l_idx]
                if blk.layer_type == "gau":
                    w_cat_leaf.grad = torch.cat(
                        [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                    ).to(w_cat_leaf.dtype)
                    wo_leaf.grad = blk.w_o.weight.grad.to(wo_leaf.dtype)
                else:
                    w_cat_leaf.grad = torch.cat(
                        [blk.q_proj.weight.grad, blk.k_proj.weight.grad, blk.v_proj.weight.grad, blk.g_proj.weight.grad],
                        dim=0,
                    ).to(w_cat_leaf.dtype)
                    wo_leaf.grad = blk.o_proj.weight.grad.to(wo_leaf.dtype)
                if blk.ffn is not None:
                    w_gu_leaf, w_dn_leaf = opt.bf16_ffn_views[l_idx]
                    w_gu_leaf.grad = torch.cat(
                        [blk.ffn.w_gate.weight.grad, blk.ffn.w_up.weight.grad], dim=0
                    ).to(w_gu_leaf.dtype)
                    w_dn_leaf.grad = blk.ffn.w_down.weight.grad.to(w_dn_leaf.dtype)
            if opt.w_ve_all_leaf is not None:
                opt.w_ve_all_leaf.grad = torch.cat(
                    [blk.w_ve.weight.grad for blk in model.layers], dim=0
                ).to(opt.w_ve_all_leaf.dtype)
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
                f"[prof_cuda_events M{member_idx} {prof_tag}] fwd={ev0.elapsed_time(ev1):.2f}ms "
                f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                f"opt={ev3.elapsed_time(ev4):.2f}ms tot={ev0.elapsed_time(ev4):.2f}ms",
                flush=True,
            )
        if not use_direct_leaf:
            opt.sync_fp32_to_model()
        return loss_main, st

    cur_stage_idx = 0
    cur_T, cur_B, cur_end_frac = stages[0]
    base_bt = float(max(1, cur_T * cur_B))
    cur_batch_mult = 1.0
    data_seed_m = int(args.seed) + 1000 + 19007 * int(member_idx)
    loader = StageLoader(
        toks, cats_mmap, cur_T, cur_B, rank, world, data_seed_m,
        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        start_ep=0, start_frac=0.0,
    )
    first_batch = loader.next(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    if use_ddp:
        dist.barrier()

    ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
    t_loop0 = time.perf_counter()
    if rank == 0:
        setup_m_s = t_loop0 - t_m0
        ctrl_t[0] = float(max(4.0, trunk_budget_s - setup_m_s))
    if use_ddp:
        dist.broadcast(ctrl_t, src=0)
    loop_budget_s = float(ctrl_t.item())

    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters())
        n_mtp_p = sum(p.numel() for p in mtp_params)
        grp_counts = {k: len(v) for k, v in opt.groups.items()}
        print(
            f"[trunk M{member_idx}/{n_members-1}] arch={mcfg['arch_name']} params={n_params/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
            f"muon_groups={grp_counts} pad={opt.has_padding} "
            f"FA3=({fa3_glob},{fa3_win}) smem_ce={smem_ok}(chunk={ce_chunk_eff}) "
            f"loop_budget={loop_budget_s:.1f}s stages={stages}",
            flush=True,
        )

    def _loop_elapsed_r0() -> float:
        return float(time.perf_counter() - t_loop0) if is_speedrun else float(clock.total())

    step = 0
    stage_steps = 0
    stage_start_s = 0.0
    total_tokens = 0
    stage_log = []
    elapsed_s = 0.0
    avg_dt = 0.10
    last_sync_step = 0
    last_sync_tot = 0.0
    sync_tail_s = 14.0 if is_speedrun else 24.0
    sync_stride = 16 if is_speedrun else 8
    swa_every = max(1, int(args.swa_every))

    try:
        model.train()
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
                t_frac_sched = min(1.0, est_tot / max(1.0, loop_budget_s))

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
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

            prof_tag = f"S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 20 else None
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult,
                n_seqs=max(1, cur_B // world), prof_tag=prof_tag,
            )

            if bool(args.use_swa):
                in_swa_win = (t_frac_sched >= float(args.swa_start) and (step % swa_every == 0))
                in_swa_smoke = (0 < args.max_steps <= 16 and step >= max(2, args.max_steps - 2))
                if in_swa_win or in_swa_smoke:
                    opt.swa_accumulate()

            if is_speedrun:
                go = True
            else:
                go = clock.stop()

            near_boundary = (
                step <= 4
                or (step % sync_stride == 0)
                or (not go)
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (args.max_steps == 0 and elapsed_s >= max(0.0, loop_budget_s - sync_tail_s))
            )
            if near_boundary:
                if rank == 0:
                    ctrl_t[0] = _loop_elapsed_r0()
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t.item())
                if step > last_sync_step:
                    avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                elapsed_s = new_tot
            else:
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

            if args.max_steps == 0 and elapsed_s >= loop_budget_s:
                go = False

            if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = _loop_elapsed_r0()
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                print(
                    f"[M{member_idx}] step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={tot_r0:6.1f}s wall={time.perf_counter()-t_wall0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} lr={lr_cur:.5f} "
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

            t_frac_next = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, loop_budget_s))
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if args.max_steps == 0 and not near_boundary:
                    if rank == 0:
                        ctrl_t[0] = _loop_elapsed_r0()
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t.item())
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = elapsed_s / max(1.0, loop_budget_s)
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
                        toks, cats_mmap, cur_T, cur_B, rank, world, data_seed_m,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                    )
                    if rank == 0:
                        print(
                            f"[M{member_idx} stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s wall={time.perf_counter()-t_wall0:.2f}s "
                            f"step={step} -> T={cur_T} B={cur_B} bm={cur_batch_mult:.2f}",
                            flush=True,
                        )
    finally:
        if loader is not None:
            loader.stop()
            loader = None

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_trunk_done = float(time.perf_counter() - t_loop0)

    model.set_dropout(0.0)
    model.eval()
    row_nu_final = opt.sync_fp32_to_model()

    # Gate Hyperball-Retracted FP32 SWA on unseen-repo `cal_docs`
    swa_info = {"enabled": False, "snapshots": int(getattr(opt, "_swa_count", 0))}
    if bool(args.use_swa) and int(getattr(opt, "_swa_count", 0)) >= 2 and len(all_cal_wins) > 0:
        fin_bpb = eval_single_trunk_bpb(
            model, ctok, all_cal_wins, cal_doc_bytes_np, T_final, device, rank, world, use_ddp
        )
        row_nu_swa = opt.swa_apply(retract_muon=True)
        swa_bpb = eval_single_trunk_bpb(
            model, ctok, all_cal_wins, cal_doc_bytes_np, T_final, device, rank, world, use_ddp
        )
        if swa_bpb <= fin_bpb + 1e-7 and row_nu_swa is not None:
            row_nu_final = row_nu_swa
            swa_info = {
                "enabled": True,
                "snapshots": int(opt._swa_count),
                "fin_bpb": round(fin_bpb, 6),
                "swa_bpb": round(swa_bpb, 6),
                "gain_bpb": round(fin_bpb - swa_bpb, 6),
            }
        else:
            row_nu_rest = opt.swa_restore()
            if row_nu_rest is not None:
                row_nu_final = row_nu_rest
            swa_info = {
                "enabled": False,
                "snapshots": int(opt._swa_count),
                "fin_bpb": round(fin_bpb, 6),
                "swa_bpb": round(swa_bpb, 6),
            }
        if rank == 0:
            print(f"[M{member_idx} swa] {swa_info}", flush=True)

    # Fold 4-channel `SurfaceEmbedding` bit-exactly into `embed.weight` (`0` extra params, `0` scoring cost!)
    model.fold_surface_rows()
    model.mark_weights_dirty()

    head_fisher = build_head_fisher_precond(
        row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
    )
    del ce_ws, opt
    if mtp_ws is not None:
        del mtp_ws, mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views
    del epoch_cache
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {
        "member": member_idx,
        "arch_name": mcfg["arch_name"],
        "steps": step,
        "total_tokens": int(total_tokens),
        "loop_s": round(t_trunk_done, 2),
        "mean_step_s": round(t_trunk_done / max(1, step), 5),
        "tokens_per_s": int(round(total_tokens / max(1e-6, t_trunk_done))),
        "stages": stage_log,
        "swa": swa_info,
    }
    return model, mcfg, head_fisher, summary


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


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
            dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=240))
        else:
            dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=240))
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

        # 0. Peak `(T_max, B_loc_max)` preflight check BEFORE spending ~40s on CPU BPE fit + retokenization!
        run_peak_preflight(args, device, rank, world, use_ddp)
        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()

        train_dir = os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)

        # 1. Start async streaming metadata scan on rank 0 BEFORE BPE fit + parallel retok
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

        pre_hold_src = set()
        if len(src_offs) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(len(src_offs), size=min(128, len(src_offs) // 8), replace=False)
            pre_hold_src = set(int(x) for x in cand_pool)

        # 2. Fit IsoHomoCopyTikTok BPE (`V=32,768`, `3600 x 4K` + `10% <tool_call>`) strictly on `--data/train`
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

        # 3. Multi-rank parallel corpus re-tokenization + 9-category transducer-canonicalized pre-tagging
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join overlapped metadata scan + Disjoint Unseen-Repo `oof_docs` & `cal_docs` + Within-Repo PPS
        smoke_mode = 0 < args.max_steps <= 16
        if rank == 0:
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
            want_oof = int(args.oof_docs) if (args.use_pointer or args.use_rendercopy) else 0
            want_cal = max(int(args.cal_docs), int(args.dyn_holdout_docs) if args.dyn_eval else 0)
            if smoke_mode:
                want_oof = min(want_oof, max(4, len(offs) // 24))
                want_cal = min(want_cal, max(3, len(offs) // 32))
            max_hold = max(0, len(offs) // 6)
            tot_want = min(want_oof + want_cal, max_hold)
            picked = pick_unseen_holdout_docs(offs, meta, prompt_hashes, tot_want, args.seed, args.seq_len)
            n_cal_eff = min(want_cal, max(1, len(picked) // 3)) if len(picked) >= 3 else len(picked)
            cal_docs = sorted(picked[:n_cal_eff])
            oof_docs = sorted(picked[n_cal_eff:])
            holdout_set = set(cal_docs) | set(oof_docs)

            p_inc, repo_ids, sel_stats = compute_selection_plan(
                offs, meta, prompt_hashes, holdout_set,
                T=args.seq_len,
                one_win_per_sess=bool(args.one_win_per_sess),
                tier_a_frac=args.tier_a_frac,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
            )
            plan_pkg = (
                sess_hashes, shard_of, n_prompts, eff_shards,
                oof_docs, cal_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err,
            )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            sess_hashes, shard_of, n_prompts, eff_shards,
            oof_docs, cal_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err,
        ) = plan_pkg
        holdout_set = set(cal_docs) | set(oof_docs)

        cal_texts = []
        for d_i in cal_docs:
            src_i = int(doc_indices[d_i])
            slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
            s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
            cal_texts.append(s_txt)

        all_cal_wins, cal_doc_bytes_np = build_lpt_cal_windows(
            cal_texts,
            ctok,
            bos_align=bool(args.bos_align),
            seq_len=int(args.seq_len),
            min_doc_toks=max(64, int(args.dyn_chunk)),
            smoke_mode=smoke_mode,
        )

        # Build compile-away 4-channel `SurfaceEmbedding` row lookup table (`[V, 3]`)
        if bool(args.use_surface_emb):
            special_ids = list(ctok.special_tokens.values())
            surf_rows = LX.surface_rows(ctok.pb, tagger.canon_lut, specials=special_ids)
        else:
            surf_rows = None

        is_speedrun = os.environ.get("NANOTB_MODE") == "speedrun"
        n_members = max(1, min(2, int(args.ensemble_mode)))
        ctrl_b = torch.zeros(1, dtype=torch.float32, device=device)
        t_setup_done = time.perf_counter()
        if is_speedrun:
            raw_env_b = float(os.environ.get("NANOTB_BUDGET_SECONDS", "9000.0"))
            wall_target = float(args.target_train_wall) if args.target_train_wall > 0 else max(60.0, raw_env_b - 240.0)
            wall_target = min(wall_target, max(30.0, raw_env_b - 180.0))
            if rank == 0:
                setup_s = t_setup_done - t_wall0
                post_reserve_s = min(140.0, max(16.0, 0.10 * wall_target))
                rem_trunks_s = max(12.0, wall_target - setup_s - post_reserve_s)
                ctrl_b[0] = float(rem_trunks_s)
            if use_ddp:
                dist.broadcast(ctrl_b, src=0)
            trunks_total_budget_s = float(ctrl_b.item())
        else:
            clock.init(args.out)
            trunks_total_budget_s = max(12.0, float(clock.budget_seconds()) - 60.0)

        if rank == 0:
            print(
                f"[setup] mode={'speedrun' if is_speedrun else 'clocked'} setup_wall={t_setup_done-t_wall0:.1f}s "
                f"trunks_budget={trunks_total_budget_s:.1f}s n_members={n_members} surface_emb={bool(args.use_surface_emb)} "
                f"tok_fit={t_tok_fit:.1f}s retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"oof_docs={len(oof_docs)} cal_docs={len(cal_docs)}(wins={len(all_cal_wins)}) sel={sel_stats}",
                flush=True,
            )

        # 5. Train 1 or 2 Orthogonal Trunks Sequentially (each getting its exact share of remaining trunk wall budget)
        models = []
        mcfgs = []
        head_fishers = []
        trunk_summaries = []
        t_trunks0 = time.perf_counter()
        for m_idx in range(n_members):
            if rank == 0:
                used_trunks_s = time.perf_counter() - t_trunks0
                rem_s = max(6.0, trunks_total_budget_s - used_trunks_s)
                if n_members == 2 and m_idx == 0:
                    ctrl_b[0] = float(rem_s * 0.47)
                else:
                    ctrl_b[0] = float(rem_s / float(n_members - m_idx))
            if use_ddp:
                dist.broadcast(ctrl_b, src=0)
            m_budget_s = float(ctrl_b.item())

            m_trained, m_cfg, m_fisher, m_sum = train_single_trunk(
                member_idx=m_idx,
                n_members=n_members,
                trunk_budget_s=m_budget_s,
                t_wall0=t_wall0,
                args=args,
                ctok=ctok,
                surf_rows=surf_rows,
                toks=toks,
                cats_mmap=cats_mmap,
                offs=offs,
                shard_of=shard_of,
                eff_shards=eff_shards,
                sess_hashes=sess_hashes,
                p_inc=p_inc,
                repo_ids=repo_ids,
                holdout_set=holdout_set,
                tagger=tagger,
                w_tc_shell=w_tc_shell,
                w_reply=w_reply,
                anneal_min=anneal_min,
                all_cal_wins=all_cal_wins,
                cal_doc_bytes_np=cal_doc_bytes_np,
                device=device,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                is_speedrun=is_speedrun,
            )
            models.append(m_trained)
            mcfgs.append(m_cfg)
            head_fishers.append(m_fisher)
            trunk_summaries.append(m_sum)

        init_weights = [1.0 / float(n_members)] * n_members

        # 6. Fit 2-Stage Wolpert OOF `DualSessionPointer5V` conditioned on `[h_0, h_1]` (gated on `cal_docs`)
        if bool(args.use_pointer):
            pointer, ptr_info = FP.fit(
                models=models,
                member_weights=init_weights,
                ctok=ctok,
                toks=toks,
                cats=cats_mmap,
                offs=offs,
                tagger=tagger,
                rank=rank,
                world=world,
                seed=args.seed,
                oof_docs=oof_docs,
                cal_docs=cal_docs,
                out_dir=args.out,
                smoke_mode=smoke_mode,
            )
        else:
            pointer, ptr_info = None, {"enabled": False, "status": "disabled"}

        # 7. Fit `<eos>`-Safe `RenderCopyV2` Bonus MLP post-pointer on `oof_docs` (gated on `cal_docs`)
        if bool(args.use_rendercopy):
            rc_bonus, rc_info = fit_rendercopy_bonus(
                models=models,
                member_weights=init_weights,
                pointer=pointer,
                ctok=ctok,
                toks=toks,
                cats=cats_mmap,
                offs=offs,
                oof_docs=oof_docs,
                cal_docs=cal_docs,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                seed=args.seed,
                out_dir=args.out,
                smoke_mode=smoke_mode,
            )
        else:
            rc_bonus, rc_info = None, {"enabled": False, "status": "disabled"}

        # 8. LPT-Balanced Ensemble Weight Optimization + Post-Pointer Per-Trunk 3TS `DynEval` Calibration
        member_weights, dyn_cfg, dyn_info = calibrate_ensemble_and_dyneval(
            models=models,
            ctok=ctok,
            head_fishers=head_fishers,
            pointer=pointer,
            rc_bonus=rc_bonus,
            all_cal_wins=all_cal_wins,
            doc_bytes_np=cal_doc_bytes_np,
            seq_len=int(args.seq_len),
            dyn_chunk=int(args.dyn_chunk),
            device=device,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            enable_dyn=bool(args.dyn_eval),
            smoke_mode=smoke_mode,
        )

        # Tear down DDP cleanly BEFORE rank-0-only checkpoint disk I/O (`KNOWN_FAILURES.draft.md` #2)
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        _cleanup_retok_dir(retok_tmp_dir, rank)
        retok_tmp_dir = None

        # 9. Save Complete Self-Contained Ensemble / Single-Trunk Checkpoint
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            members_out = []
            for m_idx, (m_obj, m_cfg, m_fsh, m_w) in enumerate(zip(models, mcfgs, head_fishers, member_weights)):
                m_file = "model.pt" if n_members == 1 else f"model_{m_idx}.pt"
                f_file = "head_fisher.pt" if n_members == 1 else f"head_fisher_{m_idx}.pt"
                torch.save(m_obj.state_dict(), os.path.join(args.out, m_file))
                torch.save(m_fsh.cpu(), os.path.join(args.out, f_file))
                members_out.append({
                    "config": m_cfg,
                    "weight": float(m_w),
                    "file": m_file,
                    "fisher_file": f_file,
                })

            tot_steps = sum(s["steps"] for s in trunk_summaries)
            tot_toks = sum(s["total_tokens"] for s in trunk_summaries)
            wall_done = time.perf_counter() - t_wall0
            cfg_out = {
                "model": mcfgs[0],
                "members": members_out,
                "tokenizer_path": tok_src_path,
                "pointer": ptr_info,
                "rendercopy": rc_info,
                "dyn_eval": dyn_cfg,
                "train_summary": {
                    "ensemble_mode": n_members,
                    "trunks": trunk_summaries,
                    "total_steps": int(tot_steps),
                    "total_tokens": int(tot_toks),
                    "wall_s": round(wall_done, 2),
                    "surface_emb": bool(args.use_surface_emb),
                    "triton_trunk": bool(M.TK._HAS_TRITON),
                    "conj_stats": tagger.conj_stats,
                    "selection": sel_stats,
                    "pointer_cal": ptr_info,
                    "rendercopy_cal": rc_info,
                    "dyn_calibration": dyn_info,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] members={n_members} tot_steps={tot_steps} tot_toks={tot_toks/1e9:.3f}B "
                f"wall={wall_done:.1f}s weights={member_weights} ptr={ptr_info.get('enabled')} "
                f"rc={rc_info.get('enabled')} dyn={dyn_info.get('status')} cau={dyn_info.get('causal_max_diff')}",
                flush=True,
            )
        _run_ok = True
    finally:
        if torch.cuda.is_available() and device.type == "cuda":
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
