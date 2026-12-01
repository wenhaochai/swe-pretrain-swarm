"""Heterogeneous 2-Member (`16L Wide-SwiGLU 352M + 24L Deep-Context 420M = 772M` active params) Speedrun Trainer:
- Shift-Invariant Escape-Homomorphic SuperBPE (`ISO_HOMO_COPY_BPE_PAT`, `V=32,768`, `100` escape-conjugate entries + `410` gutter merges)
- Offline FA3 + Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Inter-Layer Fused IsoCTW U-GAU
- Per-Member Native-32K Progressive Context (`16K x 16 -> 32K x 8 -> 32K x 16` M0, `16K x 16 -> 32K x 8` M1) + Clock-WSD
- Zero-Padding 2-Bucket ZeRO-1 `ShardedSplitMuonH` + Uniform Hyperball-SWA
- 3-Way Unseen (`96 Ptr + 96 OOF + 48 Holdout`) Wolpert Stacking (`DualSessionPointer5V` + `RenderCopyV2` + `1/m`-Calibrated 2TS/3TS TTA)
"""
import os

# Per-rank isolated /tmp JIT caches + offline HF Hub BEFORE `import torch` / `triton`
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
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
import socket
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

torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config, "recompile_limit", 8)))
if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
    torch._dynamo.config.accumulated_recompile_limit = max(
        256, int(getattr(torch._dynamo.config, "accumulated_recompile_limit", 64))
    )

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import bpb
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes
import calibrate_ens as CE_ENS
import cuda_kernels as CK
import model as M
import optim_zero1 as OZ
import pointer_v2 as PV2
import suffix_prior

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
    ap.add_argument("--num_members", type=int, default=2)
    ap.add_argument("--member0_share", type=float, default=0.475)
    ap.add_argument("--smoke_tiny_arch", type=int, default=0)
    ap.add_argument("--skip_preflight", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=0.92)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--embed_wd", type=float, default=0.03)
    ap.add_argument("--emb_drop_max", type=float, default=0.03)
    ap.add_argument("--eng_drop_max", type=float, default=0.0)
    # Optional Owner-Sharded 4-Head Canonical Engram + Optional Synthesis Discount (disabled: pure dense trunks + category CE)
    ap.add_argument("--use_engram", type=int, default=0)
    ap.add_argument("--engram_buckets", type=int, default=524288)
    ap.add_argument("--engram_heads", type=int, default=4)
    ap.add_argument("--engram_dim", type=int, default=256)
    ap.add_argument("--engram_gate_groups", type=int, default=16)
    ap.add_argument("--engram_lr_mult", type=float, default=5.0)
    ap.add_argument("--use_lexical_embed", type=int, default=0)
    ap.add_argument("--use_synth_discount", type=int, default=0)
    ap.add_argument("--tail_swa_uniform", type=int, default=1)
    ap.add_argument("--tail_ema_decay", type=float, default=0.996)
    ap.add_argument("--tail_ema_start", type=float, default=0.82)
    # Per-Member Native-32K Progressive Context (`16K x 16 -> 32K x 8 -> 32K x 16` M0, `16K x 16 -> 32K x 8` M1) + Clock-WSD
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
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD + 3-Way Disjoint 240-Doc Split (`96 Ptr + 96 OOF + 48 Holdout`)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_m0", type=float, default=0.75)
    ap.add_argument("--tier_a_m1", type=float, default=0.78)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=180.0)
    ap.add_argument("--ptr_unseen_docs", type=int, default=96)
    ap.add_argument("--oof_docs", type=int, default=96)
    ap.add_argument("--holdout_docs", type=int, default=48)
    ap.add_argument("--ptr_train_docs", type=int, default=96)
    # ISO_HOMO_COPY_BPE_PAT Repo-Stratified BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=150.0)
    # 9-Category Transducer-Canonicalized Copy/Hindsight Weights + HomoConj-CE + TF-MTP-{2,3}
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
    # 396-CTA Branchless Pure-BF16 SMEM CE + 6h Wall-Clock Controller (`20,750s` leaves `850s` margin on `21,600s` slot)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--dyn_eval", type=int, default=1)
    ap.add_argument("--enable_rendercopy", type=int, default=1)
    ap.add_argument("--enable_pointer", type=int, default=1)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--target_train_wall", type=float, default=20750.0)
    ap.add_argument("--post_reserve_s", type=float, default=460.0)
    ap.add_argument("--save_reserve_s", type=float, default=75.0)
    ap.add_argument("--train_seconds", type=float, default=0.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--max_docs", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=100)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


# ----------------------------------------------- async streaming metadata scanner (overlapped with preflight + BPE + retok)
_META_WORKER_CODE = r"""
import json, re, sys, time, zlib

path, out_path, max_docs, timeout_s = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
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
    done = False
    for chunk in iter_chunks(path):
        if done:
            break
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
                        if max_docs > 0 and len(rows) >= max_docs:
                            done = True
                            hdr_buf.clear()
                            break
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
                        if max_docs > 0 and len(rows) >= max_docs:
                            done = True
                            hdr_buf.clear()
                            break
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    break
    if hdr_buf and not done:
        emit_hdr(bytes(hdr_buf))
else:
    line_buf = bytearray()
    done = False
    for chunk in iter_chunks(path):
        if done:
            break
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
                if max_docs > 0 and len(rows) >= max_docs:
                    done = True
                    break
            pos = nl + 1
    if line_buf and not done:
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
    """Rank-0 child-process streaming metadata scanner (`-I` isolated) overlapped with preflight + BPE + retok."""

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 100.0):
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
                [sys.executable, "-I", "-c", _META_WORKER_CODE, path, self._tmp_path, str(self.expected_n), str(self.timeout_s)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def _find_source(self):
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(self.split_dir, fn)
            if os.path.isfile(p):
                return p
        return None

    def poll_done(self) -> bool:
        return (self._proc is None) or (self._proc.poll() is not None)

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


# ----------------------------------------------------------------------- CopyTikTok fitting (returning BPE-used doc set)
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
    """Fast byte-exact decoder for `/data/train/tokens.bin` + `tokenizer.json`."""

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
    pat_str: str = M.BIJ_QUOTE_SUPER_PAT,
    slice_toks: int = 4096,
    max_mb: float = 40.0,
    tc_frac: float = 0.10,
):
    """Fits lossless `BIJ_QUOTE_SUPER_PAT` byte-level BPE on `--data/train` ONLY and returns `(ctok, used_src_doc_set)`
    so `pick_unseen_holdout_docs` strictly excludes every document touched during BPE fitting (`zero` BPE leakage).
    """
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    n_total = len(src_offs)
    # Leave at least half the corpus untouched on tiny `--max_docs` runs so unseen OOF+Holdout split stays 100% BPE-disjoint
    n_fit = min(max(4, n_total // 2), max(4, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)

    raw_budget = int(max(4.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(512, int(slice_toks))

    cand_n = min(max(4, (n_total * 2) // 3), max(n_fit, int(n_fit * 2)))
    cand_idxs = [int(ci) for ci in rng.choice(n_total, size=cand_n, replace=False)]

    texts = []
    used_src_docs = set()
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
            used_src_docs.add(int(idx))
            raw_bytes += len(s)
            if (len(texts) >= n_fit or raw_bytes >= raw_budget) and len(texts) >= min(64, n_fit):
                break
        elif len(overflow) < n_fit:
            overflow.append((int(idx), s))

    if raw_bytes < raw_budget and len(texts) < n_fit and overflow:
        for idx, s in overflow:
            texts.append(s)
            used_src_docs.add(int(idx))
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
    return ctok, used_src_docs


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
):
    """Re-tokenizes `--data/train` across all DDP ranks in parallel into a shared `np.uint16` memmap."""
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    if rank == 0:
        if 0 < args.max_steps <= 16 and args.seq_len < 8192 and args.max_docs == 0:
            n_use = min(n_total, max(96, args.max_steps * args.batch * 10))
            cal_mb_s = 0.0
        elif args.max_docs > 0:
            n_use = min(n_total, int(args.max_docs))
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
        est_u16_bytes = int(int(src_offs[n_use - 1, 1]) * 2.3) if n_use > 0 else (1 << 20)
        tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
        meta = [tmp_dir, int(n_use), float(cal_mb_s)]
    else:
        meta = [None, 0, 0.0]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    tmp_dir, n_use, cal_mb_s = meta[0], int(meta[1]), float(meta[2])

    doc_indices = (
        np.arange(n_use, dtype=np.int64)
        if args.max_docs > 0
        else (
            np.linspace(0, n_total - 1, n_use, dtype=np.int64)
            if n_use < n_total
            else np.arange(n_total, dtype=np.int64)
        )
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


def load_source_tokens(split_dir: str, max_docs: int = 0):
    toks = np.memmap(os.path.join(split_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    off = np.load(os.path.join(split_dir, "offsets.npy"))
    if max_docs > 0 and len(off) > max_docs:
        off = off[:int(max_docs)].copy()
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


# ---------------------- Within-Repo PPS + Golden-Ratio Epoch Resampler + Zero-Leakage Unseen Split + 1-Win Serpentine FFD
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


def pick_unseen_holdout_docs(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    k_holdout: int,
    seed: int,
    seq_len: int,
    exclude_doc_set=None,
):
    """Picks up to `k_holdout` singleton-repo (or singleton-prompt) sessions strictly from `--data/train`,
    strictly excluding `exclude_doc_set` (every document decoded during BPE fitting -> `0` BPE leakage).
    Returns deterministic shuffled list (NOT index-sorted) so `[:n_oof]` and `[n_oof:]` are IID strata.
    """
    n = len(offs)
    if k_holdout <= 0 or n < 8:
        return []
    excl = set(exclude_doc_set) if exclude_doc_set else set()
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(256, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.92))))

    if meta is not None:
        _, repos, _ = meta
        rc = collections.Counter(r for r in repos if r)
        singletons = [
            i for i in range(n)
            if (i not in excl) and repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l
        ]
    else:
        singletons = []

    seen_s = set(singletons)
    if len(singletons) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        extra = [
            i for i in range(n)
            if (i not in excl) and (i not in seen_s) and pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l
        ]
        singletons.extend(extra)
        seen_s.update(extra)
    if len(singletons) < k_holdout:
        extra2 = [i for i in range(n) if (i not in excl) and (i not in seen_s) and lens[i] >= min_l]
        singletons.extend(extra2)
        seen_s.update(extra2)
    if len(singletons) < k_holdout:
        extra3 = [i for i in range(n) if (i not in seen_s) and lens[i] >= 128]
        singletons.extend(extra3)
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
        "n_unseen": int(is_hold.sum()),
        "tier_a_frac": round(float(tier_a_frac), 4),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(float(np.sum(p_inc.astype(np.float64) * eff_L_train)) / 1e9, 4),
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "n_repos_tot": int(n_repos),
    }
    return p_inc, repo_ids, stats


class GoldenEpochResampler:
    """Golden-Ratio Antithetic Cross-Epoch Systematic PPS Sampler (strictly excluding `holdout_set`)."""

    PHI = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int):
        self.N = len(p_inc)
        by_repo = collections.defaultdict(list)
        for i in range(self.N):
            if i not in holdout_set and p_inc[i] > 0.0:
                by_repo[int(repo_ids[i])].append(i)
        rng = np.random.default_rng((seed, 161803))
        order = []
        for rid in sorted(by_repo.keys()):
            grp = by_repo[rid]
            if len(grp) > 1:
                rng.shuffle(grp)
            order.extend(grp)
        self.order = np.asarray(order, dtype=np.int64)
        self.probs = p_inc[self.order].astype(np.float64) if len(self.order) else np.zeros(0, dtype=np.float64)
        self.cum = np.cumsum(self.probs)
        self.u0 = float(rng.random())

    def sample_mask(self, epoch: int) -> np.ndarray:
        mask = np.zeros(self.N, dtype=bool)
        if len(self.order) == 0 or self.cum[-1] <= 0.0:
            return mask
        tot = float(self.cum[-1])
        k = int(round(tot))
        if k <= 0:
            return mask
        u = (self.u0 + int(epoch) * self.PHI) % 1.0
        pts = (np.arange(k, dtype=np.float64) + u) * (tot / float(k))
        idx = np.clip(np.searchsorted(self.cum, pts, side="right"), 0, len(self.order) - 1)
        mask[self.order[idx]] = True
        return mask


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
):
    PHI_U64 = 11400714819323198485
    MASK64 = 0xFFFFFFFFFFFFFFFF
    stride = max(1, T // 2)
    cw = max(0, min(int(ctx_warmup), T // 2))
    short_segs = []
    full_bins = []

    for s_idx in sess_indices:
        s_i = int(s_idx)
        slo, shi = int(offs[s_i, 0]), int(offs[s_i, 1])
        L = shi - slo
        if L <= 2:
            continue
        if L <= T:
            short_segs.append((s_i, slo, shi, 0))
        elif one_win_per_sess:
            max_st = L - T
            h = int(sess_hashes[s_i]) if sess_hashes is not None else ((s_i + 1) * 6364136223846793005 & MASK64)
            u = (((h + int(epoch) * PHI_U64) & MASK64) / 18446744073709551616.0)
            n_wins = 1 + (max_st + stride - 1) // stride
            w_choice = int(u * n_wins)
            if w_choice == 0 or max_st <= 0:
                full_bins.append([(s_i, slo, slo + T, 0)])
            else:
                st = min(max_st, int(round((w_choice / max(1, n_wins - 1)) * max_st)))
                sf = cw if st > 0 else 0
                full_bins.append([(s_i, slo + st, slo + st + T, sf)])
        else:
            pos = 0
            while pos < L:
                end = min(L, pos + T)
                seg_l = end - pos
                sf = cw if pos > 0 else 0
                if seg_l == T:
                    full_bins.append([(s_i, slo + pos, slo + end, sf)])
                elif seg_l > sf + 4:
                    short_segs.append((s_i, slo + pos, slo + end, sf))
                if end >= L:
                    break
                pos += stride

    short_segs.sort(key=lambda x: x[2] - x[1], reverse=True)
    packed_bins = []
    heap = []  # `(used_tokens, bin_idx)`
    for seg in short_segs:
        seg_len = seg[2] - seg[1]
        if heap and heap[0][0] + seg_len <= T:
            used, b_idx = heapq.heappop(heap)
            packed_bins[b_idx].append(seg)
            new_used = used + seg_len
            if new_used + 16 <= T:
                heapq.heappush(heap, (new_used, b_idx))
        else:
            b_idx = len(packed_bins)
            packed_bins.append([seg])
            if seg_len + 16 <= T:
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
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` with Guaranteed Clean Thread Join."""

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
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        if self._thr is not None:
            self._thr.join(timeout=5.0)
            self._thr = None
        if torch.cuda.is_available() and self._in_flight_slot is not None:
            sl = self._slots[self._in_flight_slot]
            if sl["evt"] is not None:
                sl["evt"].synchronize()
            self._in_flight_slot = None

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
            try:
                self.q.put(exc, timeout=0.5)
            except Exception:
                pass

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


def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 40,
    wsd_decay: float = 0.28,
    min_lr_frac: float = 0.02,
    anneal_start: float = 0.70,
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


def build_member_stages(args, world: int, member_idx: int = 0):
    """Per-member Native-32K progressive context on 8xH100:
      - Member 0 (`16L`, `mlp=3072`, ~357M): `[(16K, 16, 0.20), (32K, 8, 0.70), (32K, 16, 2.0)]`
        (preflight auto-caps Stage 3 to `(32K, 8, 2.0)` if `peak_gb > 70.0` or OOM).
      - Member 1 (`24L`, `mlp=2048`, ~425M): `[(16K, 16, 0.20), (32K, 8, 2.0)]`
        (`N_local = 32,768` constant across the entire run -> ~44 GiB peak VRAM, zero Stage-3 loader restart).
    """
    T_final = int(args.seq_len)
    B_final = max(world, (int(args.batch) // world) * world)
    if args.prog_3stage and T_final >= 256 and (args.max_steps == 0 or args.max_steps >= 3):
        T1 = max(64, T_final // 2)
        B1 = B_final * 2
        if int(member_idx) == 0:
            return [
                (T1, B1, float(args.stage1_end)),
                (T_final, B_final, float(args.stage2_end)),
                (T_final, B_final * 2, 2.0),
            ]
        return [
            (T1, B1, float(args.stage1_end)),
            (T_final, B_final, 2.0),
        ]
    return [(T_final, B_final, 2.0)]


def build_stages(args, world: int):
    return build_member_stages(args, world, member_idx=0)


def build_member_configs(args, vocab_size: int, bos_id: int, eos_id: int, eot_id: int):
    T_final = int(args.seq_len)
    if args.smoke_tiny_arch:
        m0 = dict(
            M.MEMBER_0_CONFIG,
            vocab=vocab_size,
            bos_id=bos_id,
            eos_id=eos_id,
            eot_id=eot_id,
            seq_len=T_final,
            hidden=128,
            mlp_dim=256,
            layers=4,
            heads=4,
            kv_heads=4,
            head_dim=32,
            rope_dim=16,
            window_schedule=[128, 256, 128, -1],
            use_engram=bool(args.use_engram),
            engram_buckets=1024,
            engram_heads=4,
            engram_dim=64,
            engram_gate_groups=4,
            engram_salt=0,
            use_lexical_embed=bool(args.use_lexical_embed),
        )
        m1 = dict(
            m0,
            mlp_dim=192,
            layers=6,
            window_schedule=[128, 256, -1],
            rope_theta=500000.0,
            engram_salt=1,
        )
    else:
        m0 = dict(
            M.MEMBER_0_CONFIG,
            vocab=vocab_size,
            bos_id=bos_id,
            eos_id=eos_id,
            eot_id=eot_id,
            seq_len=T_final,
            window_schedule=list(M.MEMBER_0_CONFIG["window_schedule"]),
            holo_gammas=list(M.MEMBER_0_CONFIG["holo_gammas"]),
            use_engram=bool(args.use_engram),
            engram_buckets=int(args.engram_buckets),
            engram_heads=int(args.engram_heads),
            engram_dim=int(args.engram_dim),
            engram_gate_groups=int(args.engram_gate_groups),
            engram_salt=0,
            use_lexical_embed=bool(args.use_lexical_embed),
        )
        m1 = dict(
            M.MEMBER_1_CONFIG,
            vocab=vocab_size,
            bos_id=bos_id,
            eos_id=eos_id,
            eot_id=eot_id,
            seq_len=T_final,
            window_schedule=list(M.MEMBER_1_CONFIG["window_schedule"]),
            holo_gammas=list(M.MEMBER_1_CONFIG["holo_gammas"]),
            use_engram=bool(args.use_engram),
            engram_buckets=int(args.engram_buckets),
            engram_heads=int(args.engram_heads),
            engram_dim=int(args.engram_dim),
            engram_gate_groups=int(args.engram_gate_groups),
            engram_salt=1,
            use_lexical_embed=bool(args.use_lexical_embed),
        )
    return [m0] if int(args.num_members) <= 1 else [m0, m1]


def extract_layer_windows(mcfg: dict):
    L = int(mcfg["layers"])
    sched = mcfg.get("window_schedule")
    out = []
    for l_i in range(L):
        if sched:
            w_raw = int(sched[l_i % len(sched)])
            out.append(-1 if (w_raw < 0 or l_i == L - 1) else w_raw)
        else:
            pat = str(mcfg.get("window_pattern", "SSSL")).upper()
            is_long = (pat[l_i % len(pat)] == "L") or (l_i == L - 1)
            out.append(-1 if is_long else int(mcfg.get("short_window", 2048)))
    return out


def run_gpu_preflight(args, member_stages_list, rank: int, world: int, use_ddp: bool, device: torch.device):
    """Mandatory Preflight Guard #7: verify offline FA3 + run 1 full synthetic fwd+bwd+step at peak `(T_max, B_max)`
    for every distinct member architecture BEFORE CPU BPE fitting & retokenization.
    Automatically caps Stage 3 batch size if `peak_gb > 70.0` or OOM on any rank.
    """
    if device.type != "cuda" or args.skip_preflight:
        return []
    t0 = time.perf_counter()
    V = int(args.target_vocab)
    bos_id = max(0, V - 11)
    eos_id = max(1, V - 10)
    eot_id = max(2, V - 8)
    cfgs = build_member_configs(args, V, bos_id, eos_id, eot_id)
    _, fa3_glob, fa3_win = M.get_fa3_caps(cfgs[0]["heads"], cfgs[0]["kv_heads"], cfgs[0]["head_dim"])
    if not (fa3_glob and fa3_win):
        raise RuntimeError(f"Offline FlashAttention-3 kernel required on CUDA (got glob={fa3_glob}, win={fa3_win})")

    if args.compile:
        OZ.compile_optim_helpers()
    if not args.smem_ce:
        CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), V)] = None
    else:
        CK.verify_dense_bf16_ce(V, cfgs[0]["hidden"], device)

    preflight_stats = []

    def _probe_member_peak(m_idx: int, mcfg: dict, T_pk: int, B_pk: int) -> tuple:
        bl_pk = max(1, B_pk // world)
        N_loc = bl_pk * T_pk
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        m_pre = opt_pre = eng_pre = ce_ws_pre = None
        ids = cu = pos_ids = doc_keep = tgt = valid = w_tot = a_mask = None
        rcos = rsin = cos = sin = log_pos = sink_local = h = loss_p = None
        ok_local = 1
        peak_gb = 0.0
        try:
            m_pre = M.MHGAU(mcfg).to(device)
            opt_pre = OZ.ShardedSplitMuonH(
                m_pre, rank=rank, world=world, horizon_b2=bool(args.horizon_b2), mom_warm_steps=200, embed_wd=args.embed_wd
            )
            eng_pre = OZ.SparseLazyEngramOptimizer(m_pre, rank=rank, world=world) if m_pre.use_engram else None
            if args.compile:
                opt_pre.warmup_compiled_helpers()
            ce_ws_pre = CK.DenseBF16CEWorkspace(
                chunk=min(int(args.ce_chunk), N_loc), vocab=V, hidden=mcfg["hidden"], device=device, world=world
            )
            g = torch.Generator(device="cpu").manual_seed(9100 + m_idx * 100 + rank)
            ids_2d = torch.randint(0, max(4, V - 16), (bl_pk, T_pk), generator=g, dtype=torch.long).numpy()
            if T_pk >= 256:
                ids_2d[:, T_pk // 2] = eos_id
            cu_np, mx, pos_np, dk_np = M.doc_boundaries_and_pos_np(ids_2d, eos_id=eos_id)
            ids = torch.from_numpy(ids_2d.reshape(-1)).to(device=device, dtype=torch.long)
            cu = torch.from_numpy(cu_np).to(device=device, dtype=torch.int32)
            pos_ids = torch.from_numpy(pos_np).to(device=device, dtype=torch.long)
            doc_keep = torch.from_numpy(dk_np).to(device=device, dtype=torch.bool)
            tgt = torch.roll(ids, -1, dims=0)
            valid = doc_keep.clone()
            valid[-1] = False
            w_tot = valid.to(torch.float32)
            a_mask = valid.to(torch.float32)
            w_sum = w_tot.sum()
            w_work = dist.all_reduce(w_sum, op=dist.ReduceOp.AVG, async_op=True) if (use_ddp and world > 1) else None

            rcos, rsin = M.rope_tables(T_pk, mcfg["rope_dim"], mcfg["rope_theta"], device)
            cos = rcos.index_select(0, pos_ids)
            sin = rsin.index_select(0, pos_ids)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids == eot_id)
            opt_pre.zero_grads()
            h_works = []
            h = m_pre.hidden(
                ids, cos, sin, doc_keep, cu, mx,
                log_pos=log_pos, sink_local=sink_local,
                bf16_layer_views=opt_pre.bf16_layer_views,
                w_ve_all_leaf=opt_pre.w_ve_all_leaf,
            )
            loss_p = CK.FusedDenseBF16CE.apply(
                h, opt_pre.head_act, tgt, w_tot, a_mask,
                w_sum, w_work, 1.0, ce_ws_pre, opt_pre.g_head_sh, h_works, None,
                None, 0.0, True,
            )
            loss_p.backward()
            opt_pre.step(1e-4, 4e-5, ce_ws_pre.gW_fp32_pad, h_works, mom_cd_frac=0.0, batch_mult=1.0)
            if eng_pre is not None:
                eng_pre.step(2e-4)
            torch.cuda.synchronize(device)
            peak_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        except torch.cuda.OutOfMemoryError:
            ok_local = 0
            peak_gb = 80.0
        finally:
            del loss_p, h, ids, cu, pos_ids, doc_keep, tgt, valid, w_tot, a_mask, rcos, rsin, cos, sin, log_pos, sink_local
            del ce_ws_pre, eng_pre, opt_pre, m_pre
            gc.collect()
            torch.cuda.empty_cache()

        flag_t = torch.tensor([float(ok_local), float(peak_gb)], dtype=torch.float64, device=device)
        if use_ddp and world > 1:
            ok_t = flag_t[:1].clone()
            pk_t = flag_t[1:].clone()
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
            dist.all_reduce(pk_t, op=dist.ReduceOp.MAX)
            ok_all = (float(ok_t.item()) >= 0.5)
            pk_all = float(pk_t.item())
        else:
            ok_all = bool(ok_local)
            pk_all = float(peak_gb)
        return ok_all, pk_all

    for m_idx, mcfg in enumerate(cfgs):
        stgs_m = member_stages_list[m_idx]
        T_pk, B_pk, _ = max(stgs_m, key=lambda x: ((x[1] // world) * x[0], x[0]))
        ok_m, pk_gb = _probe_member_peak(m_idx, mcfg, T_pk, B_pk)
        B_base = max(world, (int(args.batch) // world) * world)
        if (not ok_m or pk_gb > 70.0) and B_pk > B_base:
            if rank == 0:
                print(
                    f"[preflight] M{m_idx} ({T_pk}x{B_pk}) peak={pk_gb:.2f}GB (ok={ok_m}) -> capping Stage 3 to ({T_pk}x{B_base})",
                    flush=True,
                )
            stgs_capped = [s for s in stgs_m[:-1] if not (s[0] == T_pk and s[1] == B_base)]
            stgs_capped.append((T_pk, B_base, 2.0))
            member_stages_list[m_idx] = stgs_capped
            T_pk, B_pk, _ = max(stgs_capped, key=lambda x: ((x[1] // world) * x[0], x[0]))
            ok_m, pk_gb = _probe_member_peak(m_idx, mcfg, T_pk, B_pk)
        if not ok_m:
            raise RuntimeError(f"GPU preflight OOM on member {m_idx} at ({T_pk}, {B_pk})")
        preflight_stats.append({
            "member": m_idx,
            "layers": mcfg["layers"],
            "mlp_dim": mcfg["mlp_dim"],
            "T_peak": T_pk,
            "B_peak": B_pk,
            "peak_alloc_gb": round(pk_gb, 2),
        })
        if use_ddp:
            dist.barrier()

    if rank == 0:
        print(f"[preflight] ok in {time.perf_counter()-t0:.2f}s stats={preflight_stats}", flush=True)
    return preflight_stats


def _quick_oof_nll_lpt(
    model: M.MHGAU,
    ctok: M.CopyTikTok,
    sub_texts,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
) -> float:
    """LPT window-sharded OOF `tool_args` BPB check (`raw` vs `Uniform Hyperball-SWA`), strictly on OOF subset."""
    wrap_q = M.EnsembleRunner([model], ctok, device, seq_len, [{"enabled": False}], [None])
    Lw = bpb.window_len(wrap_q)
    tot_bytes = 0.0
    wins = []
    for di, tx in enumerate(sub_texts):
        if not tx:
            continue
        ids_l = wrap_q.tokenize(tx)
        if len(ids_l) < 8:
            continue
        offs_n = np.asarray(wrap_q.token_offsets(tx), dtype=np.int64)
        sp = tool_args_spans(tx, tool_call_spans(tx, assistant_spans(tx)))
        ab = span_bytes(tx, sp)
        if ab <= 0 or offs_n.shape[0] != len(ids_l):
            continue
        mk = model_output_mask(tx, offs_n, sp)
        tot_bytes += float(ab)
        for wi, (lo, hi, prev, prepend) in enumerate(bpb.plan(len(ids_l), Lw, wrap_q.bos_id, ids_l[0])):
            yw = ([int(wrap_q.bos_id)] + ids_l[lo:hi]) if prepend else ids_l[lo:hi]
            sf = ((prev - lo) + 1) if prepend else max(1, prev - lo)
            wm = np.concatenate([np.zeros(1, dtype=bool), mk[lo:hi]]) if prepend else mk[lo:hi]
            rt = np.flatnonzero(wm[sf:]) + sf
            if rt.size == 0:
                continue
            wins.append((len(yw), di, wi, yw, rt - 1))

    if tot_bytes <= 0.0 or not wins:
        return 99.0

    # LPT longest-window-first sort across ranks (Guard #2)
    wins.sort(key=lambda w: (-w[0], w[1], w[2]))
    my_wins = wins[rank::world]
    nll_t = torch.zeros(1, dtype=torch.float64, device=device)
    with torch.no_grad():
        for _, _, _, yw, z_np in my_wins:
            yt = torch.as_tensor(yw, dtype=torch.long, device=device)
            lg = wrap_q.logits(yt[None])[0].float()
            zt = torch.as_tensor(z_np, dtype=torch.long, device=device)
            nll_t[0] += float(F.cross_entropy(lg.index_select(0, zt), yt.index_select(0, zt + 1), reduction="sum").item())
    if use_ddp and world > 1:
        dist.all_reduce(nll_t, op=dist.ReduceOp.SUM)
    return float(nll_t[0].item()) / max(1.0, tot_bytes * math.log(2.0))


def train_single_member(
    member_idx: int,
    mcfg: dict,
    member_budget_s: float,
    member_seed: int,
    ep_offset: int,
    resampler: GoldenEpochResampler,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    shard_of: np.ndarray,
    eff_shards: int,
    sess_hashes: np.ndarray,
    ctok: M.CopyTikTok,
    tagger: ToolArgsTokenTagger,
    ptr_can_gpu,
    ptr_em_gpu,
    phi_lut_gpu: torch.Tensor,
    has_conj_vocab: bool,
    w_tc_shell: float,
    w_reply: float,
    anneal_min: float,
    stages,
    oof_check_texts,
    args,
    rank: int,
    world: int,
    use_ddp: bool,
    device: torch.device,
):
    """Trains a single trunk+Engram member, compares `raw` vs `Uniform Hyperball-SWA` on OOF, folds lexical rows,
    frees all optimizer/CE/MTP buffers, and returns `(model, head_fisher, member_summary)`.
    """
    T_final = int(mcfg["seq_len"])
    hidden = int(mcfg["hidden"])
    eot_id = int(mcfg.get("eot_id", -1))
    max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)
    layer_windows = extract_layer_windows(mcfg)

    def pack_fn(T_stage: int, ep: int):
        cw = min(int(args.ctx_warmup), T_stage // 4)
        return pack_epoch_sharded_bins(
            offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
            one_win_per_sess=bool(args.one_win_per_sess),
            ctx_warmup=cw,
            epoch=ep + ep_offset,
            layer_windows=layer_windows,
        )

    epoch_cache = {}
    for (T_s, _, _) in stages:
        if (T_s, 0) not in epoch_cache:
            epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

    model = M.MHGAU(mcfg).to(device)
    model.reset_parameters(member_seed)
    eng_lut_stats = model.init_engram_luts(ctok)

    opt = OZ.ShardedSplitMuonH(
        model,
        rank=rank,
        world=world,
        horizon_b2=bool(args.horizon_b2),
        mom_warm_steps=200,
        embed_wd=float(args.embed_wd),
    )
    engram_opt = (
        OZ.SparseLazyEngramOptimizer(model, rank=rank, world=world)
        if model.use_engram
        else None
    )
    if args.compile and device.type == "cuda":
        opt.warmup_compiled_helpers()
    rope_cos, rope_sin = M.rope_tables(T_final, int(mcfg["rope_dim"]), float(mcfg["rope_theta"]), device)

    use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
    mtp_cap = min(int(args.mtp_cap), max_local_toks)
    if use_mtp:
        mtp_mod = ToolCallMTPAdapter(hidden, eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(member_seed)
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
            chunk=mtp_cap, vocab=ctok.vocab_size, hidden=hidden, device=device, world=1, alloc_wgrad=False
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

    ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=hidden, device=device, world=world
    )
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]

    base_scale = (512.0 / hidden) ** 0.5 * args.lr_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    head_works = []
    anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
    anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
    use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

    def compute_aux_schedules(t_frac: float):
        if t_frac <= args.anneal_start:
            af_dead, af_src = 1.0, 1.0
        else:
            a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
            af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
            af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

        p_cal = min(1.0, max(0.0, (t_frac - args.stage2_end) / max(1e-6, 1.0 - args.stage2_end)))
        w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
        w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args

        if t_frac >= args.stage2_end:
            stg12_scale = 0.0
            drop_cos = 0.0
        else:
            drop_cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, t_frac / max(1e-6, args.stage2_end)))))
            if t_frac <= args.stage1_end:
                stg12_scale = 1.0
            else:
                stg12_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)

        beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
        lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
        lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
        emb_drop = float(args.emb_drop_max) * drop_cos
        eng_drop = float(args.eng_drop_max) * drop_cos
        return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, emb_drop, eng_drop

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
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, emb_drop, eng_drop = compute_aux_schedules(t_frac_cur)
        model.cur_emb_drop = emb_drop
        model.cur_eng_drop = eng_drop

        w_lut_cur = (
            af_dead * w_dead_lut
            + af_cur * w_ctx_lut
            + af_src * w_src_lut
            + w6_cur * w_synth_lut
            + w7_cur * w_copy_lut
        )
        w_tot = w_lut_cur.index_select(0, cat_idx) * vf
        a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * vf
        if args.use_synth_discount and ptr_can_gpu is not None and t_frac_cur > args.stage1_end:
            odds = suffix_prior.target_odds(ids, tgt, pos_ids, ptr_can_gpu, ptr_em_gpu)
            a_mask = a_mask + a_mask * odds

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
                lv = opt.bf16_layer_views[l_idx]
                w_uvqk_leaf, wo_leaf = lv[0], lv[1]
                g_uvqk = torch.cat(
                    [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                )
                w_uvqk_leaf.grad = g_uvqk
                wo_leaf.grad = blk.w_o.weight.grad
                if blk.mlp_dim > 0 and len(lv) >= 4:
                    lv[2].grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                    lv[3].grad = blk.w_down.weight.grad
            if opt.w_ve_all_leaf is not None:
                opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
            for p in opt.muon_params:
                p.grad = None

        st = opt.step(
            lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
        )
        if engram_opt is not None:
            st["engram_active"] = engram_opt.step(adam_lr_cur * float(args.engram_lr_mult))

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
                f"[prof_cuda_events M{member_idx} {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                flush=True,
            )
        if not use_direct_leaf:
            opt.sync_fp32_to_model()
        return loss_main, st

    # Unclocked kernel warmup across distinct stage shapes
    init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
    for s_i, (T_s, B_s, _) in enumerate(stages):
        if device.type != "cuda" and s_i > 0:
            break
        n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
        warm_tf = 0.05 if s_i < 2 else 0.90
        warm_loader = StageLoader(
            toks, cats_mmap, T_s, B_s, rank, world, member_seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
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
    if engram_opt is not None:
        engram_opt.reset_from_model()
    model.train()

    cur_stage_idx = 0
    cur_T, cur_B, cur_end_frac = stages[0]
    base_bt = float(max(1, cur_T * cur_B))
    cur_batch_mult = 1.0
    loader = StageLoader(
        toks, cats_mmap, cur_T, cur_B, rank, world, member_seed + 1000,
        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        start_ep=0, start_frac=0.0,
    )
    first_batch = loader.next(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    if use_ddp:
        dist.barrier()

    t_loop0 = time.perf_counter()
    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters())
        n_eng_p = int(model.engram_weight.numel()) if model.use_engram else 0
        print(
            f"[member {member_idx} start] layers={mcfg['layers']} mlp={mcfg['mlp_dim']} salt={mcfg['engram_salt']} "
            f"rope={mcfg['rope_theta']:.0f} params={n_params/1e6:.2f}M(trunk={(n_params-n_eng_p)/1e6:.2f}M+eng={n_eng_p/1e6:.2f}M) "
            f"budget={member_budget_s:.1f}s stages={[(t, b, e) for (t, b, e) in stages]} eng_lut={eng_lut_stats}",
            flush=True,
        )

    step = 0
    stage_steps = 0
    stage_start_s = 0.0
    total_tokens = 0
    stage_log = []
    ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
    elapsed_s = 0.0
    avg_dt = 0.16
    last_sync_step = 0
    last_sync_tot = 0.0

    try:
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
                t_frac_sched = min(1.0, est_tot / max(1.0, member_budget_s))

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

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 20 else None
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
            )

            swa_active = (args.tail_swa_uniform > 0 or args.tail_ema_decay > 0.0) and (
                t_frac_sched >= args.tail_ema_start or (0 < args.max_steps <= 8 and step >= max(1, args.max_steps - 1))
            )
            if swa_active and (step % 8 == 0 or args.max_steps > 0):
                opt.update_tail_ema(args.tail_ema_decay, uniform=bool(args.tail_swa_uniform))
                if engram_opt is not None:
                    engram_opt.update_tail_ema(args.tail_ema_decay, uniform=bool(args.tail_swa_uniform))

            est_after = last_sync_tot + (step - last_sync_step) * avg_dt
            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (args.max_steps > 0 and step >= args.max_steps)
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (args.max_steps == 0 and est_after >= max(0.0, member_budget_s - 8.0))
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

            go = (elapsed_s < member_budget_s) if args.max_steps == 0 else (step < args.max_steps)

            if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                print(
                    f"[M{member_idx}] step={step:5d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={elapsed_s:7.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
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

            t_frac_next = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, member_budget_s))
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
                    t_frac_next = elapsed_s / max(1.0, member_budget_s)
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
                        toks, cats_mmap, cur_T, cur_B, rank, world, member_seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                    )
                    if rank == 0:
                        print(
                            f"[M{member_idx} stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B}",
                            flush=True,
                        )
    finally:
        if loader is not None:
            loader.stop()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_train_done = float(time.perf_counter() - t_loop0) if rank == 0 else elapsed_s

    model.cur_emb_drop = 0.0
    model.cur_eng_drop = 0.0
    model.eval()
    row_nu_final = opt.sync_fp32_to_model()
    if engram_opt is not None:
        engram_opt.sync_to_model(use_ema=False)

    # Compare raw vs Uniform Hyperball-SWA on LPT-sharded OOF subset (`oof_check_texts`, zero Holdout touch)
    ema_choice = "raw"
    raw_oof_bpb = None
    swa_oof_bpb = None
    has_tail_ema = opt._ema_P_sh is not None and opt._ema_count >= 2
    if has_tail_ema and len(oof_check_texts) >= 2:
        raw_oof_bpb = _quick_oof_nll_lpt(model, ctok, oof_check_texts, T_final, device, rank, world, use_ddp)
        skip_eng = engram_opt is not None
        raw_sd_cpu = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
            if not (skip_eng and k == "engram_weight")
        }
        opt.apply_tail_ema_to_shards()
        opt.sync_fp32_to_model()
        if engram_opt is not None:
            engram_opt.sync_to_model(use_ema=True)
        model.mark_weights_dirty()
        swa_oof_bpb = _quick_oof_nll_lpt(model, ctok, oof_check_texts, T_final, device, rank, world, use_ddp)
        if swa_oof_bpb <= raw_oof_bpb:
            ema_choice = "uniform_swa" if args.tail_swa_uniform else "tail_ema"
        else:
            model.load_state_dict({k: v.to(device) for k, v in raw_sd_cpu.items()}, strict=not skip_eng)
            if engram_opt is not None:
                engram_opt.sync_to_model(use_ema=False)
            model.mark_weights_dirty()
        del raw_sd_cpu
        if rank == 0:
            print(
                f"[M{member_idx} swa_check] raw_oof={raw_oof_bpb:.5f} swa_oof={swa_oof_bpb:.5f} "
                f"(count={opt._ema_count}) -> chosen={ema_choice}",
                flush=True,
            )

    # Fold `lexical.embed` linearly into `model.embed.weight` (`max_diff == 0.0`, zero inference cost)
    folded_lex = model.fold_surface_rows()
    head_fisher = build_head_fisher_precond(row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha)

    # Free all optimizer, CE, MTP, and epoch-bin buffers before returning
    del ce_ws, opt, engram_opt, epoch_cache, rope_cos, rope_sin
    if mtp_ws is not None:
        del mtp_ws, mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mean_step_s = t_train_done / max(1, step)
    overall_tok_s = total_tokens / max(1e-6, t_train_done)
    m_summary = {
        "member": member_idx,
        "layers": int(mcfg["layers"]),
        "mlp_dim": int(mcfg["mlp_dim"]),
        "engram_salt": int(mcfg["engram_salt"]),
        "steps": int(step),
        "total_tokens": int(total_tokens),
        "clock_s": round(t_train_done, 3),
        "mean_step_s": round(mean_step_s, 5),
        "tokens_per_s": int(round(overall_tok_s)),
        "stages": stage_log,
        "weight_choice": ema_choice,
        "raw_oof_bpb": round(raw_oof_bpb, 6) if raw_oof_bpb is not None else None,
        "swa_oof_bpb": round(swa_oof_bpb, 6) if swa_oof_bpb is not None else None,
        "folded_lexical": bool(folded_lex),
    }
    return model, head_fisher, m_summary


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
        tot_w = int(os.environ.get("WORLD_SIZE", "1"))
        loc_w = int(os.environ.get("LOCAL_WORLD_SIZE", str(tot_w)))
        m_addr = os.environ.get("MASTER_ADDR", "")
        if tot_w == loc_w and m_addr and m_addr not in ("127.0.0.1", "localhost", "::1"):
            try:
                socket.getaddrinfo(m_addr, None)
            except Exception:
                os.environ["MASTER_ADDR"] = "127.0.0.1"
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=1800))
        else:
            dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=1800))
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

        train_dir = os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
        src_toks, src_offs = load_source_tokens(train_dir, max_docs=args.max_docs)
        src_dec = SourceDecoder(tok_src_path)

        # 1. Launch overlapped `-I` metadata scanner on rank 0 BEFORE GPU preflight + BPE fit + parallel retok (`0s` wait)
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

        # 2. Peak `(T_max=32768, B_peak)` synthetic GPU preflight across both member configs BEFORE CPU BPE fitting (Guard #7)
        n_mem_planned = 1 if int(args.num_members) <= 1 else 2
        member_stages_list = [build_member_stages(args, world, member_idx=m_i) for m_i in range(n_mem_planned)]
        preflight_stats = run_gpu_preflight(args, member_stages_list, rank, world, use_ddp, device)
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        stages = member_stages_list[0]

        # 3. Fit lossless `BIJ_QUOTE_SUPER_PAT` BPE (`V=32,768`) strictly on `--data/train` and record BPE-used docs
        t_tok0 = time.perf_counter()
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            tok_out_tmp = os.path.join(args.out, "custom_tok.json")
            ctok, bpe_used_src_set = fit_copy_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=args.target_vocab,
                fit_docs=args.tok_fit_docs,
                seed=args.seed,
                slice_toks=args.tok_fit_slice_toks,
                max_mb=args.tok_fit_max_mb,
                tc_frac=args.tok_fit_tc_frac,
            )
            ctok.save(tok_out_tmp)
        else:
            bpe_used_src_set = set()
        if use_ddp:
            dist.barrier()
        if rank != 0:
            ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 4. Multi-rank parallel corpus re-tokenization + 9-category transducer-canonicalized pre-tagging
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 5. Join overlapped metadata scan (polling in 10s heartbeats if needed so NCCL 120s timeout never trips)
        if use_ddp:
            while True:
                done_flag = torch.tensor([1 if (rank != 0 or meta_scanner.poll_done()) else 0], dtype=torch.long, device=device)
                dist.broadcast(done_flag, src=0)
                if int(done_flag.item()) == 1:
                    break
                time.sleep(2.0)

        smoke_mode = (0 < args.max_steps <= 16)
        if rank == 0:
            raw_meta, meta_s, meta_err = meta_scanner.join()
            if raw_meta is not None and len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_meta
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            else:
                meta = raw_meta

            # Map BPE-used source doc indices into `offs` doc indices so unseen OOF+Holdout split is 100% BPE-disjoint
            bpe_used_doc_set = {
                int(di) for di, src_i in enumerate(doc_indices) if int(src_i) in bpe_used_src_set
            }
            prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                toks, offs, tagger, args.stratify_shards, args.seed + 1000
            )
            if smoke_mode:
                n_ptr_u = min(int(args.ptr_unseen_docs), max(2, len(offs) // 16))
                n_oof = min(int(args.oof_docs), max(2, len(offs) // 16))
                n_hold = min(int(args.holdout_docs), max(2, len(offs) // 16))
            else:
                max_unseen = max(6, len(offs) // 4)
                req_ptr = max(0, int(args.ptr_unseen_docs))
                req_oof = max(2, int(args.oof_docs))
                req_hold = max(2, int(args.holdout_docs))
                req_tot = max(1, req_ptr + req_oof + req_hold)
                if req_tot <= max_unseen:
                    n_ptr_u, n_oof, n_hold = req_ptr, req_oof, req_hold
                else:
                    n_oof = max(2, (max_unseen * req_oof) // req_tot)
                    n_hold = max(2, (max_unseen * req_hold) // req_tot)
                    n_ptr_u = max(0, max_unseen - n_oof - n_hold)
            k_unseen = n_ptr_u + n_oof + n_hold
            unseen_all = pick_unseen_holdout_docs(
                offs, meta, prompt_hashes, k_unseen, args.seed, args.seq_len, exclude_doc_set=bpe_used_doc_set
            )
            if len(unseen_all) < k_unseen:
                rem_u = len(unseen_all)
                if rem_u >= 6 and n_ptr_u > 0:
                    n_ptr_u = min(n_ptr_u, max(2, rem_u // 3))
                else:
                    n_ptr_u = 0
                rem_eval = rem_u - n_ptr_u
                n_oof = max(1, (rem_eval * 2) // 3)
            ptr_unseen_docs = unseen_all[:n_ptr_u]
            unseen_docs = unseen_all[n_ptr_u:]
            unseen_set = set(unseen_all)
            bpe_overlap = len(unseen_set & bpe_used_doc_set)

            p_inc_0, repo_ids, sel_stats_0 = compute_selection_plan(
                offs, meta, prompt_hashes, unseen_set,
                T=args.seq_len,
                one_win_per_sess=bool(args.one_win_per_sess),
                tier_a_frac=args.tier_a_m0,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
            )
            p_inc_1, _, sel_stats_1 = compute_selection_plan(
                offs, meta, prompt_hashes, unseen_set,
                T=args.seq_len,
                one_win_per_sess=bool(args.one_win_per_sess),
                tier_a_frac=args.tier_a_m1,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
            )
            plan_pkg = (
                sess_hashes, shard_of, n_prompts, eff_shards, ptr_unseen_docs, unseen_docs, int(n_oof), int(bpe_overlap),
                p_inc_0, p_inc_1, repo_ids, sel_stats_0, sel_stats_1, meta_s, meta_err,
            )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            sess_hashes, shard_of, n_prompts, eff_shards, ptr_unseen_docs, unseen_docs, n_oof_docs, bpe_overlap,
            p_inc_0, p_inc_1, repo_ids, sel_stats_0, sel_stats_1, meta_s, meta_err,
        ) = plan_pkg
        unseen_set = set(ptr_unseen_docs) | set(unseen_docs)

        resampler_0 = GoldenEpochResampler(p_inc_0, repo_ids, unseen_set, seed=args.seed + 777)
        resampler_1 = GoldenEpochResampler(p_inc_1, repo_ids, unseen_set, seed=args.seed + 1777)

        # Decode unseen `OOF + Holdout` texts directly from `src_toks` (`< 15 ms`, zero `sessions.jsonl.gz` re-read)
        unseen_texts = []
        for d_i in unseen_docs:
            src_i = int(doc_indices[d_i])
            slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
            s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
            unseen_texts.append(s_txt)
        oof_check_texts = unseen_texts[: min(32 if not smoke_mode else 4, n_oof_docs)]

        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        member_cfgs = build_member_configs(args, ctok.vocab_size, ctok.bos_id, ctok.eos_id, eot_id)

        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()
        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, member_cfgs[0]["hidden"], device) if args.smem_ce else False

        if args.use_synth_discount:
            ptr_can_cpu, ptr_em_cpu = PV2.build_tables(ctok, tagger.canon_lut)
            ptr_can_gpu = ptr_can_cpu.to(device=device, dtype=torch.long)
            ptr_em_gpu = ptr_em_cpu.to(device=device, dtype=torch.long)
        else:
            ptr_can_gpu = ptr_em_gpu = None

        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        setup_wall_s = float(time.perf_counter() - t_wall0)
        if args.train_seconds > 0.0:
            tot_loop_budget = float(args.train_seconds)
        else:
            tot_loop_budget = max(20.0, float(args.target_train_wall) - setup_wall_s - float(args.post_reserve_s))
        b_sync = torch.tensor([tot_loop_budget], dtype=torch.float64, device=device)
        if use_ddp and world > 1:
            dist.broadcast(b_sync, src=0)
        tot_loop_budget = float(b_sync.item())

        if rank == 0:
            print(
                f"[setup] wall={setup_wall_s:.1f}s tok_fit={t_tok_fit:.1f}s retok={retok_stats['retok_s']:.1f}s "
                f"pretag={pretag_s:.1f}s ({retok_stats['n_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} "
                f"unseen_tot={len(unseen_set)}(ptr={len(ptr_unseen_docs)},oof={n_oof_docs},hold={len(unseen_docs)-n_oof_docs},bpe_ov={bpe_overlap}) "
                f"members={len(member_cfgs)} tot_loop_budget={tot_loop_budget:.1f}s sel0={sel_stats_0} sel1={sel_stats_1}",
                flush=True,
            )

        # 6. Sequential Multi-Member Training with CPU HBM Offload Between Members
        m_seeds = [args.seed + 1337, args.seed + 2027]
        m_ep_offs = [0, 17]
        m_resamplers = [resampler_0, resampler_1]
        if len(member_cfgs) == 1:
            m_shares = [1.0]
        else:
            s0 = min(0.80, max(0.20, float(args.member0_share)))
            m_shares = [s0, 1.0 - s0]

        models = []
        head_fishers = []
        member_summaries = []

        for k, mcfg_k in enumerate(member_cfgs):
            if k == 0 or args.train_seconds > 0.0 or args.max_steps > 0:
                mbudget = tot_loop_budget * m_shares[k]
            else:
                rem_loop = max(20.0, float(args.target_train_wall) - (time.perf_counter() - t_wall0) - float(args.post_reserve_s))
                rem_t = torch.tensor([rem_loop], dtype=torch.float64, device=device)
                if use_ddp and world > 1:
                    dist.broadcast(rem_t, src=0)
                mbudget = float(rem_t.item())

            mk, fk, sum_k = train_single_member(
                member_idx=k,
                mcfg=mcfg_k,
                member_budget_s=mbudget,
                member_seed=m_seeds[k],
                ep_offset=m_ep_offs[k],
                resampler=m_resamplers[k],
                toks=toks,
                cats_mmap=cats_mmap,
                offs=offs,
                shard_of=shard_of,
                eff_shards=eff_shards,
                sess_hashes=sess_hashes,
                ctok=ctok,
                tagger=tagger,
                ptr_can_gpu=ptr_can_gpu,
                ptr_em_gpu=ptr_em_gpu,
                phi_lut_gpu=phi_lut_gpu,
                has_conj_vocab=has_conj_vocab,
                w_tc_shell=w_tc_shell,
                w_reply=w_reply,
                anneal_min=anneal_min,
                stages=member_stages_list[k],
                oof_check_texts=oof_check_texts,
                args=args,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                device=device,
            )
            if len(member_cfgs) > 1 and k + 1 < len(member_cfgs) and device.type == "cuda":
                mk._packed_ws = None
                mk = mk.cpu()
                fk = fk.cpu()
                try:
                    torch._dynamo.reset()
                except Exception:
                    pass
                gc.collect()
                torch.cuda.empty_cache()
            models.append(mk)
            head_fishers.append(fk)
            member_summaries.append(sum_k)

        del ptr_can_gpu, ptr_em_gpu, phi_lut_gpu
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            for k in range(len(models)):
                models[k] = models[k].to(device)
                models[k].mark_weights_dirty()
                models[k].eval()
                head_fishers[k] = head_fishers[k].to(device)

        # 7. Collect strictly unseen `ptr_unseen_docs` (disjoint from trained trunks AND disjoint from OOF/Holdout)
        # for Stage-1 DualSessionPointer5V fitting so multi-epoch trunk memorization never collapses `lm_gate`
        train_ptr_docs_ids = []
        if args.enable_pointer:
            max_ptr_docs = 24 if smoke_mode else int(args.ptr_train_docs)
            ptr_cands = [i for i in ptr_unseen_docs if (offs[i, 1] - offs[i, 0]) >= 64]
            if len(ptr_cands) < (2 if smoke_mode else 16):
                rng_ptr = np.random.default_rng(args.seed + 5555)
                infold_cands = [i for i in range(len(offs)) if (i not in unseen_set) and (offs[i, 1] - offs[i, 0]) >= 64]
                rng_ptr.shuffle(infold_cands)
                ptr_cands = ptr_cands + infold_cands[: max(0, max_ptr_docs - len(ptr_cands))]
            for d_i in ptr_cands[:max_ptr_docs]:
                slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
                has_eos = int(toks[shi - 1]) == ctok.eos_id
                train_ptr_docs_ids.append(np.asarray(toks[slo:shi - int(has_eos)], dtype=np.int64).copy())

        if args.max_steps == 0 and args.train_seconds <= 0.0:
            calib_deadline = t_wall0 + float(args.target_train_wall) - float(args.save_reserve_s)
        else:
            calib_deadline = None

        calib_summary, winning_ptr, winning_bonus_sd = CE_ENS.calibrate_ensemble_and_save(
            models=models,
            head_fishers=head_fishers,
            ctok=ctok,
            seq_len=int(args.seq_len),
            train_ptr_docs_ids=train_ptr_docs_ids,
            unseen_texts=unseen_texts,
            n_oof_docs=n_oof_docs,
            device=device,
            use_ddp=use_ddp,
            world=world,
            rank=rank,
            smoke_mode=smoke_mode,
            enable_rendercopy=bool(args.enable_rendercopy),
            deadline=calib_deadline,
        )
        if not args.dyn_eval:
            calib_summary["member_dyn_cfgs"] = [{"enabled": False} for _ in member_cfgs]

        # 8. Release memmaps, synchronize CUDA, and destroy DDP BEFORE rank-0-only disk checkpoint writes (Guard #2 & #6)
        del train_ptr_docs_ids, toks, cats_mmap, src_toks
        toks = cats_mmap = src_toks = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

        if rank == 0:
            t_save0 = time.perf_counter()
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            chosen_dyn_cfgs = calib_summary["member_dyn_cfgs"]
            members_out = []
            for k, mcfg_k in enumerate(member_cfgs):
                ckpt_name = f"model_{k}.pt"
                fsh_name = f"head_fisher_{k}.pt"
                sd_cpu = {name: t.detach().cpu() for name, t in models[k].state_dict().items()}
                torch.save(sd_cpu, os.path.join(args.out, ckpt_name))
                torch.save(head_fishers[k].detach().cpu(), os.path.join(args.out, fsh_name))
                members_out.append({
                    "model": mcfg_k,
                    "ckpt": ckpt_name,
                    "fisher": fsh_name,
                    "dyn_eval": chosen_dyn_cfgs[k],
                })
            ptr_saved = False
            ptr_out_path = os.path.join(args.out, "pointer.pt")
            if os.path.exists(ptr_out_path):
                os.unlink(ptr_out_path)
            if winning_ptr is not None and args.enable_pointer:
                psd_cpu = {name: t.detach().cpu() for name, t in winning_ptr.state_dict().items()}
                torch.save(psd_cpu, ptr_out_path)
                ptr_saved = True

            save_s = time.perf_counter() - t_save0
            tot_wall_s = time.perf_counter() - t_wall0
            tot_steps = sum(m["steps"] for m in member_summaries)
            tot_toks = sum(m["total_tokens"] for m in member_summaries)
            cfg_out = {
                "members": members_out,
                "ensemble": {
                    "temps": calib_summary["ens_temps"],
                    "weights": calib_summary["ens_weights"],
                },
                "bonus": winning_bonus_sd,
                "tokenizer_path": tok_src_path,
                "train_summary": {
                    "total_steps": int(tot_steps),
                    "total_tokens": int(tot_toks),
                    "wall_s": round(tot_wall_s, 2),
                    "save_s": round(save_s, 2),
                    "setup_s": round(setup_wall_s, 2),
                    "preflight": preflight_stats,
                    "smem_ce": bool(smem_ok),
                    "triton_trunk": bool(M.TK._HAS_TRITON),
                    "bpe_unseen_overlap": int(bpe_overlap),
                    "members": member_summaries,
                    "calibration": calib_summary,
                    "pointer_saved": ptr_saved,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] wall={tot_wall_s:.2f}s save={save_s:.2f}s steps={tot_steps} toks={tot_toks/1e9:.3f}B "
                f"holdout_noptr={calib_summary.get('holdout_noptr_bpb', 0.0):.5f} "
                f"holdout_ptr={calib_summary.get('winning_holdout_ptr_bpb', 0.0):.5f}({calib_summary.get('winning_pointer', 'none')}) "
                f"ens_w={[round(x, 3) for x in calib_summary.get('ens_weights', [])]} "
                f"ens_T={[round(x, 3) for x in calib_summary.get('ens_temps', [])]} "
                f"rc={calib_summary.get('rendercopy', {}).get('enabled')} causal={calib_summary.get('causal_max_diff', 0.0):.2e}",
                flush=True,
            )
        _run_ok = True
    finally:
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

