"""MultiScale-32K Inkling 2 Mini (`D=768, I=2048, L=12 -> 24 visits, H=12, KV=4, hd=64, V=32768`)
+ Pass-Cached Untied Token Value Embeddings (`num_ve_tables=5`, per-pass gated into `<eos>`-isolated `v_sconv`)
+ Register-Fused Asymmetric Sigmoid Logit Softcap (`[-5, +18]`, `c(0)=2.20`, `c'(0)=0.768`, 396-CTA BF16 SMEM CE)
+ SM90 Zero-Spill (`STACK:0 LOCAL:0`) `InklingAttnMS32K` + Multi-Scale Log-Laplace 32K Relative Bias (`laplace_32k`)
+ Compile-Away Disjoint SurfaceEmbedding + Directed Token PMI `count_init` + Sampler Inversion Fix
+ 3-Stage Constant-`N_loc` Progressive Context (`8K x 32 -> 16K x 16 -> 32K x 8`, `0s` Stage-Transition Recompile)
+ Zero-Pad 8x ZeRO-1 `ShardedInklingMuonH` + `<tool_call>` `TF-MTP-{2,3}` + Pure Static Causal LM (`[A][equal steps]`).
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
import count_init as CI
import cuda_kernels as CK
import lexical as LX
import model as M
import optim_zero1 as OZ

if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
    torch._dynamo.config.recompile_limit = 64

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>', re.DOTALL)
CANONICAL_SPECIALS = [
    "<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>",
    "<|eot_id|>", "<|eom_id|>", "<think>", "</think>",
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
]
_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    # MultiScale-32K Inkling 2 Mini trunk hyperparameters
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--inter", type=int, default=2048)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=9)
    ap.add_argument("--loop_num_passes", type=int, default=3)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=3)
    ap.add_argument("--loop_gate_rank", type=int, default=24)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--laplace_32k", type=int, default=1)
    ap.add_argument("--kv_head_dilate", type=int, default=0)
    ap.add_argument("--mlp_first", type=int, default=0)
    ap.add_argument("--pmi_unigram_bias", type=int, default=0)
    ap.add_argument("--num_ve_tables", type=int, default=5)
    ap.add_argument("--ve_gate_dim", type=int, default=32)
    ap.add_argument("--ve_gate_init_bias", type=float, default=-2.2)
    ap.add_argument("--logit_softcap", type=int, default=1)
    ap.add_argument("--checkpoint_loop", type=int, default=1)
    # Constant-N_loc 3-Stage Progressive Context (8K x 32 -> 16K x 16 -> 32K x 8) & Optimizer / WSD Schedule
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--prog_stages", type=int, default=3)
    ap.add_argument("--prog_s1_end", type=float, default=0.20)
    ap.add_argument("--prog_s2_end", type=float, default=0.50)
    ap.add_argument("--stage1_end", type=float, default=0.22)
    ap.add_argument("--stage2_end", type=float, default=0.72)
    ap.add_argument("--lr_mult", type=float, default=float(os.environ.get("LR_MULT", "0.70")))
    ap.add_argument("--warmup_steps", type=int, default=24)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--wd_emb", type=float, default=0.02)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--drop_decay_start", type=float, default=0.65)
    # Corpus stratification, BPE fitting, & 9-category transducer-canonicalized pretagging
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.85)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.30)
    ap.add_argument("--dup_rel", type=float, default=0.35)
    ap.add_argument("--fix_sampler_inversion", type=int, default=1)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=300.0)
    # 9-Category loss weights + Escape-Conjugate smoothing + <tool_call> TF-MTP-{2,3}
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
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Compile-away SurfaceEmbedding + CountInit + Cooldown SWA + Equal-Step / Wall-Clock Controller
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_count_init", type=int, default=1)
    ap.add_argument("--count_init_rank", type=int, default=64)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_start_frac", type=float, default=0.82)
    ap.add_argument("--swa_every", type=int, default=2)
    ap.add_argument("--holdout_docs", type=int, default=24)
    ap.add_argument("--max_cal_docs", type=int, default=12)
    ap.add_argument("--eval_select_passes", type=int, default=0)
    ap.add_argument("--curve_eval_steps", type=str, default="517,1675")
    ap.add_argument("--target_train_wall", type=float, default=float(os.environ.get("TARGET_TRAIN_WALL", "5400.0")))
    ap.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", "3349")))
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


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
        with pa.input_stream(file_path, compression="gzip", buffer_size=8 << 20) as s:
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
            if p.wait() == 0:
                return
        finally:
            if p.poll() is None:
                p.kill(); p.wait()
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
        first_line.extend(u[:nl]); break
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
        pos, clen = 0, len(chunk)
        while pos < clen:
            nl = chunk.find(b"\n", pos)
            if need_hdr:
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
                    need_hdr = len(hdr_buf) < 1024
                    break
            else:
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
                line_buf.extend(chunk[pos:]); break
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
    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 240.0):
        self.split_dir = split_dir
        self.expected_n = int(expected_n)
        self.timeout_s = float(timeout_s)
        self.result = None
        self.elapsed_s = 0.0
        self.error = None
        self._t0 = time.perf_counter()
        self._proc = None
        self._tmp_path = None
        path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(self.split_dir, fn)
            if os.path.isfile(p):
                path = p
                break
        if path is not None and self.expected_n > 0:
            fd, self._tmp_path = tempfile.mkstemp(prefix="nanotb_meta_", suffix=".tsv")
            os.close(fd)
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _META_WORKER_CODE, path, self._tmp_path, str(self.timeout_s)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def join(self, max_extra_wait_s: float = 1.5):
        if self._proc is None:
            self.elapsed_s = time.perf_counter() - self._t0
            return self.result, self.elapsed_s, self.error
        try:
            rem = min(float(max_extra_wait_s), max(0.2, self.timeout_s - (time.perf_counter() - self._t0) + 1.0))
            try:
                _, err_b = self._proc.communicate(timeout=rem)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
                self.error = f"overlapped_cap>{time.perf_counter() - self._t0:.1f}s(using_tokens_bin_repos)"
                return None, time.perf_counter() - self._t0, self.error
            if self._proc.returncode != 0:
                self.error = f"worker_rc={self._proc.returncode}:{(err_b or b'').decode('utf-8', 'ignore')[:160]}"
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


class _PackedBytes:
    """Group D (`sr-54/source-decode`) native Arrow variable-length byte gather (4.48x faster, bit-exact)."""

    def __init__(self, pieces: list[bytes]):
        from itertools import accumulate
        import pyarrow as pa
        import pyarrow.compute as pc
        self._pa = pa
        self._pc = pc
        offsets = np.fromiter(accumulate(map(len, pieces), initial=0), dtype=np.int64)
        self.table = pa.Array.from_buffers(
            pa.large_binary(), len(pieces), [None, pa.py_buffer(offsets), pa.py_buffer(b"".join(pieces))]
        )

    def text(self, ids) -> str:
        pa, pc = self._pa, self._pc
        idx = np.ascontiguousarray(ids, dtype=np.uint32)
        keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
        values = pc.take(self.table, keys, boundscheck=True)
        _, offsets, data = values.buffers()
        end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
        return str(memoryview(data)[:end], "utf-8", "replace")


def _encode_array(tok: M.CopyTikTok, text: str):
    """Group D (`sr-56/fasttag-array-encode`) direct uint32 NumPy BPE encode with UTF-8 repair fallback."""
    enc_np = getattr(tok._enc, "encode_to_numpy", None)
    if enc_np is not None:
        try:
            return enc_np(text, allowed_special="all")
        except UnicodeEncodeError:
            pass
    return tok.encode(text)


class SourceDecoder:
    def __init__(self, tok_path: str):
        u2b = _bytes_to_unicode()
        with open(tok_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        vocab = raw.get("model", {}).get("vocab", {})
        added = raw.get("added_tokens", [])
        spec_b = {int(t["id"]): t["content"].encode("utf-8") for t in added}
        spec_s = {t["content"]: int(t["id"]) for t in added}
        max_id = max(max(vocab.values()) if vocab else 0, max(spec_b.keys()) if spec_b else 0)
        pb = [b""] * (max_id + 1)
        for k, i in vocab.items():
            try:
                pb[int(i)] = bytes(u2b[c] for c in k)
            except KeyError:
                pb[int(i)] = k.encode("utf-8")
        for i, b in spec_b.items():
            pb[i] = b
        self.pb = pb
        self.decode_pieces = None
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
        if self.decode_pieces is None:
            try:
                self.decode_pieces = _PackedBytes(self.pb).text
            except Exception:
                self.decode_pieces = lambda ids: b"".join(map(self.pb.__getitem__, ids.tolist())).decode("utf-8", "replace")
        return self.decode_pieces(toks[lo:hi]), has_bos, has_eos


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_name_str(s: str) -> str:
    eot_pos = s.find("<|eot_id|>")
    u0 = (eot_pos + 10) if (0 <= eot_pos < 16384) else 0
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(s[u0:u0 + 32768]):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    return f"path:{c.most_common(1)[0][0]}" if c else ""


def _extract_repo_hash_str(s: str) -> int:
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(s[:32768]):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    return _hash64_nonzero(c.most_common(1)[0][0].encode("utf-8")) if c else 0


def fit_copy_tokenizer(
    src_toks, src_offs: np.ndarray, src_dec: SourceDecoder, target_vocab: int, fit_docs: int, seed: int,
    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT, exclude_src_set=None, slice_toks: int = 4096,
    max_mb: float = 48.0, tc_frac: float = 0.10,
) -> M.CopyTikTok:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
    excl = exclude_src_set or set()
    avail = [i for i in range(len(src_offs)) if i not in excl] or list(range(len(src_offs)))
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

    texts, overflow, seen_repos, raw_bytes = [], [], set(), 0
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

    tc_spans, tc_bytes = [], 0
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
    chunks.extend(tc_spans)

    n_bpe = max(256, int(target_vocab) - len(specials))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat_str), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe, min_frequency=2, special_tokens=[], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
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
    ctok = M.CopyTikTok(
        pat_str=pat_str, mergeable_ranks=mergeable_ranks, special_tokens=special_map,
        vocab_size=vocab_size, bos_id=special_map["<|begin_of_text|>"], eos_id=special_map["<|end_of_text|>"],
    )
    for s in texts[:min(8, len(texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK) and shutil.disk_usage(base).free > need:
                return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


class ToolArgsTokenTagger:
    """9-category escape-aware + hindsight copy-source classifier (`0..8`) with Group D (`sr-56/span-role-tagger`) fast path."""

    def __init__(self, tok: M.CopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.lf = tok.token_to_id("\n")
        self.slow_think = np.array([not p or (b"<" in p) for p in tok.pb], dtype=bool)
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        phi_train, bij_lut, canon_lut, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)
        self.phi_arr = phi_train
        self.bij_lut = bij_lut
        self.canon_lut = canon_lut
        self.conj_stats = conj_stats
        self.enabled = (
            self.sh_id is not None and self.eh_id is not None
            and self.eot_id is not None and len(self.asst_ids) >= 1
        )

    def _think_prefix(self, body: np.ndarray) -> int:
        if self.think_open is None or self.think_close is None or not len(body):
            return 0
        i = int(body[0] == self.lf)
        if len(body) <= i or body[i] != self.think_open:
            return 0
        close = np.flatnonzero(body[i + 1:] == self.think_close)
        end = (i + 1 + int(close[0])) if len(close) else len(body)
        if self.slow_think[body[i + 1:end]].any():
            return 0
        return end + int(end < len(body))

    @staticmethod
    def _match_role(ids, p: int, role_ids, eh_id: int) -> bool:
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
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

        full_cat = np.zeros(max(n_ids, c_hi), dtype=np.uint8)
        pb, pb_lens, eh = self.pb, self.pb_lens, self.eh_id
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
                    q, has_eot = int(eots[eot_ptr]), True
                else:
                    q, has_eot = n_ids - 1, False
                if c_start > q:
                    continue
                body_end = q if has_eot else (q + 1)
                loc_cat = np.full(q - c_start + 1, 4, dtype=np.uint8)
                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    skip = self._think_prefix(body_ids)
                    if skip:
                        loc_cat[:skip] = 3
                        body_ids = body_ids[skip:]
                    b_raw = b"".join(map(pb.__getitem__, body_ids.tolist()))
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    pos = 0
                    if not skip and b_raw.startswith(b"\n"):
                        pos = 1
                    if not skip and b_raw.startswith(b"<think>", pos):
                        mt = THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)
                    body_cat = loc_cat[skip:skip + len(body_ids)]
                    if pos:
                        body_cat[:ends.searchsorted(pos, side="right")] = 3
                    for pattern, group, cat in ((TOOL_B, 0, 5), (ARGS_B, 1, 6)):
                        for match in pattern.finditer(b_raw, pos):
                            a, b = match.span(group)
                            i, j = ends.searchsorted((a, b), side="right")
                            body_cat[i:j] = cat
                    body_cat[lens == 0] = 4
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
            full_cat[arg_pos[first_q[inv_arg] < i_arg]] = 7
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
    for p in np.flatnonzero(head == tagger.sh_id):
        if tagger._match_role(head, int(p), tagger.asst_ids, tagger.eh_id):
            return int(p)
    return -1


def pick_unseen_holdout_docs(offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int):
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
        seen = set(singletons)
        singletons.extend(i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in seen)
    if len(singletons) < k_holdout:
        seen = set(singletons)
        singletons.extend(i for i in range(n) if lens[i] >= min_l and i not in seen)
    if not singletons:
        return []
    rng = np.random.default_rng((seed, 271828))
    rng.shuffle(singletons)
    return sorted(int(x) for x in singletons[:k_holdout])


def compute_selection_plan(
    offs: np.ndarray, meta, prompt_hashes: np.ndarray, holdout_set: set,
    T: int, one_win_per_sess: bool, tier_a_frac: float, repo_alpha: float, res0_rel: float, dup_rel: float,
    fix_sampler_inversion: bool = False,
):
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}
    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = np.maximum(np.minimum(lens, T).astype(np.float64) if one_win_per_sess else lens.astype(np.float64), 1.0)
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
        res_arr, repos, insts = np.full(N, -1, dtype=np.int8), [""] * N, [""] * N
        use_repo = use_res = use_inst = False

    if use_repo:
        repo_map = {}
        repo_ids = np.empty(N, dtype=np.int32)
        for i, r in enumerate(repos):
            rk = r if r else "__unknown__"
            rid = repo_map.setdefault(rk, len(repo_map))
            repo_ids[i] = rid
        n_repos = len(repo_map)
    else:
        repo_ids, n_repos = np.zeros(N, dtype=np.int32), 1

    repo_toks = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
    if use_repo:
        pos_rt = repo_toks[repo_toks > 0]
        med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
        repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-repo_alpha), 0.12, 3.0)
        if "__unknown__" in repo_map:
            repo_w[repo_map["__unknown__"]] = 1.0
    else:
        repo_w = np.ones(n_repos, dtype=np.float64)

    by_inst = collections.defaultdict(list)
    if use_inst:
        for i in range(N):
            if not is_hold[i]:
                by_inst[insts[i] if insts[i] else f"__h_{int(prompt_hashes[i])}"].append(i)
    else:
        for i in range(N):
            if not is_hold[i]:
                by_inst[int(prompt_hashes[i])].append(i)
        use_inst = len(by_inst) < max(1, N - len(holdout_set))

    train_lens = lens[~is_hold]
    med_len = int(np.median(train_lens)) if len(train_lens) > 0 else int(np.median(lens))
    is_prim = np.zeros(N, dtype=bool)
    for grp in by_inst.values():
        if len(grp) == 1:
            is_prim[grp[0]] = True
        else:
            best = max(grp, key=lambda idx: ((1 if (use_res and res_arr[idx] == 1) else 0), -abs(int(lens[idx]) - med_len), -idx))
            is_prim[best] = True

    q_raw = np.ones(N, dtype=np.float64)
    if use_res:
        q_raw[res_arr == 0] *= float(res0_rel)
    if use_inst:
        q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    if fix_sampler_inversion:
        score = repo_w[repo_ids] * q_raw
    else:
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
        "n_tot": int(N), "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(float(np.sum(p_inc.astype(np.float64) * eff_L_train)) / 1e9, 4),
        "use_repo": bool(use_repo), "use_res": bool(use_res), "use_inst": bool(use_inst), "n_repos_tot": int(n_repos),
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
            grp = sorted(by_repo[rid], key=lambda idx: (-float(p_inc[idx]), idx))
            if float(p_inc[grp[0]]) >= 0.999:
                always_list.append(grp[0])
                start_k = 1
            else:
                start_k = 0
            u0 = float(rng.random())
            if len(grp) > start_k:
                r_idxs = np.asarray(grp[start_k:], dtype=np.int64)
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
            self.rest_c_prev = self.rest_c_curr = self.rest_u0 = np.zeros(0, dtype=np.float64)

    def sample_mask(self, epoch: int) -> np.ndarray:
        keep = np.zeros(self.N, dtype=bool)
        if self.N == 0:
            return keep
        if len(self.always_idx) > 0:
            keep[self.always_idx] = True
        if len(self.rest_idx) > 0:
            u = (self.rest_u0 + float(epoch) * self.PHI) % 1.0
            keep[self.rest_idx[np.floor(u + self.rest_c_curr) > np.floor(u + self.rest_c_prev)]] = True
        return keep


def build_eval_aligned_bins(
    offs: np.ndarray, T: int, sess_indices=None, one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None, ctx_warmup: int = 128, epoch: int = 0,
):
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    full_bins, short_segs = [], []
    for s_idx in sess_indices:
        s_idx = int(s_idx)
        slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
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
    packed_bins, heap = [], []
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
    inv_norm = 1.0 / max(1.0, 0.5 * float(T) * float(T) * float(len(layer_windows)))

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
        used, area = 0, 0.0
        for _, a_lo, a_hi, _ in segs:
            L = a_hi - a_lo
            used += L
            area += _seg_area(L)
        rem = max(0, T - used)
        if rem > 0:
            n_full, r_last = rem // 2048, rem % 2048
            area += n_full * pad_2048_area + (_seg_area(r_last) if r_last > 0 else 0.0)
        costs[i] = area * inv_norm
    return costs


def pack_epoch_sharded_bins(
    offs: np.ndarray, T: int, shard_of: np.ndarray, eff_shards: int, resampler: GoldenEpochResampler,
    sess_hashes: np.ndarray, one_win_per_sess: bool, ctx_warmup: int, epoch: int, layer_windows=None,
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins, shard_bounds = [], [0]
    if eff_shards <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = build_eval_aligned_bins(
                offs, T, s_idx, one_win_per_sess=one_win_per_sess, sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
            )
        shard_bounds = [0, len(all_bins)]
    else:
        for sh in range(eff_shards):
            s_idx = np.flatnonzero((shard_of == sh) & keep_mask)
            if len(s_idx) > 0:
                all_bins.extend(build_eval_aligned_bins(
                    offs, T, s_idx, one_win_per_sess=one_win_per_sess, sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                ))
            shard_bounds.append(len(all_bins))
    if not all_bins:
        all_bins = [[(-1, 0, min(T, int(offs[-1, 1]) if len(offs) else T), 0)]]
        shard_bounds = [0, 1]
    return all_bins, shard_bounds, compute_bin_costs(all_bins, T, layer_windows=layer_windows)


def build_serpentine_workmatched_perm(
    shard_bounds, bin_costs: np.ndarray, B: int, bl: int, work_match_block: int, seed: int, epoch: int,
) -> np.ndarray:
    n_bins = int(shard_bounds[-1]) if shard_bounds else 0
    if n_bins == 0:
        return np.zeros(0, dtype=np.int64)
    B, bl = max(1, int(B)), max(1, int(bl))
    rng = np.random.default_rng((seed, 99991, epoch))
    if n_bins < B:
        reps = (B + n_bins - 1) // n_bins
        return rng.permutation(np.tile(np.arange(n_bins, dtype=np.int64), reps)[:B])
    parts = [lo_s + rng.permutation(hi_s - lo_s).astype(np.int64) for lo_s, hi_s in zip(shard_bounds[:-1], shard_bounds[1:]) if hi_s > lo_s]
    perm = np.concatenate(parts) if parts else rng.permutation(n_bins).astype(np.int64)
    pad_need = (B - (len(perm) % B)) % B
    if pad_need > 0:
        perm = np.concatenate([perm, rng.integers(0, n_bins, size=pad_need, dtype=np.int64)])
    blk_sz = (max(2 * B, int(work_match_block) * bl) // B) * B
    if B > 1 and len(perm) >= 2 * B and blk_sz >= 2 * B:
        n_full = (len(perm) // blk_sz) * blk_sz
        for off_b in range(0, n_full, blk_sz):
            chunk = perm[off_b:off_b + blk_sz]
            sc = chunk[np.argsort(bin_costs[chunk] + rng.uniform(0.0, 0.008, size=len(chunk)), kind="mergesort")]
            if bl > 1:
                n_bun = blk_sz // bl
                cols = [sc[c_i * n_bun:(c_i + 1) * n_bun] if (c_i % 2 == 0) else sc[c_i * n_bun:(c_i + 1) * n_bun][::-1] for c_i in range(bl)]
                bundles = np.stack(cols, axis=1)
                bundles = bundles[np.argsort(bin_costs[bundles].sum(axis=1), kind="mergesort")]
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
    toks: np.ndarray, cats_mmap: np.ndarray, segs, T: int, bos_id: int, eos_id: int, orphan_damp: bool = False,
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
            cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]
            if orphan_damp and sf > 0:
                d_end = pos + min(L, 4096)
                if pos + sf < d_end:
                    sl_c = cats[pos + sf:d_end]
                    sl_c[sl_c == 7] = 9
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


def doc_boundaries_np(ids_2d: np.ndarray, eos_id: int):
    _, T = ids_2d.shape
    is_end = ids_2d == int(eos_id)
    is_end[:, -1] = True
    b_idx, t_idx = np.nonzero(is_end)
    ends = (b_idx * T + t_idx + 1).astype(np.int32)
    cu = np.empty(len(ends) + 1, dtype=np.int32)
    cu[0] = 0
    cu[1:] = ends
    mx = int((cu[1:] - cu[:-1]).max()) if len(ends) > 0 else int(T)
    return cu, mx


class StageLoader:
    RING_DEPTH = 4

    def __init__(
        self, toks: np.ndarray, cats_mmap: np.ndarray, T: int, B: int, rank: int, world: int,
        data_seed: int, bos_id: int, eos_id: int, work_match_block: int, epoch_cache: dict, pack_fn,
        start_ep: int = 0, start_frac: float = 0.0, autostart: bool = True, orphan_damp: bool = False,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.orphan_damp = bool(orphan_damp)
        self.T, self.B, self.world = int(T), int(B), int(world)
        self.bl = max(1, self.B // self.world)
        self.N_loc = self.bl * self.T
        self.lo = rank * self.bl
        self.data_seed = int(data_seed)
        self.bos_id, self.eos_id = int(bos_id), int(eos_id)
        self.work_match_block = int(work_match_block)
        self.epoch_cache, self.pack_fn = epoch_cache, pack_fn

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_ep_steps = max(1, len(self._perm) // self.B)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(start_frac) * n_ep_steps))))
        self._init_ep, self._init_ep_step = self._cur_ep, self.ep_step

        self._pin = torch.cuda.is_available()
        self._slots = [
            {
                "ids": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cu": torch.empty(self.N_loc + 1, dtype=torch.int32, pin_memory=self._pin),
                "tgt": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cat": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
                "val": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "evt": torch.cuda.Event() if self._pin else None,
            }
            for _ in range(self.RING_DEPTH)
        ]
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
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        self.bins, self.shard_bounds, self.bin_costs = self.epoch_cache[key]
        self._perm = build_serpentine_workmatched_perm(
            self.shard_bounds, self.bin_costs, self.B, self.bl, self.work_match_block, self.data_seed, ep
        )
        self._cur_ep = ep
        self.n_ep_steps = max(1, len(self._perm) // self.B)

    def cursor_state(self, steps_consumed: int):
        ep, pos, rem = self._init_ep, self._init_ep_step, int(steps_consumed)
        while rem > 0:
            key = (self.T, ep)
            if key not in self.epoch_cache:
                self.epoch_cache[key] = self.pack_fn(self.T, ep)
            n_b = len(self.epoch_cache[key][0])
            n_st = max(1, (((max(self.B, n_b) + self.B - 1) // self.B) * self.B) // self.B)
            avail = n_st - pos
            if rem < avail:
                return ep, (pos + rem) / float(n_st)
            rem -= avail
            ep += 1
            pos = 0
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        n_b = len(self.epoch_cache[key][0])
        n_st = max(1, (((max(self.B, n_b) + self.B - 1) // self.B) * self.B) // self.B)
        return ep, pos / float(n_st)

    def start(self):
        if not self._started:
            self._init_ep, self._init_ep_step = self._cur_ep, self.ep_step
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
        ep, pos, T = self._cur_ep, self.ep_step, self.T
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
                    ids_2d[j], cats_2d[j], elig_2d[j] = assemble_and_tag_bin_fast(
                        self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id, orphan_damp=self.orphan_damp,
                    )
                tgt_flat, cat_tgt_flat, valid_flat = build_dense_targets(ids_2d, cats_2d, elig_2d, self.eos_id)
                cu_np, mx = doc_boundaries_np(ids_2d, eos_id=self.eos_id)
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
            sl["ids"].clone(), sl["cu"][:cu_len].clone(), mx,
            sl["tgt"].clone(), sl["cat"].clone(), sl["val"].clone(),
        )
        self.free_q.put(slot_idx)
        return out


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
    tok_buf, cat_buf, buf_toks = [], [], 0
    with open(tok_sh_path, "wb") as f_tok, open(cat_sh_path, "wb") as f_cat:
        for k_loc, g_idx in enumerate(range(d0, d1)):
            src_idx = int(doc_indices[g_idx])
            slo, shi = int(src_offs[src_idx, 0]), int(src_offs[src_idx, 1])
            s, hb, he = src_dec.decode_body(src_toks, slo, shi)
            repo_fbs[k_loc] = _extract_repo_name_str(s) if s else ""
            ids_body = _encode_array(ctok, s) if s else ()
            n_body = len(ids_body)
            n_i = n_body + int(hb) + int(he)
            arr = np.empty(n_i, dtype=np.uint16)
            p_w = 0
            if hb:
                arr[0] = bos_id
                p_w = 1
            if n_body:
                arr[p_w:p_w + n_body] = ids_body
                p_w += n_body
            if he:
                arr[p_w] = eos_id
            ids_no_eos = np.asarray(arr[:n_i - int(he)], dtype=np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
            ph, sh = _compute_doc_hashes_arr(arr, tagger)
            lens[k_loc], phs[k_loc], shs[k_loc] = n_i, ph, sh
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
        grp = list(by_prompt[ph])
        k = len(grp)
        if k > 1:
            rng.shuffle(grp)
        u = float(rng.random())
        for m, s_idx in enumerate(grp):
            shard_of[s_idx] = int(eff_shards * ((u + m / k) % 1.0)) % eff_shards
    return shard_of, len(by_prompt), eff_shards


def run_pre_cuda_fused_setup(args, rank: int, world: int, t_start_epoch: float):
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
        meta_scanner = None
        try:
            if os.environ.get("NANOTB_TEST_R0_FALLBACK") == "setup":
                raise RuntimeError("Injected NANOTB_TEST_R0_FALLBACK=setup")
            meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)
            t_tok0 = time.perf_counter()
            pre_hold_src = set()
            if int(args.holdout_docs) > 0 and len(src_offs) >= 128:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(len(src_offs), size=min(128, len(src_offs) // 8), replace=False)
                pre_hold_src = set(int(x) for x in cand_pool)
            ctok = fit_copy_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=args.target_vocab, fit_docs=args.tok_fit_docs, seed=args.seed,
                exclude_src_set=pre_hold_src, slice_toks=args.tok_fit_slice_toks,
                max_mb=args.tok_fit_max_mb, tc_frac=args.tok_fit_tc_frac,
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
                if n_use < n_total else np.arange(n_total, dtype=np.int64)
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

            ready_info = {
                "status": "ok", "ts": time.time(), "tmp_dir": tmp_dir, "total_toks": int(total_toks),
                "n_docs": int(len(offs)), "n_total_docs": int(n_total),
                "tok_fit_s": round(t_tok_fit, 2), "retok_s": round(time.perf_counter() - t_retok0, 2),
                "workers": int(eff_workers), "cal_mb_s_1c": round(cal_mb_s, 2),
            }
            tmp_flag = ready_flag + f".tmp.{os.getpid()}"
            with open(tmp_flag, "w", encoding="utf-8") as f_rf:
                json.dump(ready_info, f_rf)
            os.replace(tmp_flag, ready_flag)
        except Exception as e_setup:
            traceback.print_exc()
            try:
                fail_info = {"status": "failed", "ts": time.time(), "error": repr(e_setup)}
                tmp_flag = ready_flag + f".fail.{os.getpid()}"
                with open(tmp_flag, "w", encoding="utf-8") as f_rf:
                    json.dump(fail_info, f_rf)
                os.replace(tmp_flag, ready_flag)
            except Exception:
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
        if ready_info.get("status") == "failed":
            raise RuntimeError(f"Rank-0 pre-CUDA setup failed: {ready_info.get('error')}")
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


class _MTPHorizonHead(torch.nn.Module):
    def __init__(self, d: int, n_ctx_toks: int, eps: float = 1e-6):
        super().__init__()
        self.d, self.n_ctx, self.eps = int(d), int(n_ctx_toks), float(eps)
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
        dt, D = h_sel.dtype, self.d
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


def clock_wsd_schedule(
    step: int, t_frac: float, peak_lr: float, warmup_steps: int = 24, wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015, anneal_start: float = 0.68, anneal_min: float = 0.15, mom_cooldown: bool = True,
):
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f, cd_prog = 1.0, 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_prog)
    lr = peak_lr * min(warm, wsd_f)
    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af = 1.0 - (1.0 - anneal_min) * a_prog
    return lr, af, (cd_prog if mom_cooldown else 0.0)


def prepare_window_specs(texts: list, ctok: M.CopyTikTok, seq_len: int, max_docs: int, smoke_mode: bool = False):
    specs = []
    tot_bytes = 0.0
    for text in texts[:max_docs]:
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 16:
            tc_pos = text.find("<tool_call>")
            lo_c = max(0, tc_pos - seq_len * 6) if tc_pos >= 0 else 0
            text = text[lo_c:lo_c + seq_len * 16]
        ids_l = ctok.encode(text)
        offs_l = ctok.token_offsets(text)
        if len(ids_l) <= 32 or not offs_l:
            continue
        asst = assistant_spans(text)
        tc = tool_call_spans(text, asst)
        a_sp = tool_args_spans(text, tc)
        a_b = span_bytes(text, a_sp)
        if a_b <= 0:
            continue
        a_m = model_output_mask(text, np.asarray(offs_l, dtype=np.int64), a_sp)
        tot_bytes += float(a_b)
        S_w = max(1, seq_len // 2)
        lo_w, prev_w, n_tok_w = 0, 0, len(ids_l)
        while lo_w < n_tok_w:
            hi_w = min(lo_w + seq_len, n_tok_w)
            sf_w = max(1, prev_w - lo_w)
            wm = a_m[lo_w:hi_w]
            if hi_w - lo_w > sf_w and bool(wm[sf_w:].any()):
                specs.append((sf_w, ids_l[lo_w:hi_w], wm[sf_w:hi_w - lo_w].copy()))
            if hi_w == n_tok_w:
                break
            prev_w = hi_w
            lo_w += S_w
    # Sort longest-first before rank-striding to prevent NCCL collective imbalance!
    specs.sort(key=lambda x: -len(x[1]))
    return specs, tot_bytes


@torch.no_grad()
def eval_sharded_specs_bpb(
    model: M.Inkling2Mini, my_wins: list, tot_bytes: float, device: torch.device,
    use_ddp: bool, num_passes: int | None = None, W_override: torch.Tensor | None = None,
) -> float:
    bits = torch.zeros(1, dtype=torch.float64, device=device)
    ln2 = math.log(2.0)
    W_src = W_override.detach() if W_override is not None else model.lm_head.weight.detach()
    b_s = model.lm_bias.detach().float() if model.lm_bias is not None else None
    use_sc = bool(model.c.get("logit_softcap", False))
    with M.eager_blocks():
        for sf_w, ids_1d, cu_r, mx_r, sm_r in my_wins:
            T_w = ids_1d.shape[0]
            h_w = model.hidden(ids_1d, cu_r, mx_r, num_passes=num_passes)
            h_sel = h_w[sf_w - 1:T_w - 1][sm_r]
            tgt_sel = ids_1d[sf_w:T_w][sm_r]
            if h_sel.shape[0] > 0:
                if h_sel.is_cuda:
                    lg_s = (h_sel @ W_src.to(h_sel.dtype).t()).float()
                else:
                    lg_s = F.linear(h_sel.float(), W_src.float())
                if b_s is not None:
                    lg_s.add_(b_s)
                if use_sc:
                    lg_s = M.apply_logit_softcap(lg_s)
                bits[0] += float((F.cross_entropy(lg_s, tgt_sel, reduction="sum") / ln2).double().item())
    if use_ddp:
        dist.all_reduce(bits, op=dist.ReduceOp.SUM)
    return float(bits[0].item()) / max(1.0, tot_bytes)


def _run_main():
    t_wall0 = time.perf_counter()
    t_start_epoch = time.time()
    args = parse()
    use_ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    loader = None
    try:
        # 1. Pre-CUDA 64-worker forked fused BPE + retok + 9-cat pretag on rank 0
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
        ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)

        # 2. Initialize CUDA & NCCL/Gloo process group AFTER fork pool has exited
        if use_ddp:
            if torch.cuda.is_available():
                local_rank = int(os.environ["LOCAL_RANK"])
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=300))
            else:
                dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=300))
                device = torch.device("cpu")
            rank, world = dist.get_rank(), dist.get_world_size()
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if rank == 0:
            rf = os.path.join(args.out, "_setup_ready.json")
            if os.path.exists(rf):
                try:
                    os.unlink(rf)
                except OSError:
                    pass

        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.cuda.manual_seed_all(args.seed)

        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)
        smoke_mode = 0 < args.max_steps <= 16

        # 3. Join overlapped metadata scan + Within-Repo PPS + Unseen Singleton-Repo Holdout Split
        # 00:45/01:20 UTC collective guard: wrap rank-0 block in try/except, print traceback, and ALWAYS reach broadcast!
        test_fb_mode = os.environ.get("NANOTB_TEST_R0_FALLBACK", "")
        if rank == 0:
            try:
                if test_fb_mode in ("plan", "all"):
                    raise RuntimeError("Injected NANOTB_TEST_R0_FALLBACK=plan")
                raw_meta, meta_s, meta_err = meta_scanner.join()
                if raw_meta is not None and len(doc_indices) != len(src_offs):
                    res_full, repos_full, insts_full = raw_meta
                    idx_np = np.asarray(doc_indices, dtype=np.int64)
                    meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
                else:
                    meta = raw_meta
                if meta is None:
                    meta = (np.full(len(offs), -1, dtype=np.int8), list(repo_fb_list), [""] * len(offs))
                else:
                    res_m, repos_m, insts_m = meta
                    meta = (res_m, [r if r else fb for r, fb in zip(repos_m, repo_fb_list)], insts_m)
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                k_hold = min(4, max(2, len(offs) // 16)) if (smoke_mode and int(args.holdout_docs) > 0) else int(args.holdout_docs)
                holdout_docs = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len)
                holdout_set = set(holdout_docs)
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, meta, prompt_hashes, holdout_set, T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess), tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha, res0_rel=args.res0_rel, dup_rel=args.dup_rel,
                    fix_sampler_inversion=bool(args.fix_sampler_inversion),
                )
                plan_pkg = ("ok", sess_hashes, shard_of, n_prompts, eff_shards, holdout_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err)
            except Exception as e_plan:
                traceback.print_exc()
                n_d = len(offs)
                fb_shard = np.zeros(n_d, dtype=np.int32)
                k_fb = min(2 if smoke_mode else min(8, max(2, n_d // 16)), n_d) if (int(args.holdout_docs) > 0 and n_d >= 16) else 0
                fb_hold = list(range(k_fb))
                fb_hold_set = set(fb_hold)
                fb_pinc = np.array([0.0 if i in fb_hold_set else 1.0 for i in range(n_d)], dtype=np.float32)
                fb_rids = np.zeros(n_d, dtype=np.int32)
                plan_pkg = (
                    "failed", sess_hashes, fb_shard, 0, 1, fb_hold, fb_pinc, fb_rids,
                    {"status": "fallback", "error": repr(e_plan)}, 0.0, repr(e_plan),
                )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        plan_status, sess_hashes, shard_of, n_prompts, eff_shards, holdout_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err = plan_pkg
        if rank == 0 and plan_status != "ok":
            print(f"[plan_fallback] status={plan_status} sel_stats={sel_stats}", flush=True)
        holdout_set = set(holdout_docs)
        resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)

        holdout_texts = []
        for d_i in holdout_docs:
            src_i = int(doc_indices[d_i])
            s_txt, _, _ = src_dec.decode_body(src_toks, int(src_offs[src_i, 0]), int(src_offs[src_i, 1]))
            holdout_texts.append(s_txt)

        seen_diag_texts = []
        n_seen_want = min(len(holdout_docs) if holdout_docs else 4, 8)
        rng_seen = np.random.default_rng((args.seed, 5150))
        seen_cands = [i for i in range(len(offs)) if i not in holdout_set and (offs[i, 1] - offs[i, 0]) >= 512]
        if seen_cands and n_seen_want > 0:
            for d_i in sorted(int(x) for x in rng_seen.choice(seen_cands, size=min(n_seen_want, len(seen_cands)), replace=False)):
                src_i = int(doc_indices[d_i])
                s_txt, _, _ = src_dec.decode_body(src_toks, int(src_offs[src_i, 0]), int(src_offs[src_i, 1]))
                seen_diag_texts.append(s_txt)

        # 4. Fit Directed Token PMI Count Init on non-holdout `/data/train` tokens
        ci_fitted = None
        if int(args.use_count_init) > 0 and len(offs) > 0:
            t_ci0 = time.perf_counter()
            ci_rank = min(int(args.count_init_rank), int(args.hidden) // 2, int(ctok.vocab_size))
            if rank == 0:
                try:
                    if test_fb_mode in ("count_init", "all"):
                        raise RuntimeError("Injected NANOTB_TEST_R0_FALLBACK=count_init")
                    ci_lim = min(1 << 18, max(4096, int(offs[-1, 1]))) if (smoke_mode and args.seq_len < 8192) else (1 << 22)
                    ci_pairs = CI.sample_pairs(
                        toks, offs, holdout_set, ctok.vocab_size, seed=args.seed + 2026,
                        limit=ci_lim, window=min(4096, max(128, int(args.seq_len))),
                    )
                    ci_cpu = CI.factors(ci_pairs, ctok.vocab_size, rank=ci_rank, seed=args.seed + 2027, device="cpu")
                    del ci_pairs
                except Exception as e_ci:
                    traceback.print_exc()
                    print(f"[count_init_fallback] status=failed err={e_ci!r}", flush=True)
                    ci_cpu = None
            else:
                ci_cpu = None
            has_ci = torch.tensor([1 if (rank == 0 and ci_cpu is not None) else 0], dtype=torch.int32, device=device)
            if use_ddp:
                dist.broadcast(has_ci, src=0)
            if int(has_ci.item()) == 1:
                V_ci = int(ctok.vocab_size)
                if rank == 0:
                    try:
                        di_g = ci_cpu[0].to(device=device, dtype=torch.float32).contiguous()
                        do_g = ci_cpu[1].to(device=device, dtype=torch.float32).contiguous()
                        al_g = ci_cpu[2].to(device=device, dtype=torch.bool).contiguous()
                        ar_g = ci_cpu[3].to(device=device, dtype=torch.bool).contiguous()
                        eff_r = torch.tensor([int(di_g.shape[1])], dtype=torch.int32, device=device)
                    except Exception:
                        traceback.print_exc()
                        di_g = do_g = al_g = ar_g = None
                        eff_r = torch.tensor([-1], dtype=torch.int32, device=device)
                else:
                    eff_r = torch.zeros(1, dtype=torch.int32, device=device)
                if use_ddp:
                    dist.broadcast(eff_r, src=0)
                r_ci = int(eff_r.item())
                if r_ci > 0:
                    if rank != 0:
                        di_g = torch.empty((V_ci, r_ci), dtype=torch.float32, device=device)
                        do_g = torch.empty((V_ci, r_ci), dtype=torch.float32, device=device)
                        al_g = torch.empty((V_ci,), dtype=torch.bool, device=device)
                        ar_g = torch.empty((V_ci,), dtype=torch.bool, device=device)
                    if use_ddp:
                        for t_b in (di_g, do_g, al_g, ar_g):
                            dist.broadcast(t_b, src=0)
                    ci_fitted = (di_g, do_g, al_g, ar_g)
                    if rank == 0:
                        print(f"[count_init] rank={r_ci} active=({int(al_g.sum())},{int(ar_g.sum())})/{V_ci} fit_s={time.perf_counter()-t_ci0:.2f}s", flush=True)
            del ci_cpu

        # 5. Build Constant-N_loc 3-Stage Progressive Context Schedule (`8K x 32 -> 16K x 16 -> 32K x 8`, `0s` recompile)
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if int(args.prog_stages) >= 3 and T_final >= 1024 and (args.max_steps == 0 or args.max_steps >= 6):
            stages = [
                (max(128, T_final // 4), B_final * 4, float(args.prog_s1_end)),
                (max(256, T_final // 2), B_final * 2, float(args.prog_s2_end)),
                (T_final, B_final, 2.0),
            ]
        elif int(args.prog_stages) >= 1 and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 4):
            stages = [(max(128, T_final // 2), B_final * 2, float(args.prog_s1_end)), (T_final, B_final, 2.0)]
        else:
            stages = [(T_final, B_final, 2.0)]
        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

        layer_windows = [(-1 if (l_i + 1) % 6 == 0 else int(args.sliding_window_size)) for l_i in range(int(args.layers))]

        def pack_fn(T_stage: int, ep: int):
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=min(int(args.ctx_warmup), T_stage // 4),
                epoch=ep, layer_windows=layer_windows,
            )

        epoch_cache = {}
        for (T_s, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        # 6. Instantiate MultiScale-32K Inkling 2 Mini + VE + LogitSoftcap + CountInit + SurfaceEmbedding + ShardedInklingMuonH
        # 01:35 UTC & N2 rule: force checkpoint_loop=True whenever loop_num_passes > 1
        eff_ckpt_loop = True if int(args.loop_num_passes) > 1 else bool(args.checkpoint_loop)
        mcfg = dict(
            M.CONFIG,
            vocab=ctok.vocab_size,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            seq_len=T_final,
            hidden=int(args.hidden),
            inter=int(args.inter),
            layers=int(args.layers),
            loop_start=int(args.loop_start),
            loop_end=int(args.loop_end),
            loop_num_passes=int(args.loop_num_passes),
            n_layers_per_attn_res_block=int(args.n_layers_per_attn_res_block),
            loop_gate_rank=int(args.loop_gate_rank),
            heads=int(args.heads),
            kv_heads=int(args.kv_heads),
            head_dim=int(args.head_dim),
            qk_l2_clip_threshold=2.0 * math.sqrt(float(args.head_dim)),
            sliding_window_size=int(args.sliding_window_size),
            rel_extent=int(args.rel_extent),
            laplace_32k=bool(args.laplace_32k),
            kv_head_dilate=bool(args.kv_head_dilate),
            mlp_first=bool(args.mlp_first),
            pmi_unigram_bias=bool(args.pmi_unigram_bias),
            num_ve_tables=int(args.num_ve_tables),
            ve_gate_dim=int(args.ve_gate_dim),
            ve_gate_init_bias=float(args.ve_gate_init_bias),
            logit_softcap=bool(args.logit_softcap),
            checkpoint_loop=eff_ckpt_loop,
            emb_drop=float(args.emb_drop),
        )
        use_softcap = bool(mcfg["logit_softcap"])
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)
        if ci_fitted is not None:
            CI.install(model.embed.weight, model.lm_head.weight, ci_fitted, special_ids=ctok.special_tokens.values())
            del ci_fitted
        if model.lm_bias is not None:
            V_ub = int(ctok.vocab_size)
            if rank == 0:
                try:
                    t_ub0 = time.perf_counter()
                    cnt_ub = np.zeros(V_ub, dtype=np.int64)
                    n_tok_ub = int(len(toks))
                    for s_ub in range(0, n_tok_ub, 16_777_216):
                        sl_ub = np.asarray(toks[s_ub:min(n_tok_ub, s_ub + 16_777_216)], dtype=np.int64)
                        cnt_ub += np.bincount(sl_ub, minlength=V_ub)[:V_ub]
                    ell_ub = np.log(cnt_ub.astype(np.float64) + 1.0)
                    if 0 <= int(ctok.bos_id) < V_ub:
                        ell_ub[int(ctok.bos_id)] = float(ell_ub.min())
                    b_ub = torch.from_numpy((ell_ub - float(ell_ub.mean())).astype(np.float32)).to(device=device)
                    print(
                        f"[pmi_unigram_bias] V={V_ub} std={float(b_ub.std().item()):.3f} "
                        f"range=[{float(b_ub.min().item()):.2f},{float(b_ub.max().item()):.2f}] "
                        f"fit_s={time.perf_counter()-t_ub0:.2f}s",
                        flush=True,
                    )
                except Exception:
                    traceback.print_exc()
                    b_ub = torch.zeros((V_ub,), dtype=torch.float32, device=device)
            else:
                b_ub = torch.empty((V_ub,), dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(b_ub, src=0)
            model.lm_bias.copy_(b_ub)
            del b_ub
        if int(args.use_surface_emb) > 0 and mcfg["hidden"] % 8 == 0:
            srows = LX.surface_rows(ctok.pb, tagger.canon_lut, ctok.special_tokens.values())
            model.attach_surface_rows(srows)
            if rank == 0:
                print("[lexical] grouped row cardinalities", [int(torch.unique(srows[:, i]).numel()) for i in range(3)], flush=True)

        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        if not args.smem_ce and device.type == "cuda":
            for sc_flag in (False, True):
                CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size, sc_flag)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device) if args.smem_ce else False

        opt = OZ.ShardedInklingMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(args.horizon_b2), mom_warm_steps=160, emb_wd=float(args.wd_emb),
        )
        if args.compile and device.type == "cuda":
            opt.warmup_compiled_helpers()

        use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
        mtp_cap = min(int(args.mtp_cap), max_local_toks)
        if use_mtp:
            mtp_mod = ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
            mtp_mod.init_weights(args.seed)
            mtp_params = list(mtp_mod.parameters())
            mtp_flat_buf = torch.zeros(sum(p.numel() for p in mtp_params), dtype=torch.float32, device=device)
            mtp_flat_views, off_m = [], 0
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
                chunk=mtp_cap, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1,
                alloc_wgrad=False, lm_bias=model.lm_bias,
            )
            mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
        else:
            mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
            mtp_params = []

        orphan_sc = float(args.orphan_scale)
        w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0], dtype=torch.float32, device=device)
        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_sc], dtype=torch.float32, device=device)
        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_sc], dtype=torch.float32, device=device)
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True], dtype=torch.bool, device=device)
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        has_conj_vocab = (int(np.sum(tagger.phi_arr >= 0)) > 0) and (args.beta_conj_max > 0.0)

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
            lm_bias=model.lm_bias,
        )
        args_stats_out = [torch.zeros((), dtype=torch.float32, device=device), torch.zeros((), dtype=torch.float32, device=device)]

        peak_lr = 0.02 * float(args.lr_mult)
        peak_adam_lr = 0.008 * float(args.lr_mult)
        peak_mtp_lr = 0.003 * float(args.lr_mult)
        head_works = []
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

        def compute_aux_schedules(t_frac: float):
            if t_frac <= args.anneal_start:
                af_dead = af_src = 1.0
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

        def run_step(batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float, t_frac_cur: float = 0.0, prof_tag=None):
            ids, cu, mx, tgt, cat_tgt, valid = batch_tuple
            do_prof = (prof_tag is not None) and (rank == 0) and (device.type == "cuda")
            if do_prof:
                ev0, ev1, ev2, ev3, ev4 = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                ev0.record()
            vf = valid.to(torch.float32)
            cat_idx = cat_tgt.long()
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur)
            w_lut_cur = af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut + w6_cur * w_synth_lut + w7_cur * w_copy_lut
            w_tot = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf
            conj_tgt = torch.where(conj_cat_lut.index_select(0, cat_idx) & valid, phi_lut_gpu.index_select(0, tgt), -1) if beta_conj_cur > 0.0 else None

            mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)
            idx2 = idx3 = w2_sel = w3_sel = None
            w2_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_sum = torch.zeros((), dtype=torch.float32, device=device)
            if mtp_active:
                N_loc = valid.shape[0]
                if lam2_cur > 0.0 and N_loc >= 2:
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * (valid[:-1] & valid[1:]).to(torch.float32)
                    w2_sel, idx2 = torch.topk(w2_cand, k=min(mtp_cap, N_loc - 1), largest=True, sorted=False)
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * (valid[:-2] & valid[1:-1] & valid[2:]).to(torch.float32)
                    w3_sel, idx3 = torch.topk(w3_cand, k=min(mtp_cap, N_loc - 2), largest=True, sorted=False)
                    w3_sum = w3_sel.sum()

            w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if (use_ddp and world > 1) else None

            opt.zero_grads()
            if mtp_flat_buf is not None:
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv
            head_works.clear()

            if lr_cur > 0.0:
                d_st, d_en = float(args.drop_decay_start), float(args.swa_start_frac)
                d_sc = 1.0 if t_frac_cur <= d_st else (0.0 if t_frac_cur >= d_en else 1.0 - (t_frac_cur - d_st) / max(1e-6, d_en - d_st))
                emb_d_cur, head_d_cur = float(args.emb_drop) * d_sc, float(args.head_drop) * d_sc
            else:
                emb_d_cur = head_d_cur = 0.0

            model.emb_drop_p = emb_d_cur
            try:
                h = model.hidden(ids, cu, mx)
            finally:
                model.emb_drop_p = 0.0
            if do_prof:
                ev1.record()

            h_ce = F.dropout(h, p=head_d_cur, training=True) if head_d_cur > 0.0 else h
            loss_main = CK.FusedDenseBF16CE.apply(
                h_ce, opt.head_act, tgt, w_tot, a_mask, w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True, use_softcap,
            )
            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    z2 = mtp_mod.head2(h.index_select(0, idx2), model.embed_tokens(tgt.index_select(0, idx2)).detach())
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt.index_select(0, idx2 + 1), w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, use_softcap,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    z3 = mtp_mod.head3(
                        h.index_select(0, idx3),
                        model.embed_tokens(tgt.index_select(0, idx3)).detach(),
                        model.embed_tokens(tgt.index_select(0, idx3 + 1)).detach(),
                    )
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt.index_select(0, idx3 + 2), w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, use_softcap,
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

            st = opt.step(lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works, mom_cd_frac=mom_cd_cur, batch_mult=1.0)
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

        # 7. Unclocked compile & allocator warmup at peak `(T_final, B_final)` first, then restore exact CPU-cached init weights
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        warm_stages = list(reversed(stages)) if device.type == "cuda" else [stages[-1]]
        seen_nloc = set()
        for w_i, (T_s, B_s, _) in enumerate(warm_stages):
            nloc_s = (B_s // world) * T_s
            if nloc_s in seen_nloc and w_i > 0:
                continue
            seen_nloc.add(nloc_s)
            n_warm = 2 if (w_i == 0 and args.compile and device.type == "cuda") else 1
            warm_loader = StageLoader(
                toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                orphan_damp=bool(args.orphan_damp),
            )
            for k_w in range(n_warm):
                b_warm = warm_loader.next(device)
                run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=(0.05 if k_w == 0 else 0.80))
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

        # Precompute CPU holdout window specs once (`0B` GPU HBM during loop; reused for `[curve]` & post-loop SWA)
        eos_id_s = int(mcfg["eos_id"])
        n_cal_docs = min(len(holdout_texts), 2 if smoke_mode else int(args.max_cal_docs))
        try:
            hold_specs, hold_bytes_loc = prepare_window_specs(holdout_texts, ctok, T_final, n_cal_docs, smoke_mode=smoke_mode)
        except Exception:
            traceback.print_exc()
            hold_specs, hold_bytes_loc = [], 0.0
        hb_t = torch.tensor([hold_bytes_loc if rank == 0 else 0.0], dtype=torch.float64, device=device)
        if use_ddp:
            dist.all_reduce(hb_t, op=dist.ReduceOp.SUM)
        hold_bytes = float(hb_t[0].item())
        my_hold_specs = hold_specs[rank::world]

        def _materialize_wins(spec_list: list):
            wins = []
            for sf_w, w_ids_l, w_sm_np in spec_list:
                ids_1d = torch.tensor(w_ids_l, dtype=torch.long, device=device)
                cu_r, mx_r = M.doc_boundaries(ids_1d[None], eos_id=eos_id_s)
                sm_r = torch.from_numpy(w_sm_np).to(device=device, dtype=torch.bool)
                wins.append((sf_w, ids_1d, cu_r, mx_r, sm_r))
            return wins

        curve_steps_set = set()
        for tok_cs in str(args.curve_eval_steps).split(","):
            tok_cs = tok_cs.strip()
            if tok_cs.isdigit() and int(tok_cs) > 0:
                curve_steps_set.add(int(tok_cs))
        curve_log = []

        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac = stages[0]
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0, orphan_damp=bool(args.orphan_damp),
        )
        first_batch = loader.next(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        wall_setup_s = time.perf_counter() - t_wall0
        ws_t = torch.tensor([wall_setup_s if rank == 0 else 0.0], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(ws_t, src=0)
        wall_setup_s = float(ws_t.item())

        post_reserve_s = 14.0 + (8.0 if args.use_swa else 0.0)
        eff_wall_cap = min(raw_budget_s, float(args.target_train_wall)) if args.target_train_wall > 0.0 else raw_budget_s
        hard_judge_cap = min(raw_budget_s, 8400.0)
        budget_s = max(20.0, eff_wall_cap - wall_setup_s - post_reserve_s)
        p_counts = model.param_counts()
        if rank == 0:
            print(
                f"[setup] wall={wall_setup_s:.1f}s tok_fit={retok_stats['tok_fit_s']:.1f}s retok={retok_stats['retok_s']:.1f}s "
                f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={tagger.conj_stats} "
                f"params={p_counts['total_params']/1e6:.2f}M(ve_emb={p_counts['ve_embed_params']/1e6:.2f}M,"
                f"non_emb={p_counts['non_embed_params']/1e6:.2f}M,logical={p_counts['logical_total_params']/1e6:.2f}M) "
                f"laplace_32k={mcfg['laplace_32k']} logit_softcap={use_softcap} ckpt_loop={mcfg['checkpoint_loop']} smem_ce={smem_ok} "
                f"stages={stages} max_steps={args.max_steps} train_budget={budget_s:.1f}s (target_wall={eff_wall_cap:.1f}s)",
                flush=True,
            )

        # 8. Clocked Training Loop
        step = 0
        stage_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        stage_log = []
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
        elapsed_s = 0.0
        avg_dt = 0.14
        last_sync_step = 0
        last_sync_tot = 0.0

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
                step=step, t_frac=t_frac_sched, peak_lr=peak_lr, warmup_steps=args.warmup_steps,
                wsd_decay=args.wsd_decay, min_lr_frac=args.min_lr_frac,
                anneal_start=args.anneal_start, anneal_min=anneal_min, mom_cooldown=bool(args.mom_cooldown),
            )
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 20 else None
            loss, st = run_step(batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur, t_frac_cur=t_frac_sched, prof_tag=prof_tag)

            if args.use_swa and t_frac_sched >= args.swa_start_frac and (step % max(1, int(args.swa_every)) == 0):
                cd_p = min(1.0, max(0.0, (t_frac_sched - args.swa_start_frac) / max(1e-6, 1.0 - args.swa_start_frac)))
                opt.swa_update(weight=1.0 + 2.0 * cd_p)

            go = clock.stop()

            near_boundary = (
                step <= 4 or (step % 8 == 0) or (not go)
                or (step in curve_steps_set)
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (args.max_steps == 0 and elapsed_s >= max(0.0, budget_s - 20.0))
            )
            if near_boundary:
                if rank == 0:
                    try:
                        if test_fb_mode in ("clock", "all") and step == 1:
                            raise RuntimeError("Injected NANOTB_TEST_R0_FALLBACK=clock")
                        ctrl_t[0] = float(clock.total())
                    except Exception:
                        traceback.print_exc()
                        ctrl_t[0] = float(elapsed_s + max(1e-3, avg_dt))
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t.item())
                if step > last_sync_step:
                    avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot, last_sync_step, elapsed_s = new_tot, step, new_tot
            else:
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

            if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = elapsed_s
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}Kx{cur_B}) "
                    f"t={tot_r0:6.1f}s step_s={stg_dt/max(1,stage_steps):.4f}s tok/s={(stage_steps*cur_B*cur_T)/stg_dt/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} lr={lr_cur:.5f} af={af_cur:.2f} "
                    f"mcd={mom_cd_cur:.2f} gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                    flush=True,
                )

            if (step in curve_steps_set) and hold_bytes > 0.0 and (args.max_steps <= 0 or step < args.max_steps):
                t_cv0 = time.perf_counter()
                model.eval()
                try:
                    tmp_wins = _materialize_wins(my_hold_specs)
                    cv_bpb = eval_sharded_specs_bpb(
                        model, tmp_wins, hold_bytes, device, use_ddp,
                        num_passes=mcfg["loop_num_passes"], W_override=opt.head_act,
                    )
                    del tmp_wins
                finally:
                    model.train()
                cv_dt = time.perf_counter() - t_cv0
                rec_cv = {
                    "step": int(step),
                    "tokens_B": round(total_tokens / 1e9, 4),
                    "clocked_s": round(elapsed_s, 2),
                    "unseen_holdout_p3_bpb": round(cv_bpb, 6),
                    "eval_s": round(cv_dt, 2),
                }
                curve_log.append(rec_cv)
                if rank == 0:
                    print(
                        f"[curve] step={step} tokens={total_tokens/1e9:.3f}B clocked={elapsed_s:.1f}s "
                        f"unseen_holdout_p3_bpb={cv_bpb:.6f} eval_s={cv_dt:.2f}s",
                        flush=True,
                    )

            wall_now_t = torch.tensor(
                [(time.perf_counter() - t_wall0) if rank == 0 else 0.0], dtype=torch.float32, device=device
            )
            if use_ddp and near_boundary:
                dist.broadcast(wall_now_t, src=0)
            wall_now_s = float(wall_now_t.item()) if (not use_ddp or near_boundary) else elapsed_s + wall_setup_s
            hard_wall_stop = near_boundary and (wall_now_s >= max(30.0, hard_judge_cap - post_reserve_s))
            stop_wall = (args.max_steps == 0 and (elapsed_s >= budget_s or (near_boundary and wall_now_s >= eff_wall_cap - post_reserve_s)))
            if not go or hard_wall_stop or stop_wall or (args.max_steps > 0 and step >= args.max_steps):
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stage_log.append({
                    "stage": cur_stage_idx + 1, "T": cur_T, "B": cur_B, "steps": stage_steps,
                    "end_s": round(elapsed_s, 2), "step_s": round(stg_dt / max(1, stage_steps), 5),
                    "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                })
                break

            t_frac_next = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, budget_s))
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if args.max_steps == 0 and not near_boundary:
                    if rank == 0:
                        try:
                            ctrl_t[0] = float(clock.total())
                        except Exception:
                            traceback.print_exc()
                            ctrl_t[0] = float(elapsed_s + max(1e-3, avg_dt))
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = last_sync_tot = float(ctrl_t.item())
                    last_sync_step = step
                    t_frac_next = elapsed_s / max(1.0, budget_s)
                if t_frac_next >= cur_end_frac:
                    ep_next, frac_next = loader.cursor_state(stage_steps)
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1, "T": cur_T, "B": cur_B, "steps": stage_steps,
                        "end_s": round(elapsed_s, 2), "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                        "handoff": (int(ep_next), round(float(frac_next), 4)),
                    })
                    loader.stop()
                    cur_stage_idx += 1
                    cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next, orphan_damp=bool(args.orphan_damp),
                    )
                    if rank == 0:
                        print(f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} (ep={ep_next}, frac={frac_next:.3f})", flush=True)

        loader.stop()
        loader = None
        if device.type == "cuda":
            torch.cuda.synchronize()
        clocked_total_s = float(clock.total()) if rank == 0 else elapsed_s

        del ce_ws
        if mtp_ws is not None:
            del mtp_ws
        if mtp_mod is not None:
            del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_params
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 9. Post-Loop Frobenius-Sphere Cooldown SWA Selection + Depth Readout Check + Seen/Unseen Diagnostic
        model.eval()
        my_hold_wins = _materialize_wins(my_hold_specs) if hold_bytes > 0.0 else []

        swa_info = {"status": "disabled", "swa_n": int(opt.swa_n), "chosen_alpha": 0.0}
        if args.use_swa and opt.swa_n >= 2 and hold_bytes > 0.0:
            t_swa0 = time.perf_counter()
            opt.snapshot_final_adam()
            alphas = (0.0, 0.5, 1.0) if smoke_mode else (0.0, 0.40, 0.65, 0.85, 1.0)
            bpbs = []
            for alp in alphas:
                opt.sync_swa_blend_to_model(alp, project_sphere=True)
                bpbs.append(eval_sharded_specs_bpb(model, my_hold_wins, hold_bytes, device, use_ddp))
            best_i = int(np.argmin(bpbs))
            best_alpha = float(alphas[best_i])
            opt.sync_swa_blend_to_model(best_alpha, project_sphere=True)
            swa_info = {
                "status": f"selected:{best_alpha:.2f}",
                "swa_n": int(opt.swa_n),
                "chosen_alpha": best_alpha,
                "cand_bpb": {f"{a:.2f}": round(b, 6) for a, b in zip(alphas, bpbs)},
                "swa_s": round(time.perf_counter() - t_swa0, 2),
            }
        else:
            opt.sync_fp32_to_model()
        opt.free_swa()

        # Fold compile-away `surf_rows` into `embed.weight` in-place -> 0 extra params, 0ms inference overhead!
        model.strip_training_aux_()

        unseen_p3_bpb = eval_sharded_specs_bpb(model, my_hold_wins, hold_bytes, device, use_ddp, num_passes=mcfg["loop_num_passes"]) if hold_bytes > 0.0 else None
        unseen_p4_bpb = None
        rem_cap_s = hard_judge_cap if args.max_steps > 0 else eff_wall_cap
        rem_t = torch.tensor([(rem_cap_s - (time.perf_counter() - t_wall0)) if rank == 0 else 0.0], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(rem_t, src=0)
        if hold_bytes > 0.0 and float(rem_t.item()) > 12.0 and (not smoke_mode):
            unseen_p4_bpb = eval_sharded_specs_bpb(model, my_hold_wins, hold_bytes, device, use_ddp, num_passes=mcfg["loop_num_passes"] + 1)
            if int(args.eval_select_passes) > 0 and unseen_p4_bpb is not None and unseen_p3_bpb is not None:
                if unseen_p4_bpb + 0.00025 < unseen_p3_bpb:
                    mcfg["loop_num_passes"] = int(mcfg["loop_num_passes"]) + 1
                    model.c["loop_num_passes"] = mcfg["loop_num_passes"]
        del my_hold_wins

        seen_bpb = None
        rem_t2 = torch.tensor([(rem_cap_s - (time.perf_counter() - t_wall0)) if rank == 0 else 0.0], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(rem_t2, src=0)
        if seen_diag_texts and (smoke_mode or float(rem_t2.item()) > 8.0):
            try:
                seen_specs, seen_bytes_loc = prepare_window_specs(seen_diag_texts, ctok, T_final, min(len(seen_diag_texts), 2 if smoke_mode else 8), smoke_mode=smoke_mode)
            except Exception:
                traceback.print_exc()
                seen_specs, seen_bytes_loc = [], 0.0
            sb_t = torch.tensor([seen_bytes_loc if rank == 0 else 0.0], dtype=torch.float64, device=device)
            if use_ddp:
                dist.all_reduce(sb_t, op=dist.ReduceOp.SUM)
            seen_bytes = float(sb_t[0].item())
            if seen_bytes > 0.0:
                my_seen_wins = _materialize_wins(seen_specs[rank::world])
                seen_bpb = eval_sharded_specs_bpb(model, my_seen_wins, seen_bytes, device, use_ddp, num_passes=mcfg["loop_num_passes"])
                del my_seen_wins

        if device.type == "cuda":
            torch.cuda.synchronize()
        del toks, cats_mmap
        gc.collect()
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

        if rank == 0:
            sd_cpu = model.export_folded_state_dict()
            torch.save(sd_cpu, os.path.join(args.out, "model.pt"))
            wall_final_s = time.perf_counter() - t_wall0
            cfg_out = {
                "model": mcfg,
                "tokenizer_path": tok_src_path,
                "custom_tokenizer": "custom_tok.json",
                "steps": step,
                "tokens": int(total_tokens),
                "clocked_seconds": round(clocked_total_s, 3),
                "train_wall_seconds_est": round(wall_final_s, 3),
                "param_counts": p_counts,
                "stage_log": stage_log,
                "curve_log": curve_log,
                "swa_info": swa_info,
                "diag": {
                    "seen_train_bpb": round(seen_bpb, 6) if seen_bpb is not None else None,
                    "unseen_holdout_p3_bpb": round(unseen_p3_bpb, 6) if unseen_p3_bpb is not None else None,
                    "unseen_holdout_p4_bpb": round(unseen_p4_bpb, 6) if unseen_p4_bpb is not None else None,
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f_cfg:
                json.dump(cfg_out, f_cfg, indent=2)
            print(
                f"[done] steps={step} tokens={total_tokens/1e9:.3f}B clocked={clocked_total_s:.2f}s wall={wall_final_s:.2f}s "
                f"swa={swa_info} curve={curve_log} diag={cfg_out['diag']} stages={stage_log}",
                flush=True,
            )
    finally:
        if loader is not None:
            loader.stop()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
        gc.collect()
        if rank == 0 and retok_tmp_dir and os.path.isdir(retok_tmp_dir):
            shutil.rmtree(retok_tmp_dir, ignore_errors=True)
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    _run_main()


