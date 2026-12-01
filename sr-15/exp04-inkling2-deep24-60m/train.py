"""Faithful Official 24-Layer Inkling 2 Mini Pure-Trunk Training Pipeline (`sr-15/exp04-inkling2-deep24-60m`).

Group A (`[A][60m]` confirmation of `sr-15/exp03` depth-scaled `12L -> Official 24L`), Rule-1 compliant:
  - Official 24L Inkling 2 Mini trunk (`D=768, I=2048, 24 layers = 6 prelude + 12 core x 3 passes + 6 coda = 48 visits,
    block_size=6, 5:1 sliding-1024 : full-32K -> 8x Full-32K visits ending every AttnRes block, 3:1 GQA,
    static/dynamic 4-tap short convs, input-conditioned relative lag bias, Block AttnRes + cross-pass MessageGate,
    Softcapped SwiGLU`),
  - Group-D SM90 Triton kernels (`sr-72` in-SRAM RelLag Attn + hoisted bounds, `sr-71` BlockAttnRes, `sr-55` ordered mix,
    `sr-56` fast `<think>` span tagger) gated by a live H100 equivalence + speed check before `clock.init()`,
  - Zero pointer / copy-mixer / test-time adaptation (`M.test_time_adaptation = False`),
  - `CopyTikTok` (`HOMO_V8_SYM_QUOTE_PAT`, 32K lossless byte-level BPE) + fold-away `SurfaceEmbedding`,
  - 10-category role-weighted `HomoConj` BF16 SMEM cross-entropy + annealed `TF-MTP-{2,3}`,
  - ZeRO-1 sharded `r <= c` `MuonH` + `AdamH` + `AdamW` + Frobenius-Sphere SWA + `p in {3, 4}` inference check,
  - Constant `N_loc` curriculum (`0` `torch.compile` recompiles) + equal-token & equal-time curve + mem-gap logging.
"""
import os

# Per-rank isolated /tmp JIT caches BEFORE `import torch` / `triton` to avoid shared filesystem lock races
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import collections
import datetime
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

import numpy as np
import torch
import torch._dynamo
import torch.distributed as dist
import torch.nn.functional as F

# KNOWN_FAILURES.md #7: Inkling 2 Mini + MTP has 9 canonical 2-D shapes (> default Dynamo limit 8)
torch._dynamo.config.recompile_limit = max(getattr(torch._dynamo.config, "recompile_limit", 8), 128)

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

    # Wall-clock & step pacing (`KNOWN_FAILURES.md` #1: pace internally via perf_counter; omit "seconds" in budget.json)
    ap.add_argument("--train_wall_s", type=float, default=float(os.environ.get("TRAIN_WALL_S", "3390.0")))
    ap.add_argument("--post_reserve_s", type=float, default=25.0)
    ap.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", "0")))
    ap.add_argument("--curve_every_steps", type=int, default=500)
    ap.add_argument("--log_every", type=int, default=50)

    # Official 24-Layer Inkling 2 Mini trunk dimensions (`6 + 3x12 + 6 = 48` logical visits, `block_size=6`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--inter", type=int, default=2048)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=6)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--loop_start", type=int, default=6)
    ap.add_argument("--loop_end", type=int, default=18)
    ap.add_argument("--loop_num_passes", type=int, default=3)
    ap.add_argument("--loop_gate_rank", type=int, default=16)
    ap.add_argument("--checkpoint_loop", type=int, default=-1)  # -1 = auto-probe peak VRAM (disable ckpt if <=66 GiB)
    ap.add_argument("--use_surface_embed", type=int, default=1)
    ap.add_argument("--use_groupd_kernels", type=int, default=1)
    ap.add_argument("--emb_drop_p", type=float, default=0.02)
    ap.add_argument("--bos_align", type=int, default=1)

    # MuonH + AdamH + AdamW schedule (depth-scaled 1/sqrt(2) from exp03 0.45 -> 0.405 for 24->48 logical visits)
    ap.add_argument("--lr_mult", type=float, default=float(os.environ.get("LR_MULT", "0.405")))
    ap.add_argument("--base_muon_lr", type=float, default=0.02)
    ap.add_argument("--base_adam_lr", type=float, default=0.008)
    ap.add_argument("--warmup_steps", type=int, default=50)
    ap.add_argument("--wsd_decay", type=float, default=0.76)
    ap.add_argument("--min_lr_frac", type=float, default=0.02)
    ap.add_argument("--muon_momentum", type=float, default=0.95)
    ap.add_argument("--muon_cooldown_mom", type=float, default=0.88)
    ap.add_argument("--swa_start", type=float, default=0.82)
    ap.add_argument("--swa_every", type=int, default=12)
    ap.add_argument("--probe_pass4", type=int, default=1)

    # 10-category role-weighted HomoConj-CE + annealed TF-MTP-{2,3}
    ap.add_argument("--w_args_synth", type=float, default=1.0)
    ap.add_argument("--w_args_copy", type=float, default=0.72)
    ap.add_argument("--w_orphan_copy", type=float, default=0.45)
    ap.add_argument("--orphan_prefix", type=int, default=1536)
    ap.add_argument("--w_copy_src", type=float, default=0.14)
    ap.add_argument("--w_tc_shell", type=float, default=0.22)
    ap.add_argument("--w_reply", type=float, default=0.10)
    ap.add_argument("--w_think_dead", type=float, default=0.06)
    ap.add_argument("--w_user", type=float, default=0.04)
    ap.add_argument("--w_sys", type=float, default=0.005)
    ap.add_argument("--w_tool_dead", type=float, default=0.02)
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.30)
    ap.add_argument("--beta_conj", type=float, default=0.08)
    ap.add_argument("--use_mtp", type=int, default=1)
    ap.add_argument("--mtp_w2", type=float, default=0.18)
    ap.add_argument("--mtp_w3", type=float, default=0.10)
    ap.add_argument("--mtp_stop_frac", type=float, default=0.85)
    ap.add_argument("--ce_chunk", type=int, default=4096)

    # Tokenizer fit, retok, & golden-epoch selection
    ap.add_argument("--tok_fit_docs", type=int, default=1536)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=72.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=35.0)
    ap.add_argument("--meta_timeout_s", type=float, default=480.0)
    ap.add_argument("--holdout_docs", type=int, default=32)
    ap.add_argument("--seen_probe_docs", type=int, default=16)
    ap.add_argument("--n_shards", type=int, default=8)
    ap.add_argument("--tier_a_frac", type=float, default=0.62)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.45)
    ap.add_argument("--dup_rel", type=float, default=0.25)
    ap.add_argument("--ctx_warmup", type=int, default=4096)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--compile", type=int, default=1)

    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


# ----------------------------------------------- async streaming metadata scanner (`python -I`)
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
        s = pa.input_stream(file_path, compression="gzip", buffer_size=16777216)
        try:
            while True:
                buf = s.read(16777216)
                if not buf:
                    break
                yield buf
            return
        finally:
            s.close()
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
                    if len(hdr_buf) >= 1024:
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
    """Rank-0 child-process (`python -I`) streaming metadata scanner overlapped with BPE fit & retokenization."""

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 480.0):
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
    name = _extract_repo_name_str(s, user_start=user_start)
    return _hash64_nonzero(name.encode("utf-8")) if name else 0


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
    max_mb: float = 72.0,
    tc_frac: float = 0.10,
) -> M.CopyTikTok:
    """Fits lossless `CopyTikTok` byte-level BPE across full repo breadth on `--data/train` ONLY."""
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

    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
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
    need = int(est_bytes * 2.6) + (4 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


def load_source_tokens(split_dir: str):
    toks = np.memmap(os.path.join(split_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    off = np.load(os.path.join(split_dir, "offsets.npy"))
    return toks, off


class ToolArgsTokenTagger:
    """Exact byte-level + escape-aware 2-gram 10-category classifier operating on CopyTikTok uint16 slices."""

    def __init__(self, tok: M.CopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.think_open_id = tok.token_to_id("<think>")
        self.think_close_id = tok.token_to_id("</think>")
        nl_ids = tok.encode("\n")
        self.nl_id = int(nl_ids[0]) if (len(nl_ids) == 1 and tok.pb[int(nl_ids[0])] == b"\n") else -1
        self.all_nonempty = bool(len(self.pb_lens) > 0 and (self.pb_lens > 0).all())
        self.fast_think_ok = (
            self.all_nonempty
            and self.think_open_id is not None
            and self.think_close_id is not None
        )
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
                    body_cat = loc_cat[:len(body_ids)]
                    b0 = int(body_ids[0])
                    th_end_tok = -1
                    if self.fast_think_ok:
                        if b0 == self.think_open_id:
                            ch = np.flatnonzero(body_ids[1:] == self.think_close_id)
                            th_end_tok = (2 + int(ch[0])) if len(ch) > 0 else len(body_ids)
                        elif b0 == self.nl_id:
                            if len(body_ids) >= 2 and int(body_ids[1]) == self.think_open_id:
                                ch = np.flatnonzero(body_ids[2:] == self.think_close_id)
                                th_end_tok = (3 + int(ch[0])) if len(ch) > 0 else len(body_ids)
                            else:
                                th_end_tok = 1

                    if th_end_tok >= 0:
                        if th_end_tok > 0:
                            body_cat[:th_end_tok] = 3
                            if th_end_tok >= 48:
                                th_toks = body_ids[:th_end_tok].astype(np.uint64)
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
                                    loop_th = np.zeros(th_end_tok, dtype=bool)
                                    for k4 in np.flatnonzero(rep_mask):
                                        u4 = int(inv4[k4])
                                        seen4[u4] += 1
                                        if seen4[u4] >= 4:
                                            loop_th[k4:k4 + 4] = True
                                    if bool(loop_th.any()):
                                        body_cat[:th_end_tok][loop_th] = 9

                        if th_end_tok < len(body_ids):
                            post_ids = body_ids[th_end_tok:]
                            post_raw = b"".join(pb[int(t)] for t in post_ids)
                            if b"<tool_call>" in post_raw:
                                tc_spans = [m.span() for m in TOOL_B.finditer(post_raw)]
                                if tc_spans:
                                    post_cat = body_cat[th_end_tok:]
                                    post_ends = np.cumsum(pb_lens[post_ids], dtype=np.int64)
                                    for a_sp, b_sp in tc_spans:
                                        i0, i1 = post_ends.searchsorted((a_sp, b_sp), side="right")
                                        post_cat[i0:i1] = 5
                                    for m_ag in ARGS_B.finditer(post_raw):
                                        a_sp, b_sp = m_ag.span(1)
                                        i0, i1 = post_ends.searchsorted((a_sp, b_sp), side="right")
                                        post_cat[i0:i1] = 6
                    else:
                        b_raw = b"".join(pb[int(t)] for t in body_ids)
                        lens = pb_lens[body_ids]
                        ends = np.cumsum(lens, dtype=np.int64)
                        last_b = ends - 1
                        valid_tok = lens > 0

                        pos = 1 if b_raw.startswith(b"\n") else 0
                        if b_raw.startswith(b"<think>", pos):
                            mt = THINK_B.match(b_raw, pos)
                            pos = mt.end() if mt else len(b_raw)

                        is_think = valid_tok & (last_b < pos)
                        body_cat[is_think] = 3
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


def _find_first_asst_pos(head: np.ndarray, tagger) -> int:
    if tagger is None or not getattr(tagger, "enabled", False):
        return -1
    for p in np.flatnonzero(head == tagger.sh_id):
        p_i = int(p)
        if tagger._match_role(head, p_i, tagger.asst_ids, tagger.eh_id):
            return p_i
    return -1


# -------------------------------------------- 64-worker pre-CUDA fused retok + 10-cat tagging (`/dev/shm`)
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
            if s:
                try:
                    ids_body = ctok._enc.encode_to_numpy(s, allowed_special="all")
                except UnicodeEncodeError:
                    ids_body = np.asarray(ctok.encode(s), dtype=np.uint32)
            else:
                ids_body = ()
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


def run_pre_cuda_fused_setup(args, rank: int, t_start_epoch: float):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU before NCCL init."""
    global _FUSED_SETUP_CTX
    if os.path.exists(os.path.join(args.data, "tokens.bin")):
        train_dir = args.data
        data_root = os.path.dirname(os.path.abspath(args.data))
    else:
        train_dir = os.path.join(args.data, "train")
        data_root = args.data
    tok_src_path = M.resolve_tokenizer_path(os.path.join(data_root, "tokenizer.json"), data_root)
    src_toks, src_offs = load_source_tokens(train_dir)
    src_dec = SourceDecoder(tok_src_path)
    ready_flag = os.path.join(args.out, "_setup_ready.json")
    err_flag = os.path.join(args.out, "_setup_err.txt")

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        for fp in (ready_flag, err_flag):
            if os.path.exists(fp):
                try:
                    os.unlink(fp)
                except OSError:
                    pass
        try:
            meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)
            t_tok0 = time.perf_counter()
            pre_hold_src = set()
            if args.holdout_docs > 0 and len(src_offs) >= 128:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(len(src_offs), size=min(128, len(src_offs) // 8), replace=False)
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

            t_retok0 = time.perf_counter()
            tagger = ToolArgsTokenTagger(ctok)
            n_total = len(src_offs)
            n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
            n_workers = min(64, max(1, n_cpu - 2))

            if 0 < args.max_steps <= 16 and args.seq_len < 8192:
                n_use = min(n_total, max(128, args.max_steps * args.batch * 12))
                cal_mb_s = 0.0
            else:
                cal_n = min(n_total, 24)
                cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
                cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
                cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
                tc0 = time.perf_counter()
                for s_cal in cal_texts:
                    try:
                        ctok._enc.encode_to_numpy(s_cal, allowed_special="all")
                    except UnicodeEncodeError:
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
        repo_fb_list, meta_scanner, tmp_dir, ready_info,
    )


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


# ---------------------- Holdout/Seen Probe Selection + Golden-Ratio Epoch Resampler + Serpentine FFD
def pick_unseen_holdout_docs(offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int):
    """Picks up to `k_holdout` singleton-repo (or singleton-prompt) sessions strictly from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < max(32, k_holdout * 2):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(256, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.92))))

    if meta is not None:
        res_arr, repos, _ = meta
        rc = collections.Counter(r for r in repos if r)
        # Prefer resolved singleton-repo sessions when metadata is present so val BPB tracks resolved dev BPB
        singletons = [
            i for i in range(n)
            if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l and (res_arr[i] != 0)
        ]
        if len(singletons) < k_holdout:
            extra_s = [
                i for i in range(n)
                if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l and i not in set(singletons)
            ]
            singletons.extend(extra_s)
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


def pick_seen_probe_docs(offs: np.ndarray, meta, holdout_set: set, k_seen: int, seed: int, seq_len: int):
    """Picks `k_seen` multi-session-repo sessions INCLUDED in training to monitor the repo memorization gap."""
    n = len(offs)
    if k_seen <= 0 or n <= len(holdout_set):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(256, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.92))))
    cands = []
    if meta is not None:
        res_arr, repos, _ = meta
        rc = collections.Counter(r for r in repos if r)
        cands = [
            i for i in range(n)
            if i not in holdout_set and repos[i] and rc[repos[i]] >= 4 and min_l <= lens[i] <= max_l and (res_arr[i] != 0)
        ]
    if len(cands) < k_seen:
        extra = [i for i in range(n) if i not in holdout_set and i not in set(cands) and min_l <= lens[i] <= max_l]
        cands.extend(extra)
    rng = np.random.default_rng((seed, 161803))
    rng.shuffle(cands)
    return sorted(int(x) for x in cands[:k_seen])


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
    """Within-Repo Token-Weighted Normalized Adaptive Selection, strictly excluding `holdout_set`."""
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
        use_repo = use_res = use_inst = False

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
            if not is_hold[i]:
                key = insts[i] if insts[i] else f"__h_{int(prompt_hashes[i])}"
                by_inst[key].append(i)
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

    # Do NOT divide by per-repo `mean_q`: dividing cancels `res0_rel` and `dup_rel` on `res=0`-only / singleton repos
    # (crediting sr-39 #a9cebe1 & sr-42 #e19a02b).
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
    """Golden-Ratio Antithetic Cross-Epoch Systematic PPS Sampler (strictly excluding `holdout_set`)."""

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
    """Exact 24-visit causal attention-area cost (5:1 sliding-1024 : full-32K across prelude + looped core + coda)."""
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
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` for Inkling 2 Mini (`KNOWN_FAILURES.md` #5 safe)."""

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
        rem = max(0, int(steps_consumed))
        while rem > 0:
            key = (self.T, ep)
            if key in self.epoch_cache:
                bins = self.epoch_cache[key][0]
            else:
                bins = self.bins
            n_st = max(1, (len(bins) + self.B - 1) // self.B)
            avail = max(1, n_st - pos)
            if rem < avail:
                pos += rem
                rem = 0
            else:
                rem -= avail
                ep += 1
                pos = 0
        key_f = (self.T, ep)
        n_st_f = max(1, (len(self.epoch_cache[key_f][0]) + self.B - 1) // self.B) if key_f in self.epoch_cache else self.n_ep_steps
        return ep, float(pos) / float(n_st_f)

    def start(self):
        if not self._started:
            self._started = True
            self._thr = threading.Thread(target=self._run, daemon=True)
            self._thr.start()

    def _release_in_flight(self):
        if self._in_flight_slot is not None:
            try:
                self.free_q.put_nowait(self._in_flight_slot)
            except queue.Full:
                pass
            self._in_flight_slot = None

    def close(self):
        """KNOWN_FAILURES.md #5: set `_stop_evt`, drain `q` AND `free_q`, and join thread cleanly before `/dev/shm` unlink."""
        self._stop_evt.set()
        self._release_in_flight()
        for q_obj in (self.q, self.free_q):
            while True:
                try:
                    q_obj.get_nowait()
                except queue.Empty:
                    break
        if self._thr is not None and self._thr.is_alive():
            self._thr.join(timeout=5.0)
            if self._thr.is_alive():
                for q_obj in (self.q, self.free_q):
                    while True:
                        try:
                            q_obj.get_nowait()
                        except queue.Empty:
                            break
                self._thr.join(timeout=2.0)

    def _run(self):
        try:
            while not self._stop_evt.is_set():
                try:
                    slot_idx = self.free_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if self._stop_evt.is_set():
                    break
                sl = self._slots[slot_idx]
                if sl["evt"] is not None:
                    sl["evt"].synchronize()

                if self.ep_step >= self.n_ep_steps:
                    self._load_epoch(self._cur_ep + 1)
                    self.ep_step = 0

                base = self.ep_step * self.B
                ids_2d = np.empty((self.bl, self.T), dtype=np.int64)
                cats_2d = np.empty((self.bl, self.T), dtype=np.uint8)
                elig_2d = np.empty((self.bl, self.T), dtype=bool)
                for j in range(self.bl):
                    b_idx = int(self._perm[base + self.lo + j])
                    ids_j, cats_j, elig_j = assemble_and_tag_bin_fast(
                        self.toks, self.cats_mmap, self.bins[b_idx], self.T, self.bos_id, self.eos_id,
                        orphan_prefix=self.orphan_prefix,
                    )
                    ids_2d[j] = ids_j
                    cats_2d[j] = cats_j
                    elig_2d[j] = elig_j

                cu_np, mx = M.doc_boundaries_np(ids_2d, eos_id=self.eos_id)
                tgt0, cat_t, val0 = build_dense_targets(ids_2d, cats_2d, elig_2d, self.eos_id)

                cu_len = len(cu_np)
                sl["ids"].numpy()[:] = ids_2d.reshape(-1)
                sl["cu"].numpy()[:cu_len] = cu_np
                sl["tgt"].numpy()[:] = tgt0
                sl["cat"].numpy()[:] = cat_t
                sl["val"].numpy()[:] = val0

                self.ep_step += 1
                while not self._stop_evt.is_set():
                    try:
                        self.q.put((slot_idx, cu_len, mx), timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            if not self._stop_evt.is_set():
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(exc, timeout=0.05)
                        break
                    except queue.Full:
                        continue

    def next_to_device(self, device: torch.device):
        self._release_in_flight()
        item = self.q.get()
        if isinstance(item, BaseException):
            raise item
        slot_idx, cu_len, mx = item
        sl = self._slots[slot_idx]
        if device.type == "cuda":
            nb = True
            out = (
                sl["ids"].to(device, non_blocking=nb),
                sl["cu"][:cu_len].to(device, non_blocking=nb),
                mx,
                sl["tgt"].to(device, non_blocking=nb),
                sl["cat"].to(device, non_blocking=nb),
                sl["val"].to(device, non_blocking=nb),
            )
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


# --------------------- Detached-Head `<tool_call>` Multi-Horizon Adapter (`k=2, 3`) + WSD Schedule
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
    warmup_steps: int = 35,
    wsd_decay: float = 0.76,
    min_lr_frac: float = 0.02,
    anneal_start: float = 0.68,
    anneal_min: float = 0.30,
):
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_prog)
    lr = peak_lr * min(warm, wsd_f)
    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af = 1.0 - (1.0 - anneal_min) * a_prog
    return lr, af, cd_prog


def cpu_homoconj_ce(
    h: torch.Tensor,
    W: torch.Tensor,
    tgt: torch.Tensor,
    w: torch.Tensor,
    a_mask: torch.Tensor,
    w_denom: torch.Tensor,
    conj_tgt: torch.Tensor | None = None,
    beta_conj: float = 0.0,
    chunk: int = 1024,
):
    """Exact chunked FP32 HomoConj-CE fallback for CPU preflight (`used_direct_leaf=False`)."""
    V = W.shape[0]
    N = h.shape[0]
    inv_w = 1.0 / w_denom.clamp(min=1.0)
    loss = torch.zeros((), device=h.device, dtype=torch.float32)
    a_nll = torch.zeros((), device=h.device, dtype=torch.float32)
    b_val = float(beta_conj) if (conj_tgt is not None and beta_conj > 0.0) else 0.0
    for i in range(0, N, chunk):
        m = min(chunk, N - i)
        lg = F.linear(h[i:i + m].float(), W.float())
        logp = F.log_softmax(lg, dim=-1)
        tc = tgt[i:i + m]
        wc = w[i:i + m]
        ac = a_mask[i:i + m]
        nll_t = F.nll_loss(logp, tc, reduction="none")
        if b_val > 0.0 and conj_tgt is not None:
            ct_c = conj_tgt[i:i + m]
            has_c = (ct_c >= 0) & (ct_c < V) & (ct_c != tc)
            ct_safe = ct_c.clamp(min=0, max=V - 1)
            nll_c = F.nll_loss(logp, ct_safe, reduction="none")
            nll_eff = torch.where(has_c, (1.0 - b_val) * nll_t + b_val * nll_c, nll_t)
        else:
            nll_eff = nll_t
        loss = loss + (nll_eff * wc).sum()
        a_nll = a_nll + (nll_t * ac).sum()
    return loss * inv_w, float(a_nll.detach().item()), float(a_mask.sum().detach().item())


# ------------------ Constant-Shape (`N_loc`) Sharded `tool_args` BPB Evaluator (0 Recompiles)
class ToolArgsWindowEvaluator:
    """Evaluates exact `nanotb.score` `tool_args` BPB on a doc subset using `N_loc`-padded windows.

    Every window is padded after an explicit `cu_seqlens` document boundary to `N_loc` tokens, so
    `model.hidden(ids_pad, cu_pad, mx)` executes with the EXACT compiled training shape (`0` recompiles)
    and produces bit-identical hidden states (`max_diff == 0.0`) on `[:T_w]`. Windows are sorted longest-first
    and sharded round-robin across `world` GPUs (`KNOWN_FAILURES.md` #2).
    """

    def __init__(
        self,
        doc_ids: list[int],
        doc_indices: np.ndarray,
        src_toks,
        src_offs: np.ndarray,
        src_dec: SourceDecoder,
        ctok: M.CopyTikTok,
        seq_len: int,
        bos_align: bool,
        pad_n_loc: int,
        rank: int,
        world: int,
    ):
        self.pad_n_loc = int(pad_n_loc)
        self.bos_id = int(ctok.bos_id) if bos_align else None
        self.eos_id = int(ctok.eos_id)
        self.rank = int(rank)
        self.world = int(world)
        L = min(int(seq_len), _nanotb_bpb.SPEEDRUN_MAX_WINDOW) - (1 if self.bos_id is not None else 0)
        L = max(2, L)

        all_wins = []
        total_bytes = 0
        n_valid_docs = 0
        for d_idx in doc_ids:
            src_i = int(doc_indices[int(d_idx)])
            slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
            body_txt, hb, _ = src_dec.decode_body(src_toks, slo, shi)
            if not body_txt:
                continue
            text = ("<|begin_of_text|>" + body_txt) if hb else body_txt
            asst_sp = assistant_spans(text)
            tc_sp = tool_call_spans(text, asst_sp)
            arg_sp = tool_args_spans(text, tc_sp)
            b_cnt = span_bytes(text, arg_sp)
            if b_cnt <= 0:
                continue
            ids = ctok.encode(text)
            if len(ids) < 2:
                continue
            offs_ch = np.asarray(ctok.token_offsets(text), dtype=np.int64).reshape(-1, 2)
            arg_mask = model_output_mask(text, offs_ch, arg_sp)
            if not bool(arg_mask.any()):
                continue

            n_valid_docs += 1
            total_bytes += int(b_cnt)
            ids_np = np.asarray(ids, dtype=np.int64)
            for lo, hi, s, prepend in _nanotb_bpb.plan(len(ids_np), L, self.bos_id, int(ids_np[0])):
                off = 1 if prepend else 0
                s_eff = max(s, lo + 1 - off)
                if s_eff >= hi:
                    continue
                sel_mask = arg_mask[s_eff:hi]
                if not bool(sel_mask.any()):
                    continue
                seg = ids_np[lo:hi]
                x_np = np.concatenate([[self.bos_id], seg]) if prepend else seg
                rel_idx = np.flatnonzero(sel_mask)
                pred_pos = (s_eff - lo + off - 1) + rel_idx
                tgt_ids = ids_np[s_eff:hi][rel_idx]
                all_wins.append((len(x_np), x_np, pred_pos.astype(np.int64), tgt_ids.astype(np.int64)))

        # Sort windows longest-first so all DDP ranks finish within milliseconds of each other (`KNOWN_FAILURES.md` #2)
        all_wins.sort(key=lambda w: -w[0])
        self.my_wins = [all_wins[i] for i in range(self.rank, len(all_wins), self.world)]
        self.total_bytes = int(total_bytes)
        self.n_valid_docs = int(n_valid_docs)
        self.n_total_wins = len(all_wins)

    @torch.no_grad()
    def evaluate(self, model: M.Inkling2Mini, head_w: torch.Tensor, device: torch.device, num_passes: int | None = None) -> float:
        if self.total_bytes <= 0:
            return float("nan")
        was_training = model.training
        model.eval()
        bits_sum = 0.0
        pad_len = self.pad_n_loc
        W_eval = head_w.to(torch.bfloat16) if device.type == "cuda" else head_w.float()

        for T_w, x_np, pred_pos_np, tgt_np in self.my_wins:
            eff_N = max(pad_len, int(T_w))
            ids_pad = np.full(eff_N, self.bos_id if self.bos_id is not None else 0, dtype=np.int64)
            ids_pad[:T_w] = x_np
            cu_real, _ = M.doc_boundaries_np(x_np.reshape(1, T_w), eos_id=self.eos_id)
            if eff_N > T_w:
                tail_cuts = list(range(T_w + 2048, eff_N, 2048)) + [eff_N]
                cu_full = np.concatenate([cu_real, np.asarray(tail_cuts, dtype=np.int32)])
            else:
                cu_full = cu_real
            mx = int(np.max(cu_full[1:] - cu_full[:-1]))

            ids_t = torch.from_numpy(ids_pad).to(device=device, dtype=torch.long)
            cu_t = torch.from_numpy(cu_full).to(device=device, dtype=torch.int32)
            h_all = model.hidden(ids_t, cu_t, mx, num_passes=num_passes)

            pos_t = torch.from_numpy(pred_pos_np).to(device=device, dtype=torch.long)
            tgt_t = torch.from_numpy(tgt_np).to(device=device, dtype=torch.long)
            h_sel = h_all.index_select(0, pos_t)
            if device.type == "cuda":
                lg = torch.mm(h_sel.to(torch.bfloat16), W_eval.t())
            else:
                lg = torch.mm(h_sel.float(), W_eval.t())
            bits_arr = _nanotb_bpb._bits_of(lg, tgt_t)
            bits_sum += float(bits_arr.sum())

        if was_training:
            model.train()

        red = torch.tensor([bits_sum], dtype=torch.float64, device=device)
        if self.world > 1 and dist.is_initialized():
            dist.all_reduce(red, op=dist.ReduceOp.SUM)
        return float(red[0].item() / float(self.total_bytes))

    @torch.no_grad()
    def calibrate_inv_temp(
        self,
        model: M.Inkling2Mini,
        head_w: torch.Tensor,
        device: torch.device,
        num_passes: int | None = None,
        grid: tuple[float, ...] = (
            0.915, 0.930, 0.945, 0.955, 0.965, 0.973, 0.980, 0.986, 0.993,
            1.000, 1.007, 1.015, 1.025, 1.035, 1.050,
        ),
    ) -> tuple[float, float, float]:
        """Single-pass OOS unseen-repo inverse-temperature grid search (`1/tau`), folded into `lm_head.weight` at 0 inference cost."""
        if self.total_bytes <= 0 or len(grid) == 0:
            return 1.0, float("nan"), float("nan")
        was_training = model.training
        model.eval()
        K = len(grid)
        bits_vec = np.zeros(K, dtype=np.float64)
        pad_len = self.pad_n_loc
        W_f32 = head_w.float()

        for T_w, x_np, pred_pos_np, tgt_np in self.my_wins:
            eff_N = max(pad_len, int(T_w))
            ids_pad = np.full(eff_N, self.bos_id if self.bos_id is not None else 0, dtype=np.int64)
            ids_pad[:T_w] = x_np
            cu_real, _ = M.doc_boundaries_np(x_np.reshape(1, T_w), eos_id=self.eos_id)
            if eff_N > T_w:
                tail_cuts = list(range(T_w + 2048, eff_N, 2048)) + [eff_N]
                cu_full = np.concatenate([cu_real, np.asarray(tail_cuts, dtype=np.int32)])
            else:
                cu_full = cu_real
            mx = int(np.max(cu_full[1:] - cu_full[:-1]))

            ids_t = torch.from_numpy(ids_pad).to(device=device, dtype=torch.long)
            cu_t = torch.from_numpy(cu_full).to(device=device, dtype=torch.int32)
            h_all = model.hidden(ids_t, cu_t, mx, num_passes=num_passes)

            pos_t = torch.from_numpy(pred_pos_np).to(device=device, dtype=torch.long)
            tgt_t = torch.from_numpy(tgt_np).to(device=device, dtype=torch.long)
            h_sel = h_all.index_select(0, pos_t)
            lg_base = torch.mm(h_sel.float(), W_f32.t())
            for k_i, inv_t in enumerate(grid):
                lg_k = (lg_base * float(inv_t)).to(torch.bfloat16) if device.type == "cuda" else (lg_base * float(inv_t))
                bits_vec[k_i] += float(_nanotb_bpb._bits_of(lg_k, tgt_t).sum())

        if was_training:
            model.train()

        red = torch.from_numpy(bits_vec).to(device=device, dtype=torch.float64)
        if self.world > 1 and dist.is_initialized():
            dist.all_reduce(red, op=dist.ReduceOp.SUM)
        bpbs = [float(red[i].item() / float(self.total_bytes)) for i in range(K)]
        idx_1 = grid.index(1.000) if 1.000 in grid else 0
        base_bpb = bpbs[idx_1]
        best_i = int(np.argmin(bpbs))
        best_bpb = bpbs[best_i]
        if math.isfinite(best_bpb) and (best_bpb + 0.00005 < base_bpb):
            return float(grid[best_i]), best_bpb, base_bpb
        return 1.0, base_bpb, base_bpb


def _build_inkling_layer_windows(m_cfg: dict) -> list[int]:
    """Logical-visit causal window list (`1024` sliding vs `-1` full) for exact attention-area bin cost modeling."""
    L = int(m_cfg["layers"])
    ls, le, npas = int(m_cfg["loop_start"]), int(m_cfg["loop_end"]), int(m_cfg["loop_num_passes"])
    sw = int(m_cfg["sliding_window_size"])
    fi = int(m_cfg.get("full_attn_interval", 6))
    visit_idxs = list(range(0, ls)) + list(range(ls, le)) * npas + list(range(le, L))
    return [-1 if ((i + 1) % fi == 0) else sw for i in visit_idxs]


def _gate_groupd_kernels_on_cuda(m_cfg: dict, device: torch.device) -> tuple[bool, bool, dict]:
    """Live H100 equivalence + speed check for Group-D Triton kernels before `compile_blocks` and `clock.init`."""
    ik = getattr(M, "_IK", None)
    info = {"attn_ok": False, "ar_ok": False}
    if ik is None or not getattr(ik, "HAS_TRITON", False) or device.type != "cuda":
        return False, False, info

    def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
        af, bf = a.detach().float(), b.detach().float()
        return float((af - bf).norm().item() / max(1e-8, bf.norm().item()))

    # 1. Gate `sr-72` in-SRAM relative-lag attention (`InklingAttnFused`) vs `_InklingTritonAttn`
    try:
        g = torch.Generator(device=device).manual_seed(7201)
        N_t = 4096
        H, KV, HD = int(m_cfg["heads"]), int(m_cfg["kv_heads"]), int(m_cfg["head_dim"])
        DR, REL, WIN = int(m_cfg["d_rel"]), int(m_cfg["rel_extent"]), int(m_cfg["sliding_window_size"])
        cu = torch.tensor([0, 1536, N_t], dtype=torch.int32, device=device)
        ds, de, _, _, _, _ = M.build_doc_meta(cu, N_t, m_cfg["log_scaling_n_floor"], m_cfg["log_scaling_alpha"])
        s_bnds, f_bnds = ik.precompute_attn_bounds(ds, de, N_t, WIN, True)
        q0 = torch.randn((N_t, H, HD), generator=g, device=device, dtype=torch.bfloat16)
        k0 = torch.randn((N_t, KV, HD), generator=g, device=device, dtype=torch.bfloat16)
        v0 = torch.randn((N_t, KV, HD), generator=g, device=device, dtype=torch.bfloat16)
        r0 = torch.randn((N_t, H, DR), generator=g, device=device, dtype=torch.bfloat16)
        P0 = (torch.randn((REL, DR), generator=g, device=device, dtype=torch.bfloat16) * 0.25)
        sk0 = torch.randn((N_t, H), generator=g, device=device, dtype=torch.float32)
        do0 = torch.randn((N_t, H, HD), generator=g, device=device, dtype=torch.bfloat16)

        max_f_rel, max_g_rel = 0.0, 0.0
        finite_ok = True
        for is_sl, bnds in ((True, s_bnds), (False, f_bnds)):
            ins_a = [x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, r0, P0, sk0)]
            ins_b = [x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, r0, P0, sk0)]
            oa = M._InklingTritonAttn.apply(*ins_a, ds, de, is_sl, WIN, REL)
            (oa.float() * do0.float()).sum().backward()
            ob = ik.inkling_attn_fused(*ins_b, ds, de, is_sl, WIN, REL, bnds)
            (ob.float() * do0.float()).sum().backward()
            if not bool(torch.isfinite(ob).all()):
                finite_ok = False
                break
            max_f_rel = max(max_f_rel, _rel(ob, oa))
            for xa, xb in zip(ins_a, ins_b):
                if not bool(torch.isfinite(xb.grad).all()):
                    finite_ok = False
                    break
                max_g_rel = max(max_g_rel, _rel(xb.grad, xa.grad))

        info["attn_fwd_rel"] = round(max_f_rel, 6)
        info["attn_grad_rel"] = round(max_g_rel, 6)
        if finite_ok and max_f_rel <= 5e-3 and max_g_rel <= 2.5e-2:
            ins_t = [x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, r0, P0, sk0)]
            for _ in range(2):
                o1 = M._InklingTritonAttn.apply(*ins_t, ds, de, True, WIN, REL)
                (o1.float() * do0.float()).sum().backward()
                for x in ins_t:
                    x.grad = None
                o2 = ik.inkling_attn_fused(*ins_t, ds, de, True, WIN, REL, s_bnds)
                (o2.float() * do0.float()).sum().backward()
                for x in ins_t:
                    x.grad = None
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(4):
                o1 = M._InklingTritonAttn.apply(*ins_t, ds, de, True, WIN, REL)
                (o1.float() * do0.float()).sum().backward()
                for x in ins_t:
                    x.grad = None
            torch.cuda.synchronize(device)
            ms_orig = (time.perf_counter() - t0) * 250.0
            t1 = time.perf_counter()
            for _ in range(4):
                o2 = ik.inkling_attn_fused(*ins_t, ds, de, True, WIN, REL, s_bnds)
                (o2.float() * do0.float()).sum().backward()
                for x in ins_t:
                    x.grad = None
            torch.cuda.synchronize(device)
            ms_fused = (time.perf_counter() - t1) * 250.0
            info["attn_orig_ms"] = round(ms_orig, 3)
            info["attn_fused_ms"] = round(ms_fused, 3)
            info["attn_ok"] = bool(ms_fused <= ms_orig * 1.02)
    except Exception as exc:
        info["attn_err"] = repr(exc)[:200]

    # 2. Gate `sr-71` fused `block_attn_res` vs `_block_attn_res_impl`
    try:
        g2 = torch.Generator(device=device).manual_seed(7101)
        N_r, D = 4096, int(m_cfg["hidden"])
        eps = float(m_cfg["eps"])
        blks0 = [torch.randn((N_r, D), generator=g2, device=device, dtype=torch.bfloat16) for _ in range(4)]
        part0 = torch.randn((N_r, D), generator=g2, device=device, dtype=torch.float32)
        max_ar_f, max_ar_g = 0.0, 0.0
        ar_finite = True
        for q_sh in ((D,), (3, 1, D)):
            qw0 = torch.randn(q_sh, generator=g2, device=device, dtype=torch.float32) * 0.1
            ba = [b.detach().clone().requires_grad_(True) for b in blks0]
            pa = part0.detach().clone().requires_grad_(True)
            qa = qw0.detach().clone().requires_grad_(True)
            bb = [b.detach().clone().requires_grad_(True) for b in blks0]
            pb = part0.detach().clone().requires_grad_(True)
            qb = qw0.detach().clone().requires_grad_(True)
            ra = M._block_attn_res_impl(ba, pa, qa, eps)
            rb = ik.block_attn_res(bb, pb, qb, eps, fallback_fn=M._block_attn_res_impl)
            ta = ra if isinstance(ra, torch.Tensor) else torch.stack(ra, dim=0)
            tb = rb if isinstance(rb, torch.Tensor) else torch.stack(rb, dim=0)
            go = torch.randn_like(ta)
            (ta * go).sum().backward()
            (tb * go).sum().backward()
            if not bool(torch.isfinite(tb).all()):
                ar_finite = False
                break
            max_ar_f = max(max_ar_f, _rel(tb, ta))
            for xa, xb in zip([qa, pa, *ba], [qb, pb, *bb]):
                if not bool(torch.isfinite(xb.grad).all()):
                    ar_finite = False
                    break
                max_ar_g = max(max_ar_g, _rel(xb.grad, xa.grad))

        info["ar_fwd_rel"] = round(max_ar_f, 6)
        info["ar_grad_rel"] = round(max_ar_g, 6)
        if ar_finite and max_ar_f <= 5e-4 and max_ar_g <= 2.5e-2:
            bt = [b.detach().clone().requires_grad_(True) for b in blks0]
            pt = part0.detach().clone().requires_grad_(True)
            qt = (torch.randn((D,), generator=g2, device=device, dtype=torch.float32) * 0.1).requires_grad_(True)
            gt = torch.randn((N_r, D), generator=g2, device=device, dtype=torch.float32)
            for _ in range(2):
                (M._block_attn_res_impl(bt, pt, qt, eps) * gt).sum().backward()
                for x in (qt, pt, *bt):
                    x.grad = None
                (ik.block_attn_res(bt, pt, qt, eps) * gt).sum().backward()
                for x in (qt, pt, *bt):
                    x.grad = None
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(6):
                (M._block_attn_res_impl(bt, pt, qt, eps) * gt).sum().backward()
                for x in (qt, pt, *bt):
                    x.grad = None
            torch.cuda.synchronize(device)
            ms_ar_orig = (time.perf_counter() - t0) * (1000.0 / 6.0)
            t1 = time.perf_counter()
            for _ in range(6):
                (ik.block_attn_res(bt, pt, qt, eps) * gt).sum().backward()
                for x in (qt, pt, *bt):
                    x.grad = None
            torch.cuda.synchronize(device)
            ms_ar_fused = (time.perf_counter() - t1) * (1000.0 / 6.0)
            info["ar_orig_ms"] = round(ms_ar_orig, 3)
            info["ar_fused_ms"] = round(ms_ar_fused, 3)
            info["ar_ok"] = bool(ms_ar_fused <= ms_ar_orig * 1.02)
    except Exception as exc:
        info["ar_err"] = repr(exc)[:200]

    torch.cuda.empty_cache()
    return bool(info["attn_ok"]), bool(info["ar_ok"]), info


def _run_main():
    t_wall0 = time.perf_counter()
    t_start_epoch = time.time()
    args = parse()
    use_ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if use_ddp else 0

    retok_tmp_dir = None
    meta_scanner = None
    loader = None
    toks = None
    cats_mmap = None
    try:
        # 1. Pre-CUDA 64-worker forked setup into `/dev/shm` BEFORE touching CUDA or NCCL
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
        ) = run_pre_cuda_fused_setup(args, rank, t_start_epoch)

        # 2. Initialize CUDA & DDP (`timeout=180s` per `KNOWN_FAILURES.md` #2)
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        else:
            device = torch.device("cpu")

        if use_ddp and not dist.is_initialized():
            backend = "nccl" if has_cuda else "gloo"
            dist.init_process_group(backend=backend, timeout=datetime.timedelta(seconds=180))

        # 3. Non-blocking Phase-1 metadata check: freeze `holdout_docs` immediately from 64-worker `repo_fb_list`
        #    so `torch.compile` + VRAM warmup overlap with `sessions.jsonl.gz` decompression (0s stall, 0% leakage)
        meta_joined_final = True
        if rank == 0:
            meta_res, meta_s, meta_err = (
                meta_scanner.try_join(max_wait_s=0.15, force_kill=False)
                if meta_scanner is not None else (None, 0.0, "no_scanner")
            )
            if meta_res is not None:
                res_full, repos_full, insts_full = meta_res
                sub_res = res_full[doc_indices]
                sub_repos = [
                    (repos_full[int(i)] if repos_full[int(i)] else (repo_fb_list[k] if repo_fb_list else ""))
                    for k, i in enumerate(doc_indices)
                ]
                sub_insts = [insts_full[int(i)] for i in doc_indices]
                meta_sub = (sub_res, sub_repos, sub_insts)
                meta_joined_final = True
            else:
                meta_joined_final = (meta_err != "running")
                if repo_fb_list is not None:
                    meta_sub = (np.full(len(doc_indices), -1, dtype=np.int8), repo_fb_list, [""] * len(doc_indices))
                else:
                    meta_sub = None

            holdout_docs = pick_unseen_holdout_docs(
                offs, meta_sub, prompt_hashes, args.holdout_docs, args.seed, args.seq_len
            )
            holdout_set = set(holdout_docs)
            seen_probe_docs = pick_seen_probe_docs(
                offs, meta_sub, holdout_set, args.seen_probe_docs, args.seed, args.seq_len
            )
            p_inc, repo_ids, sel_stats = compute_selection_plan(
                offs, meta_sub, prompt_hashes, holdout_set,
                T=args.seq_len, one_win_per_sess=True,
                tier_a_frac=args.tier_a_frac, repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel, dup_rel=args.dup_rel,
            )
            sel_stats["meta_s"] = round(float(meta_s), 2)
            sel_stats["meta_err"] = meta_err
            bcast_plan = [p_inc, repo_ids, holdout_docs, seen_probe_docs, sel_stats, bool(meta_joined_final)]
        else:
            bcast_plan = [None, None, None, None, None, True]

        if use_ddp:
            dist.broadcast_object_list(bcast_plan, src=0)
        p_inc, repo_ids, holdout_docs, seen_probe_docs, sel_stats, meta_joined_final = bcast_plan
        holdout_set = set(int(x) for x in holdout_docs)

        shard_of, n_uniq_prompts, eff_shards = assign_shards_from_prompt_hashes(
            prompt_hashes, args.n_shards, args.seed
        )
        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed)]

        # 4. Build model config, curriculum stages (`N_loc` strictly constant across stages!), and evaluators
        m_cfg = dict(M.CONFIG)
        m_cfg.update(
            vocab=int(ctok.vocab_size),
            bos_id=int(ctok.bos_id),
            eos_id=int(ctok.eos_id),
            bos_align=bool(args.bos_align),
            hidden=int(args.hidden),
            inter=int(args.inter),
            layers=int(args.layers),
            n_layers_per_attn_res_block=int(args.n_layers_per_attn_res_block),
            heads=int(args.heads),
            kv_heads=int(args.kv_heads),
            head_dim=int(args.head_dim),
            sliding_window_size=int(args.sliding_window_size),
            d_rel=int(args.d_rel),
            rel_extent=int(args.rel_extent),
            qk_l2_clip_threshold=2.0 * math.sqrt(float(args.head_dim)),
            rel_l2_clip_threshold=2.0 * math.sqrt(float(args.d_rel)),
            loop_start=int(args.loop_start),
            loop_end=int(args.loop_end),
            loop_num_passes=int(args.loop_num_passes),
            loop_gate_rank=int(args.loop_gate_rank),
            checkpoint_loop=(True if args.checkpoint_loop > 0 else False),
            seq_len=int(args.seq_len),
        )

        bl_peak = max(1, int(args.batch) // world)
        B_peak = bl_peak * world
        N_loc = bl_peak * int(args.seq_len)
        if args.seq_len >= 32768 and (N_loc % 16384 == 0) and (N_loc % 8192 == 0):
            stages = [
                (8192, world * (N_loc // 8192), 0.18),
                (16384, world * (N_loc // 16384), 0.62),
                (int(args.seq_len), B_peak, 2.0),
            ]
        else:
            stages = [(int(args.seq_len), B_peak, 2.0)]

        layer_windows = _build_inkling_layer_windows(m_cfg)
        epoch_cache = {}

        def pack_fn(T_stage: int, ep_num: int):
            key = (int(T_stage), int(ep_num))
            cached = epoch_cache.get(key)
            if cached is not None:
                return cached
            packed = pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                one_win_per_sess=True, ctx_warmup=min(args.ctx_warmup, T_stage // 4),
                epoch=ep_num, layer_windows=layer_windows, bos_align=bool(args.bos_align),
            )
            epoch_cache[key] = packed
            return packed

        # Pre-pack Epoch 0 for Stage 0 (and peak stage if distinct) before warmup
        pack_fn(stages[0][0], 0)
        if stages[-1][0] != stages[0][0]:
            pack_fn(stages[-1][0], 0)

        unseen_eval = ToolArgsWindowEvaluator(
            holdout_docs, doc_indices, src_toks, src_offs, src_dec, ctok,
            seq_len=args.seq_len, bos_align=bool(args.bos_align), pad_n_loc=N_loc, rank=rank, world=world,
        )
        seen_eval = ToolArgsWindowEvaluator(
            seen_probe_docs, doc_indices, src_toks, src_offs, src_dec, ctok,
            seq_len=args.seq_len, bos_align=bool(args.bos_align), pad_n_loc=N_loc, rank=rank, world=world,
        )

        # 5. Build model, SurfaceEmbedding rows, MTP adapter, and SMEM-CE workspace
        m_seed = int(args.seed) + 2026
        surface_rows = (
            M.build_surface_rows(ctok.pb, tagger.canon_lut, tuple(ctok.special_tokens.values())).to(device)
            if bool(args.use_surface_embed) else None
        )
        phi_lut = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)

        model = M.Inkling2Mini(m_cfg).to(device)
        model.set_surface_rows(surface_rows)
        model.init_weights(m_seed)
        p_counts = model.param_counts()

        mtp_head = ToolCallMTPAdapter(m_cfg["hidden"], eps=m_cfg["eps"]).to(device) if bool(args.use_mtp) else None
        if mtp_head is not None:
            mtp_head.init_weights(m_seed)

        use_cuda_ce = has_cuda and (CK.get_dense_bf16_ce_kernel(m_cfg["vocab"]) is not None or has_cuda)
        ce_ws = (
            CK.DenseBF16CEWorkspace(min(int(args.ce_chunk), N_loc), m_cfg["vocab"], m_cfg["hidden"], device, world=world)
            if has_cuda else None
        )
        smem_ce_verified = CK.verify_dense_bf16_ce(m_cfg["vocab"], m_cfg["hidden"], device) if has_cuda else False

        # Gate Group-D SM90 Triton kernels (`sr-72` InklingAttnFused + `sr-71` BlockAttnRes) on live H100 before compile
        used_fused_attn = False
        used_fused_ar = False
        groupd_gate_info = {"attn_ok": False, "ar_ok": False}
        if has_cuda and bool(args.use_groupd_kernels):
            k_flags = torch.zeros(2, dtype=torch.int32, device=device)
            if rank == 0:
                ok_a, ok_r, groupd_gate_info = _gate_groupd_kernels_on_cuda(m_cfg, device)
                k_flags[0] = 1 if ok_a else 0
                k_flags[1] = 1 if ok_r else 0
            if use_ddp:
                dist.broadcast(k_flags, src=0)
            used_fused_attn, used_fused_ar = M.enable_groupd_kernels(
                use_attn=bool(int(k_flags[0].item()) > 0),
                use_ar=bool(int(k_flags[1].item()) > 0),
            )

        if has_cuda and bool(args.compile):
            M.compile_blocks(dynamic=False)

        def _make_step_tensors():
            opt_inst = OZ.ShardedInklingMuonH(
                model, mtp_head=mtp_head, rank=rank, world=world,
                momentum=args.muon_momentum, betas=(0.9, 0.98), eps=1e-20, max_grad_norm=1.0,
            )
            return opt_inst

        # 6. Peak-shape (`T_max`, `N_loc`) compile + VRAM warmup BEFORE `clock.init()`, then reset weights (`clock.py` l.20)
        if has_cuda:
            warm_loader = StageLoader(
                toks, cats_mmap, stages[-1][0], stages[-1][1], rank, world,
                data_seed=args.seed + 77, bos_id=ctok.bos_id, eos_id=ctok.eos_id,
                work_match_block=args.work_match_block, epoch_cache=epoch_cache, pack_fn=pack_fn,
                orphan_prefix=args.orphan_prefix, autostart=True,
            )
            ids_w, cu_w, mx_w, tgt_w, cat_w, val_w = warm_loader.next_to_device(device)
            warm_loader.close()

            need_ckpt = 1 if args.checkpoint_loop > 0 else 0
            if args.checkpoint_loop < 0:
                model.c["checkpoint_loop"] = False
                torch.cuda.reset_peak_memory_stats(device)
                try:
                    opt_w = _make_step_tensors()
                    opt_w.zero_grad()
                    w_tok_w = val_w.float()
                    w_den_w = w_tok_w.sum().clamp(min=1.0)
                    hw_list = []
                    h_w = model.hidden(ids_w, cu_w, mx_w, emb_drop_p=0.0)
                    loss_w = CK.FusedDenseBF16CE.apply(
                        h_w, opt_w.head_act, tgt_w, w_tok_w, w_tok_w, w_den_w, None, 1.0,
                        ce_ws, opt_w.g_head_sh, hw_list, None, phi_lut[tgt_w], args.beta_conj, True,
                    )
                    if mtp_head is not None:
                        sel_w = torch.arange(min(256, max(1, N_loc - 4)), device=device, dtype=torch.long)
                        e_all_w = model.embed_tokens(ids_w).detach().to(h_w.dtype)
                        h2_w = mtp_head.head2(h_w.index_select(0, sel_w), e_all_w.index_select(0, sel_w + 1))
                        h3_w = mtp_head.head3(
                            h_w.index_select(0, sel_w), e_all_w.index_select(0, sel_w + 1), e_all_w.index_select(0, sel_w + 2)
                        )
                        w_sub = torch.ones_like(sel_w, dtype=torch.float32)
                        den_sub = w_sub.sum()
                        l2_w = CK.FusedDenseBF16CE.apply(
                            h2_w, opt_w.head_act.detach(), ids_w.index_select(0, sel_w + 2),
                            w_sub, w_sub, den_sub, None, 1.0, ce_ws, None, None, None, None, 0.0, False,
                        )
                        l3_w = CK.FusedDenseBF16CE.apply(
                            h3_w, opt_w.head_act.detach(), ids_w.index_select(0, sel_w + 3),
                            w_sub, w_sub, den_sub, None, 1.0, ce_ws, None, None, None, None, 0.0, False,
                        )
                        loss_w = loss_w + 0.1 * (l2_w + l3_w)
                    loss_w.backward()
                    for hw in hw_list:
                        hw.wait()
                    opt_w.step(1e-4, 1e-4, 1e-4, 1e-4, used_direct_leaf=True)
                    torch.cuda.synchronize(device)
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                    if peak_gb > 66.0:
                        need_ckpt = 1
                    del h_w, loss_w, opt_w
                except torch.cuda.OutOfMemoryError:
                    need_ckpt = 1
                torch.cuda.empty_cache()

            ckpt_flag = torch.tensor([need_ckpt], dtype=torch.int32, device=device)
            if use_ddp:
                dist.all_reduce(ckpt_flag, op=dist.ReduceOp.MAX)
            use_ckpt_final = bool(int(ckpt_flag.item()) > 0)
            model.c["checkpoint_loop"] = use_ckpt_final

            if use_ckpt_final and args.checkpoint_loop <= 0:
                # Warm compile graphs with `checkpoint_loop=True` as well so loop entry has zero compile jitter
                opt_w2 = _make_step_tensors()
                opt_w2.zero_grad()
                w_tok_w = val_w.float()
                w_den_w = w_tok_w.sum().clamp(min=1.0)
                hw_list2 = []
                h_w2 = model.hidden(ids_w, cu_w, mx_w, emb_drop_p=0.0)
                loss_w2 = CK.FusedDenseBF16CE.apply(
                    h_w2, opt_w2.head_act, tgt_w, w_tok_w, w_tok_w, w_den_w, None, 1.0,
                    ce_ws, opt_w2.g_head_sh, hw_list2, None, phi_lut[tgt_w], args.beta_conj, True,
                )
                loss_w2.backward()
                for hw in hw_list2:
                    hw.wait()
                opt_w2.step(1e-4, 1e-4, 1e-4, 1e-4, used_direct_leaf=True)
                torch.cuda.synchronize(device)
                del h_w2, loss_w2, opt_w2
            del ids_w, cu_w, tgt_w, cat_w, val_w

            # Reset weights & optimizer strictly to seed state before `clock.init` (`nanotb/clock.py` line 20)
            model.set_surface_rows(surface_rows)
            model.init_weights(m_seed)
            if mtp_head is not None:
                mtp_head.init_weights(m_seed)

        opt = _make_step_tensors()
        peak_muon_lr = float(args.base_muon_lr) * float(args.lr_mult)
        peak_adam_lr = float(args.base_adam_lr) * float(args.lr_mult)

        # Base 11-slot category weights (`0..10`, `cat=9` is masked `<think>` loop, `cat=10` is damped orphan copy)
        w_base_cpu = torch.tensor([
            args.w_tool_dead,   # 0: tool_dead
            args.w_sys,         # 1: sys
            args.w_user,        # 2: user
            args.w_think_dead,  # 3: think_dead
            args.w_reply,       # 4: reply
            args.w_tc_shell,    # 5: tc_shell
            args.w_args_synth,  # 6: args_synth
            args.w_args_copy,   # 7: args_copy
            args.w_copy_src,    # 8: copy_src
            0.0,                # 9: degenerate think loop
            args.w_orphan_copy, # 10: orphan window-prefix copy
        ], dtype=torch.float32, device=device)
        is_bg_cat = torch.tensor([1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0], dtype=torch.float32, device=device)

        # Phase-2 metadata join: if `sessions.jsonl.gz` finished while `torch.compile` + VRAM warmup ran,
        # refresh `p_inc` (`resolved` outcome weights) with FROZEN `holdout_set` (0s stall, 0% holdout leakage).
        # If still streaming (~115s via pyarrow), keep it running in the background and hot-swap non-blockingly at ~t=115s.
        if not meta_joined_final:
            if rank == 0:
                meta_res2, meta_s2, meta_err2 = (
                    meta_scanner.try_join(max_wait_s=0.10, force_kill=False)
                    if meta_scanner is not None else (None, 0.0, "no_scanner")
                )
                if meta_res2 is not None:
                    res_full, repos_full, insts_full = meta_res2
                    sub_res = res_full[doc_indices]
                    sub_repos = [
                        (repos_full[int(i)] if repos_full[int(i)] else (repo_fb_list[k] if repo_fb_list else ""))
                        for k, i in enumerate(doc_indices)
                    ]
                    sub_insts = [insts_full[int(i)] for i in doc_indices]
                    meta_sub2 = (sub_res, sub_repos, sub_insts)
                    p_inc2, repo_ids2, sel_stats2 = compute_selection_plan(
                        offs, meta_sub2, prompt_hashes, holdout_set,
                        T=args.seq_len, one_win_per_sess=True,
                        tier_a_frac=args.tier_a_frac, repo_alpha=args.repo_alpha,
                        res0_rel=args.res0_rel, dup_rel=args.dup_rel,
                    )
                    sel_stats2["meta_s"] = round(float(meta_s2), 2)
                    sel_stats2["meta_err"] = meta_err2
                    sel_stats2["meta_phase2_refreshed"] = True
                    bcast_late = [True, True, p_inc2, repo_ids2, sel_stats2]
                else:
                    done_now = (meta_err2 != "running")
                    sel_stats["meta_s"] = round(float(meta_s2), 2)
                    sel_stats["meta_err"] = meta_err2
                    bcast_late = [False, bool(done_now), None, None, sel_stats]
            else:
                bcast_late = [False, False, None, None, None]
            if use_ddp:
                dist.broadcast_object_list(bcast_late, src=0)
            meta_joined_final = bool(bcast_late[1])
            if bool(bcast_late[0]):
                p_inc, repo_ids, sel_stats = bcast_late[2], bcast_late[3], bcast_late[4]
                resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed)
                epoch_cache.clear()
                pack_fn(stages[0][0], 0)
                if stages[-1][0] != stages[0][0]:
                    pack_fn(stages[-1][0], 0)
            elif bcast_late[4] is not None:
                sel_stats = bcast_late[4]

        stage_idx = 0
        cur_T, cur_B, cur_end = stages[0]
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world,
            data_seed=args.seed, bos_id=ctok.bos_id, eos_id=ctok.eos_id,
            work_match_block=args.work_match_block, epoch_cache=epoch_cache, pack_fn=pack_fn,
            start_ep=0, start_frac=0.0, orphan_prefix=args.orphan_prefix, autostart=True,
        )
        stage_steps_done = 0

        if use_ddp:
            dist.barrier()

        setup_wall_s = time.perf_counter() - t_wall0
        loop_budget_s = max(5.0, float(args.train_wall_s) - setup_wall_s)
        if rank == 0:
            print(
                f"[sr-15/exp04] setup={setup_wall_s:.2f}s loop_budget={loop_budget_s:.1f}s "
                f"vocab={m_cfg['vocab']} D={m_cfg['hidden']} L={m_cfg['layers']}({m_cfg['n_layers_per_attn_res_block']}b)x{m_cfg['loop_num_passes']}p "
                f"params={p_counts['total_params']/1e6:.2f}M non_emb={p_counts['non_embed_params']/1e6:.2f}M "
                f"logical_act={p_counts['logical_non_embed_activations']/1e6:.2f}M "
                f"ckpt_loop={model.c['checkpoint_loop']} smem_ce={smem_ce_verified} "
                f"groupd=(attn={used_fused_attn},ar={used_fused_ar}) "
                f"unseen_docs={unseen_eval.n_valid_docs}({unseen_eval.total_bytes}B) "
                f"seen_docs={seen_eval.n_valid_docs}({seen_eval.total_bytes}B)",
                flush=True,
            )

        # 7. Start Official Training Clock & Main Loop
        clock.init(args.out)
        t_loop0 = time.perf_counter()
        ctrl_buf = torch.zeros(3, dtype=torch.float64, device=device)  # [t_frac, stop_flag, meta_ready_flag]
        t_frac = 0.0
        step = 0
        total_tokens = 0
        curve_rows = []
        ema_args_bpb = None

        model.train()
        if mtp_head is not None:
            mtp_head.train()

        while True:
            # Synchronize `t_frac`, non-blocking metadata completion, & stage transitions across all ranks BEFORE `clock.start()`
            if step % 4 == 0 or t_frac >= 0.94 or (args.max_steps > 0 and step + 1 >= args.max_steps):
                meta_bg_tuple = None
                if rank == 0:
                    elapsed_loop = time.perf_counter() - t_loop0
                    tf_r0 = (
                        float(step) / float(max(1, args.max_steps))
                        if args.max_steps > 0
                        else min(1.0, max(0.0, elapsed_loop / loop_budget_s))
                    )
                    ctrl_buf[0] = tf_r0
                    ctrl_buf[1] = 0.0
                    ctrl_buf[2] = 0.0
                    if not meta_joined_final and step > 0 and step % 32 == 0:
                        meta_res_bg, meta_s_bg, meta_err_bg = (
                            meta_scanner.try_join(max_wait_s=0.0, force_kill=False)
                            if meta_scanner is not None else (None, 0.0, "no_scanner")
                        )
                        if meta_res_bg is not None:
                            ctrl_buf[2] = 1.0
                            meta_bg_tuple = (meta_res_bg, meta_s_bg, meta_err_bg)
                        elif meta_err_bg != "running":
                            ctrl_buf[2] = -1.0
                            sel_stats["meta_s"] = round(float(meta_s_bg), 2)
                            sel_stats["meta_err"] = meta_err_bg
                if use_ddp:
                    dist.broadcast(ctrl_buf, src=0)
                t_frac = float(ctrl_buf[0].item())
                meta_sig = float(ctrl_buf[2].item())
                if not meta_joined_final and abs(meta_sig) > 0.5:
                    meta_joined_final = True
                    if meta_sig > 0.5:
                        if rank == 0 and meta_bg_tuple is not None:
                            res_full, repos_full, insts_full = meta_bg_tuple[0]
                            sub_res = res_full[doc_indices]
                            sub_repos = [
                                (repos_full[int(i)] if repos_full[int(i)] else (repo_fb_list[k] if repo_fb_list else ""))
                                for k, i in enumerate(doc_indices)
                            ]
                            sub_insts = [insts_full[int(i)] for i in doc_indices]
                            p_inc_bg, repo_ids_bg, sel_stats_bg = compute_selection_plan(
                                offs, (sub_res, sub_repos, sub_insts), prompt_hashes, holdout_set,
                                T=args.seq_len, one_win_per_sess=True,
                                tier_a_frac=args.tier_a_frac, repo_alpha=args.repo_alpha,
                                res0_rel=args.res0_rel, dup_rel=args.dup_rel,
                            )
                            sel_stats_bg["meta_s"] = round(float(meta_bg_tuple[1]), 2)
                            sel_stats_bg["meta_err"] = meta_bg_tuple[2]
                            sel_stats_bg["meta_bg_refreshed_step"] = int(step)
                            bcast_bg = [p_inc_bg, repo_ids_bg, sel_stats_bg]
                        else:
                            bcast_bg = [None, None, None]
                        if use_ddp:
                            dist.broadcast_object_list(bcast_bg, src=0)
                        p_inc, repo_ids, sel_stats = bcast_bg[0], bcast_bg[1], bcast_bg[2]
                        cur_ep_m, cur_frac_m = loader.cursor_state(stage_steps_done)
                        loader.close()
                        resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed)
                        epoch_cache.clear()
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank, world,
                            data_seed=args.seed, bos_id=ctok.bos_id, eos_id=ctok.eos_id,
                            work_match_block=args.work_match_block, epoch_cache=epoch_cache, pack_fn=pack_fn,
                            start_ep=cur_ep_m, start_frac=cur_frac_m, orphan_prefix=args.orphan_prefix, autostart=True,
                        )
                        stage_steps_done = 0
                        if rank == 0:
                            print(
                                f"[meta-ready] step={step} wall={time.perf_counter()-t_wall0:.1f}s "
                                f"meta_s={sel_stats.get('meta_s')} use_res={sel_stats.get('use_res')} "
                                f"use_inst={sel_stats.get('use_inst')}",
                                flush=True,
                            )

            if stage_idx + 1 < len(stages) and t_frac >= cur_end:
                cur_ep, cur_frac = loader.cursor_state(stage_steps_done)
                loader.close()
                stage_idx += 1
                cur_T, cur_B, cur_end = stages[stage_idx]
                loader = StageLoader(
                    toks, cats_mmap, cur_T, cur_B, rank, world,
                    data_seed=args.seed, bos_id=ctok.bos_id, eos_id=ctok.eos_id,
                    work_match_block=args.work_match_block, epoch_cache=epoch_cache, pack_fn=pack_fn,
                    start_ep=cur_ep, start_frac=cur_frac, orphan_prefix=args.orphan_prefix, autostart=True,
                )
                stage_steps_done = 0
                if rank == 0:
                    print(f"[stage->{stage_idx}] step={step} t_frac={t_frac:.3f} T={cur_T} B={cur_B} ep={cur_ep}+{cur_frac:.2f}", flush=True)

            # Clocked optimization step
            clock.start()
            step += 1
            stage_steps_done += 1
            ids_t, cu_t, mx_t, tgt_t, cat_t, val_t = loader.next_to_device(device)
            opt.zero_grad()

            lr_muon, af, cd_prog = clock_wsd_schedule(
                step, t_frac, peak_muon_lr,
                warmup_steps=args.warmup_steps, wsd_decay=args.wsd_decay,
                min_lr_frac=args.min_lr_frac, anneal_start=args.anneal_start, anneal_min=args.anneal_min,
            )
            lr_scale = lr_muon / max(1e-12, peak_muon_lr)
            lr_adam = peak_adam_lr * lr_scale
            eff_mom = args.muon_momentum - cd_prog * (args.muon_momentum - args.muon_cooldown_mom)
            eff_emb_drop = args.emb_drop_p * max(0.0, 1.0 - cd_prog)
            eff_beta_conj = args.beta_conj * (0.5 + 0.5 * af)

            val_f = val_t.float()
            w_lut = w_base_cpu * (1.0 - is_bg_cat * (1.0 - af))
            w_tok = w_lut[cat_t.long()] * val_f
            a_mask = ((cat_t == 6) | (cat_t == 7) | (cat_t == 10)).float() * val_f

            w_denom = w_tok.sum()
            w_work = dist.all_reduce(w_denom, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

            h = model.hidden(ids_t, cu_t, mx_t, emb_drop_p=eff_emb_drop)
            conj_t = phi_lut[tgt_t] if eff_beta_conj > 0.0 else None

            head_works = []
            if use_cuda_ce:
                args_stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
                main_loss = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt_t, w_tok, a_mask, w_denom, w_work, 1.0,
                    ce_ws, opt.g_head_sh, head_works, args_stats, conj_t, eff_beta_conj, True,
                )
                step_a_nll = args_stats[0]
                step_a_cnt = args_stats[1]
            else:
                if w_work is not None:
                    w_work.wait()
                main_loss, a_nll_f, a_cnt_f = cpu_homoconj_ce(
                    h, model.lm_head.weight, tgt_t, w_tok, a_mask, w_denom, conj_t, eff_beta_conj,
                )
                step_a_nll = torch.tensor(a_nll_f, device=device)
                step_a_cnt = torch.tensor(a_cnt_f, device=device)

            total_loss = main_loss

            # Annealed Detached-Head `<tool_call>` Multi-Horizon Adapter (`k=2, 3`)
            if mtp_head is not None and t_frac < args.mtp_stop_frac and cur_T >= 8:
                mtp_scale = max(0.0, 1.0 - t_frac / max(1e-6, args.mtp_stop_frac))
                if mtp_scale > 0.02:
                    pos_in_win = torch.arange(N_loc, device=device, dtype=torch.long) % cur_T
                    not_eos_0 = (ids_t != ctok.eos_id)
                    is_tc_tok = ((cat_t == 5) | (cat_t == 6) | (cat_t == 7) | (cat_t == 10)) & val_t
                    valid_k3 = (
                        is_tc_tok
                        & (pos_in_win + 3 < cur_T)
                        & not_eos_0
                    )
                    if N_loc > 3:
                        s_mask = valid_k3[:-3] & not_eos_0[1:-2] & not_eos_0[2:-1] & (ids_t[3:] != ctok.eos_id)
                        sel_idx = torch.nonzero(s_mask, as_tuple=False).squeeze(-1)
                    else:
                        sel_idx = torch.empty(0, device=device, dtype=torch.long)

                    # Fixed-size gather (no dynamic shape branching; cap at 2048 positions/rank)
                    if sel_idx.numel() > 2048:
                        stride_m = max(1, sel_idx.numel() // 2048)
                        sel_idx = sel_idx[::stride_m][:2048]

                    has_mtp = torch.tensor([1 if sel_idx.numel() >= 8 else 0], dtype=torch.int32, device=device)
                    if use_ddp:
                        dist.all_reduce(has_mtp, op=dist.ReduceOp.MIN)
                    if int(has_mtp.item()) > 0:
                        e_det = model.embed_tokens(ids_t, emb_drop_p=0.0).detach().to(h.dtype)
                        h_s = h.index_select(0, sel_idx)
                        e1 = e_det.index_select(0, sel_idx + 1)
                        e2 = e_det.index_select(0, sel_idx + 2)
                        t2 = ids_t.index_select(0, sel_idx + 2)
                        t3 = ids_t.index_select(0, sel_idx + 3)
                        h2 = mtp_head.head2(h_s, e1)
                        h3 = mtp_head.head3(h_s, e1, e2)
                        w_m = torch.ones(sel_idx.numel(), dtype=torch.float32, device=device)
                        den_m = torch.tensor(float(sel_idx.numel()), dtype=torch.float32, device=device)
                        if use_cuda_ce:
                            l2 = CK.FusedDenseBF16CE.apply(
                                h2, opt.head_act.detach(), t2, w_m, w_m, den_m, None, 1.0,
                                ce_ws, None, None, None, None, 0.0, False,
                            )
                            l3 = CK.FusedDenseBF16CE.apply(
                                h3, opt.head_act.detach(), t3, w_m, w_m, den_m, None, 1.0,
                                ce_ws, None, None, None, None, 0.0, False,
                            )
                        else:
                            l2, _, _ = cpu_homoconj_ce(h2, model.lm_head.weight.detach(), t2, w_m, w_m, den_m)
                            l3, _, _ = cpu_homoconj_ce(h3, model.lm_head.weight.detach(), t3, w_m, w_m, den_m)
                        total_loss = total_loss + mtp_scale * (args.mtp_w2 * l2 + args.mtp_w3 * l3)

            total_loss.backward()
            for hw in head_works:
                hw.wait()
            if use_cuda_ce and use_ddp and dist.get_backend() == "gloo":
                opt.g_head_sh.copy_(ce_ws.gW_fp32_pad[opt.v0:opt.v1])

            step_stats = opt.step(
                muon_lr=lr_muon,
                head_lr=lr_muon,
                emb_lr=lr_adam,
                scalar_lr=lr_adam,
                emb_wd=0.0,
                muon_momentum=eff_mom,
                used_direct_leaf=use_cuda_ce,
            )

            if t_frac >= args.swa_start and (step % max(1, args.swa_every) == 0):
                swa_w = 0.5 + 0.5 * min(1.0, (t_frac - args.swa_start) / max(1e-6, 1.0 - args.swa_start))
                opt.accumulate_swa(weight=swa_w)

            clock_ok = clock.stop()
            total_tokens += N_loc * world

            # Outside clock: lightweight logging + equal-token curve evaluation
            if step % max(1, args.log_every) == 0 or step == 1:
                cnt_v = max(1.0, float(step_a_cnt.item()))
                raw_bpb_approx = (float(step_a_nll.item()) / cnt_v) / (math.log(2.0) * 3.6)
                ema_args_bpb = raw_bpb_approx if ema_args_bpb is None else (0.85 * ema_args_bpb + 0.15 * raw_bpb_approx)
                if rank == 0:
                    wall_now = time.perf_counter() - t_wall0
                    tok_s = total_tokens / max(1e-3, time.perf_counter() - t_loop0)
                    print(
                        f"[step {step:4d}] tok={total_tokens/1e9:.3f}B wall={wall_now:.1f}s tf={t_frac:.3f} "
                        f"T={cur_T} lr={lr_muon:.5f} loss={float(main_loss.item()):.4f} "
                        f"ema_arg~={ema_args_bpb:.4f} gn=({step_stats['gnorm_muon']:.2f},{step_stats['gnorm_head']:.2f},{step_stats['gnorm_adam']:.2f}) "
                        f"swa={opt.swa_count} {tok_s/1e3:.1f}k/s",
                        flush=True,
                    )

            do_curve = args.curve_every_steps > 0 and (
                (step <= 3500 and step % args.curve_every_steps == 0)
                or (step > 3500 and step % (2 * args.curve_every_steps) == 0)
                or step == 3349
            )
            if do_curve:
                tc_ev0 = time.perf_counter()
                u_bpb = unseen_eval.evaluate(model, opt.head_act, device, num_passes=m_cfg["loop_num_passes"])
                s_bpb = seen_eval.evaluate(model, opt.head_act, device, num_passes=m_cfg["loop_num_passes"])
                ev_dt = time.perf_counter() - tc_ev0
                row = {
                    "step": int(step),
                    "tokens": int(total_tokens),
                    "tokens_B": round(total_tokens / 1e9, 5),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "train_loop_s": round(time.perf_counter() - t_loop0, 2),
                    "eval_s": round(ev_dt, 2),
                    "stage_T": int(cur_T),
                    "lr_muon": round(lr_muon, 6),
                    "unseen_tool_args_bpb": round(u_bpb, 6),
                    "seen_tool_args_bpb": round(s_bpb, 6),
                    "mem_gap_bpb": round(u_bpb - s_bpb, 6) if (math.isfinite(u_bpb) and math.isfinite(s_bpb)) else None,
                }
                curve_rows.append(row)
                if rank == 0:
                    print(
                        f"[curve@{step}] tok={row['tokens_B']:.3f}B unseen_bpb={u_bpb:.5f} "
                        f"seen_bpb={s_bpb:.5f} mem_gap={u_bpb - s_bpb:+.5f} ({ev_dt:.2f}s)",
                        flush=True,
                    )

            # Decide synchronized stop across all ranks
            if rank == 0:
                wall_elapsed = time.perf_counter() - t_wall0
                hit_max_steps = (args.max_steps > 0 and step >= args.max_steps)
                hit_wall = (args.max_steps <= 0 and wall_elapsed >= float(args.train_wall_s))
                stop_now = 1.0 if (not clock_ok or hit_max_steps or hit_wall) else 0.0
                ctrl_buf[1] = stop_now
            if use_ddp:
                dist.broadcast(ctrl_buf, src=0)
            if float(ctrl_buf[1].item()) > 0.5:
                break

        # 8. Post-Loop Clean Shutdown of Loader + Frobenius-Sphere SWA Sweep + `p in {3, 4}` Probe
        loader.close()
        loader = None

        # Ensure final SWA snapshot includes the endpoint if fewer than 2 snapshots were collected (e.g. smoke/early stop)
        if opt.swa_count == 0:
            opt.accumulate_swa(weight=1.0)
        opt.save_live_backup()

        t_post0 = time.perf_counter()
        u_live = unseen_eval.evaluate(model, opt.head_act, device, num_passes=m_cfg["loop_num_passes"])
        s_live = seen_eval.evaluate(model, opt.head_act, device, num_passes=m_cfg["loop_num_passes"])
        curve_rows.append({
            "tag": "final_live",
            "step": int(step),
            "tokens": int(total_tokens),
            "tokens_B": round(total_tokens / 1e9, 5),
            "wall_s": round(time.perf_counter() - t_wall0, 2),
            "train_loop_s": round(time.perf_counter() - t_loop0, 2),
            "stage_T": int(cur_T),
            "lr_muon": round(lr_muon, 6),
            "unseen_tool_args_bpb": round(u_live, 6),
            "seen_tool_args_bpb": round(s_live, 6),
            "mem_gap_bpb": round(u_live - s_live, 6) if (math.isfinite(u_live) and math.isfinite(s_live)) else None,
        })

        swa_scores = {"0.00": round(u_live, 6)}
        best_blend = 0.0
        best_u_bpb = u_live
        if opt.swa_count >= 2 and unseen_eval.total_bytes > 0:
            for b_cand in (0.50, 0.75, 0.88, 1.00):
                opt.apply_swa_blend(blend=b_cand, retract_frob=True)
                sc = unseen_eval.evaluate(model, opt.head_act, device, num_passes=m_cfg["loop_num_passes"])
                swa_scores[f"{b_cand:.2f}"] = round(sc, 6)
                if math.isfinite(sc) and sc < best_u_bpb:
                    best_u_bpb = sc
                    best_blend = b_cand
            if best_blend > 0.0:
                opt.apply_swa_blend(blend=best_blend, retract_frob=True)
            else:
                opt.restore_live_backup()

        # Test-time recurrence depth check (`loop_num_passes` = 3 vs 4 on unseen holdout)
        eval_num_passes = int(m_cfg["loop_num_passes"])
        p3_bpb = best_u_bpb
        p4_bpb = None
        if bool(args.probe_pass4) and unseen_eval.total_bytes > 0:
            M.uncompile_blocks()
            p4_cand = eval_num_passes + 1
            p4_bpb = unseen_eval.evaluate(model, opt.head_act, device, num_passes=p4_cand)
            wall_for_p4 = (time.perf_counter() - t_wall0) < (float(args.train_wall_s) + 12.0)
            if math.isfinite(p4_bpb) and (p4_bpb + 0.0005 < p3_bpb) and wall_for_p4:
                eval_num_passes = p4_cand
                best_u_bpb = p4_bpb

        # Zero-inference-cost static inverse-temperature fold (`lm_head.weight *= inv_tau`) calibrated on unseen repos
        best_inv_tau = 1.0
        if unseen_eval.total_bytes > 0 and (time.perf_counter() - t_wall0) < (float(args.train_wall_s) + 16.0):
            cand_inv_tau, cal_u_bpb, base_u_bpb = unseen_eval.calibrate_inv_temp(
                model, opt.head_act, device, num_passes=eval_num_passes
            )
            if cand_inv_tau != 1.0 and math.isfinite(cal_u_bpb):
                best_inv_tau = cand_inv_tau
                scaled_w = (model.lm_head.weight.data.float() * float(best_inv_tau)).to(model.lm_head.weight.dtype)
                model.lm_head.weight.data.copy_(scaled_w)
                opt.head_act.copy_(model.lm_head.weight.data.to(opt.head_act.dtype))
                best_u_bpb = unseen_eval.evaluate(model, opt.head_act, device, num_passes=eval_num_passes)

        best_s_bpb = seen_eval.evaluate(model, opt.head_act, device, num_passes=eval_num_passes)
        post_cal_s = round(time.perf_counter() - t_post0, 2)

        if rank == 0:
            print(
                f"[post] live_unseen={u_live:.5f} swa_best(b={best_blend:.2f})={p3_bpb:.5f} "
                f"p4={p4_bpb if p4_bpb is not None else float('nan'):.5f} -> eval_passes={eval_num_passes} "
                f"inv_tau={best_inv_tau:.3f} final_unseen={best_u_bpb:.5f} final_seen={best_s_bpb:.5f} "
                f"mem_gap={best_u_bpb - best_s_bpb:+.5f} ({post_cal_s:.2f}s)",
                flush=True,
            )

        # Synchronize CUDA & destroy process group BEFORE rank-0 checkpoint folding/saving (`KNOWN_FAILURES.md` #2 & #5)
        if has_cuda:
            torch.cuda.synchronize(device)
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

        # 9. Rank-0 Fold `SurfaceEmbedding` into `embed.weight` (0 inference cost) & Write Submission Artifacts
        if rank == 0:
            model.fold_surface_embedding_()
            ctok.save(os.path.join(args.out, "copy_tokenizer.json"))
            ctok.save(os.path.join(args.out, "tokenizer.json"))

            cfg_payload = {
                "arch": "inkling_2_mini",
                "model": dict(model.c),
                "eval_num_passes": int(eval_num_passes),
                "use_fused_attn": bool(used_fused_attn),
                "use_fused_ar": bool(used_fused_ar),
                "test_time_adaptation": False,
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f_cfg:
                json.dump(cfg_payload, f_cfg, indent=2)

            sd_out = {}
            for k, v in model.state_dict().items():
                t_cpu = v.detach().cpu()
                if t_cpu.ndim == 2 and k != "embed.weight":
                    t_cpu = t_cpu.to(torch.bfloat16)
                sd_out[k] = t_cpu
            torch.save(sd_out, os.path.join(args.out, "model.pt"))

            with open(os.path.join(args.out, "train_curve.json"), "w", encoding="utf-8") as f_cv:
                json.dump(curve_rows, f_cv, indent=2)

            meta_out = {
                "branch": "sr-15/exp04-inkling2-deep24-60m",
                "group": "A",
                "setup": "60m",
                "steps": int(step),
                "total_tokens": int(total_tokens),
                "total_tokens_B": round(total_tokens / 1e9, 5),
                "wall_s": round(time.perf_counter() - t_wall0, 2),
                "setup_s": round(setup_wall_s, 2),
                "post_cal_s": post_cal_s,
                "param_counts": p_counts,
                "checkpoint_loop": bool(model.c["checkpoint_loop"]),
                "smem_ce_verified": bool(smem_ce_verified),
                "used_fused_attn": bool(used_fused_attn),
                "used_fused_ar": bool(used_fused_ar),
                "folded_inv_tau": round(float(best_inv_tau), 4),
                "groupd_gate_info": groupd_gate_info,
                "retok_stats": retok_stats,
                "selection_stats": sel_stats,
                "swa_count": int(opt.swa_count),
                "swa_best_blend": float(best_blend),
                "swa_scores": swa_scores,
                "p3_unseen_bpb": round(p3_bpb, 6),
                "p4_unseen_bpb": round(p4_bpb, 6) if p4_bpb is not None else None,
                "eval_num_passes": int(eval_num_passes),
                "final_unseen_tool_args_bpb": round(best_u_bpb, 6),
                "final_seen_tool_args_bpb": round(best_s_bpb, 6),
                "final_mem_gap_bpb": round(best_u_bpb - best_s_bpb, 6)
                if (math.isfinite(best_u_bpb) and math.isfinite(best_s_bpb)) else None,
            }
            with open(os.path.join(args.out, "train_meta.json"), "w", encoding="utf-8") as f_mt:
                json.dump(meta_out, f_mt, indent=2)

            for tmp_fn in ("custom_tok.json", "_setup_ready.json", "_setup_err.txt"):
                fp = os.path.join(args.out, tmp_fn)
                if os.path.exists(fp):
                    try:
                        os.unlink(fp)
                    except OSError:
                        pass
            print(f"[done] saved Inkling-2-Mini checkpoint to {args.out} in {time.perf_counter() - t_wall0:.2f}s", flush=True)

    finally:
        if loader is not None:
            try:
                loader.close()
            except Exception:
                pass
        if meta_scanner is not None:
            try:
                meta_scanner.close()
            except Exception:
                pass
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        del toks, cats_mmap
        _cleanup_retok_dir(retok_tmp_dir, rank)


if __name__ == "__main__":
    _run_main()



