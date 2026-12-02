"""Group B (`sr-21/exp05-b60m-inkling1x-18l-extra-curric`): Data-Efficiency Curriculum on `Inkling 2 Mini` (`loop_num_passes=1`, `L=18`).

Controlled Group B data-efficiency ablation on top of `sr-70/ink18-noloop-60m` (`#ad324e5`, `1x`, `L=18`, `D=1024`, `I=3072`):
  - Lossless `IsoHomoCopyTikTok` (`V=32,768`) + `SystemBodyMacro` (`<=24` recurring system prompts) fitted strictly on `--data/train`
  - Pre-tagged 10-Category Role + Escape/Gutter-Canonicalized Copy/Synthesis Weights + `FusedDenseBF16CE`
  - Runtime-profiled zero-hardcoding `<data>/train/extra/` background streamer (`extra_worker.py`, `OMP_NUM_THREADS=1`, GPFS `/tmp`)
    with `NormV3` schema harmonization + `R01-Gate` (`100%` unseen/unsolved primary repos, `20%` solved repos) + `EmptyArgsMask`,
    mixed at `p=0.62` (`55%` Tier-0 / `45%` Tier-1) and linearly annealed `0.56 -> 0.78` (`0%` extra for final `22%` pure primary polish)
  - 2-Stage Constant-Batch (`16Kx16 -> 32Kx8`, `stage3_double_batch=0`) eliminating the 2nd Inductor compile stall
  - Post-extra `Sphere-PEMA` (`t_0=0.77, start=0.78, gamma in {1.94, 3.50}`) + `Sphere-SWA` + Disjoint `1/tau*` `lm_head` Calibration
  - Strictly causal, stateless `M.logits`, zero test-time adaptation (`budget.json = {"test_time_adaptation": false}`).
"""
import os

# Per-rank isolated /tmp JIT caches BEFORE `import torch` / `triton` to avoid shared-FS lock races
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
from concurrent.futures import ThreadPoolExecutor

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
import cuda_kernels as CK
import model as M
import optim_zero1 as OZ
from atomic_tagger import ToolArgsTokenTagger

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
    ap.add_argument("--lr_mult", type=float, default=1.00)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    # sr-70: Inkling 2 Mini without the loop, deeper (`D=1024`, 18 physical layers, 1 pass -> 18 visits; #ad324e5)
    ap.add_argument("--layers", type=int, default=18)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sconv_kernel", type=int, default=4)
    ap.add_argument("--loop_passes", type=int, default=1)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=15)   # sr-70: with 1 pass this only marks the split-checkpointed middle
    ap.add_argument("--attn_res_block", type=int, default=3)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=1)
    ap.add_argument("--split_checkpoint_loop", type=int, default=1)
    # Constant-N_loc Progressive Schedule + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage3_double_batch", type=int, default=0)
    ap.add_argument("--stage1_end", type=float, default=0.20)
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
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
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
    # SMEM CE + Regularization + Hyperball SWA + Wall-Clock Controller (`[A][15m]` defaults matched to `sr-30` control)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    ap.add_argument("--head_drop", type=float, default=0.0)
    ap.add_argument("--emb_wd", type=float, default=0.0)
    ap.add_argument("--swa_k", type=int, default=14)
    ap.add_argument("--swa_start", type=float, default=0.86)
    ap.add_argument("--holdout_docs", type=int, default=64)
    ap.add_argument("--post_reserve_s", type=float, default=12.0)
    ap.add_argument("--target_train_wall", type=float, default=3420.0)   # sr-70: 1-hour run, as sr-69 #9e567d6
    ap.add_argument("--max_steps", type=int, default=0)   # sr-70: time mode
    ap.add_argument("--step_wall_cap", type=float, default=8400.0)   # sr-69: step mode stops here (judge kills at 9000 s)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--preflight", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    # Group B Data-Efficiency, Extra-Data Curriculum & Post-Training Weight-Space Calibration flags
    ap.add_argument("--use_system_macros", type=int, default=1)
    ap.add_argument("--golden_part_tile", type=int, default=1)
    ap.add_argument("--mask_empty_args", type=int, default=0)
    ap.add_argument("--extra_mode", type=str, default="curated_anneal", choices=["off", "naive", "tier0_only", "curated_anneal"])
    ap.add_argument("--extra_root", type=str, default="")
    ap.add_argument("--extra_tier0_subsets", type=str, default="auto")
    ap.add_argument("--extra_tier1_subsets", type=str, default="auto")
    ap.add_argument("--extra_body_p", type=float, default=0.62)
    ap.add_argument("--extra_t0_share", type=float, default=0.55)
    ap.add_argument("--extra_anneal_start", type=float, default=0.56)
    ap.add_argument("--extra_zero_frac", type=float, default=0.78)
    ap.add_argument("--extra_norm_v3", type=int, default=1)
    ap.add_argument("--extra_r01_gate", type=int, default=1)
    ap.add_argument("--extra_r2_keep", type=float, default=0.20)
    ap.add_argument("--extra_mask_empty_args", type=int, default=1)
    ap.add_argument("--extra_excl_nonsub10", type=int, default=0)
    ap.add_argument("--extra_shard_toks_m", type=float, default=45.0)
    ap.add_argument("--extra_max_toks_t0_b", type=float, default=1.60)
    ap.add_argument("--extra_max_toks_t1_b", type=float, default=1.40)
    ap.add_argument("--extra_max_gb", type=float, default=14.0)
    ap.add_argument("--extra_threads", type=int, default=8)
    ap.add_argument("--extra_ctx_warmup", type=int, default=2048)
    ap.add_argument("--pema_origin", type=float, default=0.77)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_gammas", type=str, default="1.94,3.50")
    ap.add_argument("--pema_n", type=int, default=22)
    ap.add_argument("--temp_cal", type=int, default=1)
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
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip") as s:
            while True:
                buf = s.read(16777216)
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


_RE_WS_SLUG = re.compile(r"/workspace/([A-Za-z0-9_.\-]+)")


def _extract_exact_repo_key_marin(src_toks, src_offs, src_dec, doc_idx: int) -> str:
    """Extracts exact OpenHands `repo_key` (`<owner>_<repo>`, lowercased) from random-access `tokens.bin` without gzip I/O (@sr-17 #ae0513e)."""
    slo, shi = int(src_offs[doc_idx, 0]), int(src_offs[doc_idx, 1])
    if shi <= slo:
        return ""
    eot = getattr(src_dec, "eot_id", None)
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
        self._pa_table = None
        try:
            import pyarrow as pa
            from itertools import accumulate
            pa_offs = np.fromiter(accumulate(map(len, pb), initial=0), dtype=np.int64)
            self._pa_table = pa.Array.from_buffers(
                pa.large_binary(),
                len(pb),
                [None, pa.py_buffer(pa_offs), pa.py_buffer(b"".join(pb))],
            )
        except Exception:
            self._pa_table = None

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        if self._pa_table is not None:
            try:
                import pyarrow as pa
                import pyarrow.compute as pc
                idx = np.ascontiguousarray(toks[lo:hi], dtype=np.uint32)
                keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
                values = pc.take(self._pa_table, keys, boundscheck=True)
                _, offsets, data = values.buffers()
                end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
                if data is None or end <= 0:
                    return "", has_bos, has_eos
                return str(memoryview(data)[:end], "utf-8", "replace"), has_bos, has_eos
            except Exception:
                pass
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
    use_system_macros: bool = False,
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

    # Runtime §1.2-compliant SystemBodyMacro discovery strictly between special-token system delimiters (0 hardcoded text)
    sys_bodies_list = []
    sys_probe_samples = []
    if use_system_macros:
        sys_counts = collections.Counter()
        n_probed = 0
        sys_wrappers = (
            ("<|start_header_id|>system<|end_header_id|>", "<|eot_id|>"),
            ("<|im_start|>system", "<|im_end|>"),
        )
        for idx in cand_idxs[: min(128, len(cand_idxs))]:
            slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            if shi - slo <= 8:
                continue
            sh_s, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 4096))
            if not sh_s:
                continue
            n_probed += 1
            if len(sys_probe_samples) < 4:
                sys_probe_samples.append(sh_s)
            for op, cl in sys_wrappers:
                p0 = sh_s.find(op)
                if 0 <= p0 <= 64:
                    b0 = p0 + len(op)
                    p1 = sh_s.find(cl, b0)
                    if p1 > b0:
                        b_str = sh_s[b0:p1]
                        b_len = len(b_str.encode("utf-8"))
                        if 256 <= b_len <= 32768:
                            sys_counts[b_str] += 1
                    break
        min_hits = max(4, int(0.05 * max(1, n_probed)))
        for b_str, cnt in sys_counts.most_common(4):
            if cnt >= min_hits:
                sys_bodies_list.append(b_str)
        if sys_bodies_list:
            print(
                f"[sys_macros] discovered {len(sys_bodies_list)} lossless system body macro(s) from {n_probed} docs: "
                f"byte_lens={[len(x.encode('utf-8')) for x in sys_bodies_list]}",
                flush=True,
            )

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
        for sb in sys_bodies_list:
            if sb in sc:
                sc = sc.replace(sb, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(sys_bodies_list))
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

    sys_body_map = {}
    for b_str in sys_bodies_list:
        sys_body_map[b_str] = nxt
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
        system_bodies=sys_body_map if sys_body_map else None,
    )

    for s in (sys_probe_samples + texts[:min(8, len(texts))]):
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)  # room for merged.u16 + merged_cats.u8 + temporary shards
    for base in (tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


def _encode_array_one(ctok, text: str):
    return ctok.encode_to_numpy(text)


def _encode_array_batch(ctok, texts, num_threads: int):
    if len(texts) == 0:
        return []
    enc_np = getattr(getattr(ctok, "_enc", None), "encode_to_numpy", None)
    if enc_np is None and not getattr(ctok, "system_bodies", None):
        return ctok.encode_batch(texts, num_threads=num_threads)
    from functools import partial
    with ThreadPoolExecutor(max_workers=max(1, int(num_threads))) as pool:
        return list(pool.map(partial(_encode_array_one, ctok), texts))


def retokenize_corpus_parallel(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    ctok: M.CopyTikTok,
    args,
    rank: int,
    world: int,
    use_ddp: bool,
    forced_tmp_dir: str = "",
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
                _encode_array_batch(ctok, cal_texts, num_threads=threads_per_rank)
                tc = max(1e-3, time.perf_counter() - tc0)
                cal_mb_s = (cal_bytes / 1e6) / tc
                est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
                est_wall_s = est_total_mb / max(0.5, cal_mb_s * world * 0.85)
                if est_wall_s <= args.retok_max_s:
                    n_use = n_total
                else:
                    frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
                    n_use = min(n_total, max(1, int(round(n_total * frac))))
            est_src_toks = int((src_offs[:, 1] - src_offs[:, 0]).sum()) if n_total else 0
            est_u16_bytes = int(est_src_toks * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
            if forced_tmp_dir:
                os.makedirs(forced_tmp_dir, exist_ok=True)
                tmp_dir = forced_tmp_dir
            else:
                tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
            meta = [tmp_dir, int(n_use), float(cal_mb_s), None]
        except BaseException as exc:
            traceback.print_exc()
            meta = [None, 0, 0.0, f"{type(exc).__name__}: {exc}"]
    else:
        meta = [None, 0, 0.0, None]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[3] is not None:
        raise RuntimeError(f"rank-0 retokenize setup failed: {meta[3]}")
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
            enc_list = _encode_array_batch(ctok, texts, num_threads=threads_per_rank)
            parts = []
            for ids, (hb, he) in zip(enc_list, flags):
                n_i = len(ids) + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if len(ids):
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



def _cleanup_retok_dir(retok_tmp_dir: str, rank: int):
    if rank == 0 and retok_tmp_dir and os.path.isdir(retok_tmp_dir):
        shutil.rmtree(retok_tmp_dir, ignore_errors=True)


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
    """10-category corpus probe (`0s` overhead via pre-tagged `cats_mmap`) with dataset-agnostic fallback."""
    n_probe = min(len(offs), 64)
    counts = np.zeros(10, dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            counts += np.bincount(cats_mmap[slo:shi], minlength=10)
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
    """Picks up to `k_holdout` strictly unseen-repo sessions from `--data/train` with zero sibling-repo leakage.

    When `meta` repo keys are available, selects length-eligible `rc == 1` singleton repos first; if fewer than
    `k_holdout` exist (e.g. small subsets), adds whole `rc == 2` repos (all sessions of each chosen repo held out
    together) and NEVER falls through to `rc > 2` multi-session repos (avoiding seen-repo leakage into `val_sub`).
    """
    n = len(offs)
    if k_holdout <= 0 or n < 8:
        return []
    if n < max(96, k_holdout * 8):
        k_holdout = min(k_holdout, max(2, n // 5))
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(64 if n < 96 else 512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))
    rng = np.random.default_rng((seed, 271828))

    if meta is not None:
        _, repos, _ = meta
        by_repo = collections.defaultdict(list)
        for i in range(n):
            if repos[i]:
                by_repo[repos[i]].append(i)
        if by_repo:
            rc1 = [idxs[0] for idxs in by_repo.values() if len(idxs) == 1 and min_l <= lens[idxs[0]] <= max_l]
            rng.shuffle(rc1)
            chosen = list(rc1[:k_holdout])
            if len(chosen) < k_holdout:
                rc2_groups = [
                    idxs for idxs in by_repo.values()
                    if len(idxs) == 2 and all(min_l <= lens[j] <= max_l for j in idxs)
                ]
                rng.shuffle(rc2_groups)
                for grp in rc2_groups:
                    if len(chosen) + len(grp) <= k_holdout:
                        chosen.extend(grp)
                    if len(chosen) >= k_holdout:
                        break
            if chosen:
                return sorted(int(x) for x in chosen)

    pc = collections.Counter(int(x) for x in prompt_hashes)
    singletons = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l]
    if len(singletons) < k_holdout:
        s_set = set(singletons)
        singletons.extend(i for i in range(n) if lens[i] >= min_l and i not in s_set)
    if not singletons:
        return []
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
    data_subset_frac: float = 1.0,
    subset_seed: int = 4242,
):
    """Within-Repo Token-Weighted Normalized Adaptive Selection, excluding `holdout_set` (with optional DataDecide repo-stratified subset)."""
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

    # Optional DataDecide (Magnusson et al., 2025) repo-stratified subset for 15m multi-epoch proxy screens
    is_sub_excl = np.zeros(N, dtype=bool)
    sub_frac = float(data_subset_frac)
    if 0.0 < sub_frac < 0.999:
        rng_sub = np.random.default_rng(int(subset_seed))
        if use_repo and n_repos >= 4:
            r_toks_raw = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
            active_r = [r for r in range(n_repos) if r_toks_raw[r] > 0.0]
            active_r.sort(key=lambda r: (-r_toks_raw[r], r))
            keep_repos = set()
            # Stratified quantile bins of 20 repos so top/mid/tail repo distribution matches 100% corpus
            for blk_i in range(0, len(active_r), 20):
                blk = list(active_r[blk_i : blk_i + 20])
                rng_sub.shuffle(blk)
                k_keep = max(1, int(round(len(blk) * sub_frac)))
                keep_repos.update(blk[:k_keep])
            for i in range(N):
                if (not is_hold[i]) and (int(repo_ids[i]) not in keep_repos):
                    is_sub_excl[i] = True
        else:
            cand = np.flatnonzero(~is_hold)
            k_keep = max(1, int(round(len(cand) * sub_frac)))
            keep_idx = set(int(x) for x in rng_sub.choice(cand, size=k_keep, replace=False))
            for i in cand:
                if int(i) not in keep_idx:
                    is_sub_excl[int(i)] = True
    is_excl = is_hold | is_sub_excl
    eff_L_train = np.where(is_excl, 0.0, eff_L)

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
    q_raw[is_excl] = 0.0

    # Unbiased quality weighting: do NOT divide by per-repo mean_q (which cancelled res0_rel on pure-res0 repos; @sr-39 #a9cebe1)
    score = repo_w[repo_ids] * q_raw
    score[is_excl] = 0.0

    tot_eff = float(eff_L_train.sum())
    if (not use_repo) and (not use_res) and (not use_inst):
        p_inc = np.where(is_excl, 0.0, 1.0).astype(np.float32)
    else:
        target_t = float(tier_a_frac) * tot_eff
        if target_t >= 0.995 * tot_eff:
            p_inc = np.where(is_excl, 0.0, 1.0).astype(np.float32)
        else:
            lo, hi = 0.0, 200.0
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(1.0, mid * score) * eff_L_train)) < target_t:
                    lo = mid
                else:
                    hi = mid
            p_inc = np.minimum(1.0, 0.5 * (lo + hi) * score).astype(np.float32)
            p_inc[is_excl] = 0.0

    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "n_sub_excl": int(is_sub_excl.sum()),
        "data_subset_frac": round(sub_frac, 4),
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
            # Exact systematic PPS: only force inclusion when p_inc >= 1.0 (fixes singleton res=0 100% leak; @sr-39 #a9cebe1)
            pps_grp = []
            for idx in grp:
                if float(p_inc[idx]) >= 0.999999:
                    always_list.append(idx)
                else:
                    pps_grp.append(idx)
            if pps_grp:
                r_idxs = np.asarray(pps_grp, dtype=np.int64)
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
    """Packs `<=T` sessions intact and `>T` sessions via 1-Window Rotating Eval-Aligned FFD (`L=T, S=T//2`)."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    full_bins = []
    short_segs = []
    long_pref_unused = []
    long_pref_all = []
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
            if golden_part_tile:
                q_key = ((hv * 2654435761) + int(epoch) * 1640531527) & 0xFFFFFFFF
                cand = (q_key, s_idx, slo, shi)
                if w > 0:
                    long_pref_unused.append(cand)
                else:
                    long_pref_all.append(cand)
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

    if golden_part_tile and heap:
        cands = long_pref_unused if long_pref_unused else long_pref_all
        if cands:
            cands.sort()
            gaps = sorted(((T - used, b_idx) for (used, b_idx) in heap if (T - used) >= 2048), reverse=True)
            n_c = len(cands)
            for g_i, (rem, b_idx) in enumerate(gaps):
                _, p_idx, p_lo, p_hi = cands[g_i % n_c]
                take = min(rem, p_hi - p_lo)
                if take >= 2048:
                    packed_bins[b_idx].append((p_idx, p_lo, p_lo + take, 0))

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


def assemble_and_tag_bin_fast(toks: np.ndarray, cats_mmap: np.ndarray, segs, T: int, bos_id: int, eos_id: int):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` (`100%` bit-exact to `assemble_and_tag_bin`)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    n_segs = len(segs)
    for seg_i, (s_idx, a_lo, a_hi, sf) in enumerate(segs):
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]
        elif sf < L:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = 6
        pos += L
        if seg_i + 1 < n_segs and L > 0 and ids[pos - 1] != eos_id:
            ids[pos - 1] = eos_id
            cats[pos - 1] = 0
            elig_tgt[pos - 1] = False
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


class ExtraShardPool:
    """Thread-safe zero-stall read-only mmap pool for background-tokenized `<data>/train/extra/` shards.

    Supports runtime-profiled Tier-0 (closest exact-schema reasoning trajectories) and Tier-1
    (schema-harmonized reasoning trajectories) with WSD cooldown annealing back to pure primary `<data>/train`.
    Each DDP rank draws strictly from its disjoint doc stripe (`doc_i % world == rank`) so no two GPUs
    ever train on the same extra session simultaneously.
    """

    def __init__(
        self,
        mode: str,
        rank: int,
        world: int,
        seed: int,
        body_p: float = 0.62,
        t0_share: float = 0.55,
        anneal_start: float = 0.72,
        zero_frac: float = 0.78,
        cd_t0_start: float = -1.0,
        cd_t0_end: float = 0.0,
        cd_t1_end: float = 0.0,
        ctx_warmup: int = 2048,
    ):
        self.mode = str(mode)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.body_p = max(0.0, min(0.95, float(body_p)))
        self.t0_share = max(0.0, min(1.0, float(t0_share)))
        self.anneal_start = max(0.10, min(0.99, float(anneal_start)))
        self.zero_frac = max(self.anneal_start + 0.01, min(1.0, float(zero_frac)))
        self.cd_t0_start = float(cd_t0_start)
        self.cd_t0_end = max(0.0, min(0.95, float(cd_t0_end)))
        self.cd_t1_end = max(0.0, min(0.95, float(cd_t1_end)))
        self.ctx_warmup = int(ctx_warmup)

        self._lock = threading.Lock()
        self._seen_keys = set()
        self._shards = {0: [], 1: []}
        self._cur = {0: [0, 0, 0], 1: [0, 0, 0]}  # [shard_pos, doc_pos, pass_idx]
        self._t_frac = 0.0
        self.tot_toks_ready = {0: 0, 1: 0}
        self.tot_docs_ready = {0: 0, 1: 0}
        self.bins_drawn = {0: 0, 1: 0}
        self.toks_drawn = {0: 0, 1: 0}

    def set_t_frac(self, t_frac: float):
        self._t_frac = max(0.0, min(1.0, float(t_frac)))

    def add_shards(self, metas: list) -> int:
        added = 0
        for m in metas:
            if not isinstance(m, dict):
                continue
            key = str(m.get("prefix", ""))
            if not key or key in self._seen_keys:
                continue
            tier = int(m.get("tier", 0))
            if tier not in (0, 1):
                continue
            tok_p = m.get("tok_path", "")
            cat_p = m.get("cat_path", "")
            off_p = m.get("off_path", "")
            n_toks = int(m.get("n_toks", 0))
            if n_toks <= 0 or (not os.path.isfile(tok_p)) or (not os.path.isfile(cat_p)) or (not os.path.isfile(off_p)):
                continue
            try:
                toks_mm = np.memmap(tok_p, dtype=np.uint16, mode="r", shape=(n_toks,))
                cats_mm = np.memmap(cat_p, dtype=np.uint8, mode="r", shape=(n_toks,))
                offs = np.load(off_p)
                n_docs = len(offs)
                if n_docs <= 0:
                    continue
                my_docs = np.arange(self.rank, n_docs, self.world, dtype=np.int64)
                if len(my_docs) == 0:
                    my_docs = np.arange(n_docs, dtype=np.int64)
                rng_s = np.random.default_rng((self.seed, tier, int(m.get("shard_idx", 0)), self.rank))
                rng_s.shuffle(my_docs)
                entry = {
                    "toks": toks_mm,
                    "cats": cats_mm,
                    "offs": offs,
                    "my_docs": my_docs,
                    "n_toks": n_toks,
                    "n_docs": n_docs,
                    "subsets": m.get("subsets", []),
                }
                with self._lock:
                    self._seen_keys.add(key)
                    self._shards[tier].append(entry)
                    self.tot_toks_ready[tier] += n_toks
                    self.tot_docs_ready[tier] += n_docs
                added += 1
            except Exception:
                continue
        return added

    def current_probs(self):
        """Return `(p_t0, p_t1)` active probabilities given ready shards and WSD schedule `t_frac`."""
        if self.mode == "off":
            return 0.0, 0.0
        with self._lock:
            has0 = len(self._shards[0]) > 0
            has1 = len(self._shards[1]) > 0
        if (not has0) and (not has1):
            return 0.0, 0.0

        tf = self._t_frac
        if self.mode == "naive":
            # Flat unannealed mixture replicating Measurement 1/2
            return (self.body_p if has0 else 0.0), 0.0

        if self.mode == "tier0_only":
            if not has0:
                return 0.0, 0.0
            if tf < self.anneal_start:
                return self.body_p, 0.0
            end_f = self.zero_frac if self.cd_t0_end <= 1e-6 else 1.0
            if self.cd_t0_end <= 1e-6 and tf >= end_f:
                return 0.0, 0.0
            p0_s = self.body_p if self.cd_t0_start < 0.0 else max(0.0, min(0.95, self.cd_t0_start))
            u = min(1.0, (tf - self.anneal_start) / max(1e-6, end_f - self.anneal_start))
            p0 = p0_s + u * (self.cd_t0_end - p0_s)
            return max(0.0, min(0.95, p0)), 0.0

        # curated_anneal: Body mixes Tier-0 + Tier-1; anneals to 0 by `zero_frac` so WSD cooldown is 100% pure /data/train!
        if tf < self.anneal_start:
            if has0 and has1:
                p0 = self.body_p * self.t0_share
                p1 = self.body_p * (1.0 - self.t0_share)
                return p0, p1
            if has0:
                return self.body_p, 0.0
            return 0.0, self.body_p

        zero_both = (self.cd_t0_end <= 1e-6 and self.cd_t1_end <= 1e-6)
        end_f = self.zero_frac if zero_both else 1.0
        if zero_both and tf >= end_f:
            return 0.0, 0.0
        u = min(1.0, (tf - self.anneal_start) / max(1e-6, end_f - self.anneal_start))
        # Rapidly anneal Tier-1 (schema-harmonized subsets) to cd_t1_end in first half of anneal ramp
        u1 = min(1.0, u * 2.0)
        p1_start = self.body_p * (1.0 - self.t0_share) if has1 else 0.0
        p0_body = (self.body_p * self.t0_share) if (has0 and has1) else (self.body_p if has0 else 0.0)
        p0_start = p0_body if self.cd_t0_start < 0.0 else max(0.0, min(0.95, self.cd_t0_start))
        p1 = max(0.0, p1_start + u1 * (self.cd_t1_end - p1_start)) if has1 else 0.0
        p0 = max(0.0, p0_start + u * (self.cd_t0_end - p0_start)) if has0 else 0.0
        tot = p0 + p1
        if tot > 0.95:
            sc = 0.95 / tot
            p0 *= sc
            p1 *= sc
        return p0, p1

    def _next_doc(self, tier: int):
        """Pop next `(entry, doc_idx, pass_idx)` from `tier` under lock (never repeating until full pass wraps)."""
        with self._lock:
            sh_list = self._shards[tier]
            if not sh_list:
                return None
            sp, dp, p_idx = self._cur[tier]
            if sp >= len(sh_list):
                sp, dp, p_idx = 0, 0, p_idx + 1
            entry = sh_list[sp]
            if dp >= len(entry["my_docs"]):
                sp += 1
                dp = 0
                if sp >= len(sh_list):
                    sp = 0
                    p_idx += 1
                entry = sh_list[sp]
            doc_idx = int(entry["my_docs"][dp])
            dp += 1
            self._cur[tier] = [sp, dp, p_idx]
            return entry, doc_idx, p_idx

    def sample_bin(self, tier: int, T: int, bos_id: int, eos_id: int):
        """Pack a zero-waste length-`T` bin from consecutive docs in `tier`."""
        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0
        warm = min(max(0, self.ctx_warmup), T // 4)
        S = max(1, T // 2)
        for _ in range(16):
            if pos >= T:
                break
            rem = T - pos
            if pos > 0 and rem < 256:
                break
            nxt = self._next_doc(tier)
            if nxt is None:
                break
            entry, d_idx, p_idx = nxt
            slo = int(entry["offs"][d_idx, 0])
            shi = int(entry["offs"][d_idx, 1])
            n = shi - slo
            if n <= 1:
                continue
            if n <= rem:
                ids[pos:pos + n] = entry["toks"][slo:shi]
                cats[pos:pos + n] = entry["cats"][slo:shi]
                elig[pos:pos + n] = True
                pos += n
            elif pos == 0:
                # Document > T: keep anchored prefix w=0 on pass 0 (preserves system macro + issue + copy antecedents; #28ffad2 a6)
                n_win = (n - T + S - 1) // S + 1
                w = p_idx % n_win
                if w == 0:
                    a_lo, a_hi, sf = slo, slo + T, 0
                elif w == n_win - 1:
                    a_lo, a_hi, sf = shi - T, shi, warm
                else:
                    a_lo, a_hi, sf = slo + w * S, slo + w * S + T, warm
                ids[:] = entry["toks"][a_lo:a_hi]
                cats[sf:] = entry["cats"][a_lo + sf:a_hi]
                elig[sf:] = True
                pos = T
                break
            else:
                # Fit prefix of next doc cleanly in remaining space if >= 1024 tokens
                if rem >= 1024:
                    ids[pos:T] = entry["toks"][slo:slo + rem]
                    cats[pos:T] = entry["cats"][slo:slo + rem]
                    elig[pos:T] = True
                    pos = T
                break
        _pad_tail_2048(ids, pos, T, eos_id)
        self.bins_drawn[tier] += 1
        self.toks_drawn[tier] += pos
        return ids, cats, elig

    def summary(self) -> dict:
        with self._lock:
            return {
                "mode": self.mode,
                "t0_shards": len(self._shards[0]),
                "t1_shards": len(self._shards[1]),
                "t0_ready_M": round(self.tot_toks_ready[0] / 1e6, 1),
                "t1_ready_M": round(self.tot_toks_ready[1] / 1e6, 1),
                "t0_drawn_M": round(self.toks_drawn[0] / 1e6, 1),
                "t1_drawn_M": round(self.toks_drawn[1] / 1e6, 1),
                "t0_bins": int(self.bins_drawn[0]),
                "t1_bins": int(self.bins_drawn[1]),
            }


def start_extra_worker(
    args,
    tok_json: str,
    extra_dir: str,
    stop_file: str,
    train_dir: str = "",
    hold_repos_file: str = "",
    r2_repos_file: str = "",
):
    """Spawn independent rank-0 `extra_worker.py` subprocess (zero CUDA, zero fork() after NCCL, §1.2 runtime discovery)."""
    mode = str(args.extra_mode)
    if mode == "off":
        return None
    worker_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extra_worker.py")
    if not os.path.isfile(worker_py):
        print(f"[extra_worker] missing {worker_py}, disabling extra streaming", flush=True)
        return None
    extra_root = str(args.extra_root).strip() or (os.path.join(train_dir, "extra") if train_dir else "")
    primary_jsonl = os.path.join(train_dir, "sessions.jsonl.gz") if train_dir else ""
    if not extra_root or not os.path.isdir(extra_root):
        print(f"[extra_worker] extra_root={extra_root!r} absent; running primary-only", flush=True)
        return None

    raw_t0 = args.extra_tier0_subsets.strip()
    raw_t1 = args.extra_tier1_subsets.strip()
    if mode == "naive":
        t0_subs = "auto_naive" if raw_t0 in ("", "auto") else raw_t0
        t1_subs = "none"
        t0_think, t0_res1, t0_rr = 0, 0, 1
        t1_think, t1_res1, t1_rr = 0, 0, 0
        max_t0 = max(float(args.extra_max_toks_t0_b), float(args.extra_max_toks_t0_b) + float(args.extra_max_toks_t1_b))
        max_t1 = 0.0
    elif mode == "tier0_only":
        t0_subs = "auto" if raw_t0 in ("", "auto") else raw_t0
        t1_subs = "none"
        t0_think, t0_res1, t0_rr = 1, 1, 1
        t1_think, t1_res1, t1_rr = 1, 1, 0
        max_t0 = float(args.extra_max_toks_t0_b)
        max_t1 = 0.0
    else:
        # curated_anneal: §1.2-compliant runtime DSIR discovery (Tier-0 = closest exact-harness <think> res=1, Tier-1 = remaining compatible)
        t0_subs = "auto" if raw_t0 in ("", "auto") else raw_t0
        t1_subs = "auto" if raw_t1 in ("", "auto") else raw_t1
        t0_think, t0_res1, t0_rr = 1, 1, 1
        t1_think, t1_res1, t1_rr = 1, 1, 1
        max_t0 = float(args.extra_max_toks_t0_b)
        max_t1 = float(args.extra_max_toks_t1_b)

    os.makedirs(extra_dir, exist_ok=True)
    cmd = [
        sys.executable, "-I", worker_py,
        "--tok_json", tok_json,
        "--primary_jsonl", primary_jsonl,
        "--extra_root", extra_root,
        "--out_dir", extra_dir,
        "--stop_file", stop_file,
        "--tier0_subsets", t0_subs,
        "--tier1_subsets", t1_subs,
        "--t0_require_think", str(t0_think),
        "--t0_res1_only", str(t0_res1),
        "--t0_round_robin", str(t0_rr),
        "--t1_require_think", str(t1_think),
        "--t1_res1_only", str(t1_res1),
        "--t1_round_robin", str(t1_rr),
        "--shard_toks_m", str(float(args.extra_shard_toks_m)),
        "--max_toks_t0_b", str(max_t0),
        "--max_toks_t1_b", str(max_t1),
        "--max_gb", str(float(args.extra_max_gb)),
        "--threads", str(max(1, int(args.extra_threads))),
        "--extra_norm_v3", str(int(bool(args.extra_norm_v3))),
        "--mask_empty_args", str(int(bool(args.extra_mask_empty_args) or bool(args.mask_empty_args))),
        "--excl_nonsub10", str(int(bool(args.extra_excl_nonsub10))),
    ]
    if hold_repos_file:
        cmd.extend(["--hold_repos_file", hold_repos_file])
    if r2_repos_file and float(args.extra_r2_keep) < 1.0:
        cmd.extend(["--r2_repos_file", r2_repos_file, "--r2_keep", str(float(args.extra_r2_keep))])
    print(
        f"[extra_worker] spawning mode={mode} root={extra_root} t0={t0_subs}(think={t0_think},res1={t0_res1}) "
        f"t1={t1_subs}(think={t1_think},res1={t1_res1}) norm_v3={int(bool(args.extra_norm_v3))} "
        f"r01={int(bool(args.extra_r01_gate))}(r2={args.extra_r2_keep}) max_gb={args.extra_max_gb} dir={extra_dir}",
        flush=True,
    )
    return subprocess.Popen(cmd, close_fds=True)


def poll_extra_shards_ddp(extra_dir: str, seen_files: set, extra_pool: ExtraShardPool, rank: int, use_ddp: bool) -> int:
    """Rank-0-guarded (00:45 UTC rule) discovery & DDP broadcast of newly ready extra shards."""
    new_metas = []
    if rank == 0 and extra_dir:
        try:
            if os.path.isdir(extra_dir):
                for fn in sorted(os.listdir(extra_dir)):
                    if not fn.endswith(".ready.json") or fn in seen_files:
                        continue
                    fp = os.path.join(extra_dir, fn)
                    try:
                        with open(fp, "r", encoding="utf-8") as f:
                            m = json.load(f)
                        seen_files.add(fn)
                        new_metas.append(m)
                    except Exception:
                        pass
        except Exception:
            traceback.print_exc()
            new_metas = []
    if use_ddp:
        obj = [new_metas]
        dist.broadcast_object_list(obj, src=0)
        new_metas = obj[0] if isinstance(obj[0], list) else []
    if new_metas:
        return extra_pool.add_shards(new_metas)
    return 0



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
        extra_pool: ExtraShardPool = None,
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
        self.extra_pool = extra_pool
        self._extra_rng = np.random.default_rng((int(data_seed), int(rank), 271828))
        self.prim_bins_drawn = 0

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
                p_t0, p_t1 = self.extra_pool.current_probs() if self.extra_pool is not None else (0.0, 0.0)
                used_prim = False
                base = pos * self.B + self.lo
                for j in range(self.bl):
                    u_ex = self._extra_rng.random() if (p_t0 > 0.0 or p_t1 > 0.0) else 1.0
                    if u_ex < p_t0:
                        ids_1d, cats_1d, elig_1d = self.extra_pool.sample_bin(0, T, self.bos_id, self.eos_id)
                    elif u_ex < p_t0 + p_t1:
                        ids_1d, cats_1d, elig_1d = self.extra_pool.sample_bin(1, T, self.bos_id, self.eos_id)
                    else:
                        b_idx = int(self._perm[base + j])
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id
                        )
                        self.prim_bins_drawn += 1
                        used_prim = True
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
                if used_prim or (p_t0 == 0.0 and p_t1 == 0.0):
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
    wsd_decay: float = 0.78,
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
    W_bf16 = mdl.lm_head.weight.to(torch.bfloat16 if device.type == "cuda" else torch.float32)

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
        logits_arg = F.linear(h_arg, W_bf16).float()
        tot_nll += float(F.cross_entropy(logits_arg, tgt_t, reduction="sum").item())
        tot_bytes += int(pb_lens[tgt_np].sum())

    t_vec = torch.tensor([tot_nll, float(tot_bytes)], dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
    b_all = float(t_vec[1].item())
    return float(t_vec[0].item()) / (b_all * math.log(2.0)) if b_all > 0 else 99.0



@torch.no_grad()
def eval_tau_grid(
    mdl: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    doc_ids_eval,
    taus,
    fixed_N_loc: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    max_windows: int = 2,
):
    """Constant-`fixed_N_loc` unseen-repo `1/tau` `lm_head` calibration (`0` Dynamo recompiles, bit-exact BF16 quantization)."""
    n_t = len(taus)
    if not doc_ids_eval or n_t == 0:
        return [0.0] * n_t
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
    T_w = int(mdl.c["seq_len"])
    eval_len = max(T_w, int(fixed_N_loc))
    stride = max(1, T_w // 2)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)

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
    tot_nlls = np.zeros(n_t, dtype=np.float64)
    tot_bytes = 0
    W_fp32 = mdl.lm_head.weight.detach().float()
    use_bf16 = device.type == "cuda"
    W_scaled = [
        (W_fp32 * (1.0 / float(tau))).to(torch.bfloat16) if use_bf16 else (W_fp32 * (1.0 / float(tau)))
        for tau in taus
    ]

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
        if not use_bf16:
            h_arg = h_arg.float()
        for t_i, W_t in enumerate(W_scaled):
            logits_t = F.linear(h_arg, W_t).float()
            tot_nlls[t_i] += float(F.cross_entropy(logits_t, tgt_t, reduction="sum").item())
        tot_bytes += int(pb_lens[tgt_np].sum())

    vec = np.empty(n_t + 1, dtype=np.float64)
    vec[:n_t] = tot_nlls
    vec[n_t] = float(tot_bytes)
    t_vec = torch.from_numpy(vec).to(device=device, dtype=torch.float64)
    if use_ddp and world > 1:
        dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
    b_all = float(t_vec[n_t].item())
    if b_all <= 0.0:
        return [99.0] * n_t
    denom = b_all * math.log(2.0)
    return [float(t_vec[i].item()) / denom for i in range(n_t)]

def _build_inkling_cfg(args, vocab_size: int, bos_id: int, eos_id: int, seq_len: int) -> dict:
    hd = int(args.head_dim)
    d_rel = int(args.d_rel)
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
        qk_l2_clip_threshold=round(2.0 * math.sqrt(hd), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(d_rel), 6),
        sconv_kernel_size=int(args.sconv_kernel),
        loop_num_passes=int(args.loop_passes),
        loop_start=int(args.loop_start),
        loop_end=int(args.loop_end),
        n_layers_per_attn_res_block=int(args.attn_res_block),
        loop_gate_rank=int(args.loop_gate_rank),
        checkpoint_loop=bool(args.checkpoint_loop),
        split_checkpoint_loop=bool(args.split_checkpoint_loop),
        emb_drop=float(args.emb_drop),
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
    loss_pf = CK.FusedDenseBF16CE.apply(
        h_pf, W_pf, tgt_pf, w_pf, am_pf, w_sum_pf, None, 1.0, ce_ws_pf, None, None, None, None, 0.0, True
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
            f"[preflight] peak N_loc={N_loc} (B_loc={B_loc}xT={T_final}, split_ckpt={int(bool(args.split_checkpoint_loop))}) "
            f"fwd+bwd OK in {dt:.2f}s | peak_alloc={peak_gb:.2f}GiB reserved={res_gb:.2f}GiB",
            flush=True,
        )
    return peak_gb, res_gb



def _run_main():
    t_wall0 = time.perf_counter()
    args = parse()
    use_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if use_ddp:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            backend = "nccl"
            dist.init_process_group(backend=backend, timeout=timedelta(seconds=180), device_id=device)
        else:
            device = torch.device("cpu")
            backend = "gloo"
            dist.init_process_group(backend=backend, timeout=timedelta(seconds=180))
        rank = dist.get_rank()
        world = dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    retok_tmp_dir = None
    extra_dir = None
    extra_proc = None
    loader = None
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        smoke_mode = 0 < args.max_steps <= 16
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            T2 = T_final
            B2 = B_final
            if int(args.stage3_double_batch) > 0:
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, float(args.stage2_end)),
                    (T_final, B_final * 2, 2.0),
                ]
            else:
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, 2.0),
                ]
        else:
            stages = [(T_final, B_final, 2.0)]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), int(args.target_vocab))] = None
        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        # 0. Peak-shape GPU preflight + Inductor/Triton kernel pre-compilation BEFORE CPU BPE/retok setup
        if device.type == "cuda" and args.preflight and not smoke_mode:
            try:
                pf_oom = 0
                pf_peak = 0.0
                try:
                    pf_peak, _ = run_peak_gpu_preflight(args, max_local_toks, T_final, device, rank, world, use_ddp)
                except torch.cuda.OutOfMemoryError:
                    traceback.print_exc()
                    pf_oom = 1
                if use_ddp:
                    oom_t = torch.tensor([float(pf_oom), float(pf_peak)], device=device, dtype=torch.float32)
                    dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                    pf_oom = int(oom_t[0].item() > 0.5)
                    pf_peak = float(oom_t[1].item())
                if (pf_oom or pf_peak > 68.0) and int(args.split_checkpoint_loop) > 0:
                    torch.cuda.empty_cache()
                    args.split_checkpoint_loop = 0
                    if rank == 0:
                        print(
                            f"[warn] split_checkpoint_loop fallback -> 0 (oom={pf_oom}, peak_alloc={pf_peak:.2f}GiB); "
                            f"preserving exact stages={stages}",
                            flush=True,
                        )
                    pf_oom = 0
                    try:
                        run_peak_gpu_preflight(args, max_local_toks, T_final, device, rank, world, use_ddp)
                    except torch.cuda.OutOfMemoryError:
                        if len(stages) != 3:
                            raise
                        traceback.print_exc()
                        pf_oom = 1
                    if use_ddp:
                        oom_t = torch.tensor([pf_oom], device=device, dtype=torch.int32)
                        dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                        pf_oom = int(oom_t.item())
                elif pf_oom and len(stages) != 3:
                    raise RuntimeError("GPU preflight OOM on single-stage schedule")
                if pf_oom:   # retried outside the except block, so the failed attempt's tensors are freed first
                    torch.cuda.empty_cache()
                    stages = [stages[0], stages[1], (T2, B2, 2.0)]
                    max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)
                    if rank == 0:
                        print(f"[warn] S3 OOM at 2x batch; stages -> {stages}", flush=True)
                    run_peak_gpu_preflight(args, max_local_toks, T_final, device, rank, world, use_ddp)
                    if use_ddp:
                        dist.barrier()
            except Exception as pf_exc:
                if args.compile and "Compiler" in repr(pf_exc):
                    if rank == 0:
                        print(f"[warn] Inductor C++ compiler unavailable ({pf_exc}); falling back to eager+Triton", flush=True)
                    M._SLIDE_PRE = M._sliding_attn_pre
                    M._FULL_PRE = M._full_attn_pre
                    M._ATTN_POST = M._attn_out_and_sconv
                    M._MLP_POST = M._mlp_and_sconv
                    M._MSG_GATE = M._msg_gate_fn
                    OZ._muon_shard_c_row = OZ._muon_shard_step_row
                    OZ._muon_shard_c_col = OZ._muon_shard_step_col
                    OZ._adamh_sh1_c = OZ._adamh_sharded_part1
                    OZ._adamh_sh2_c = OZ._adamh_sharded_part2
                    args.compile = 0
                    run_peak_gpu_preflight(args, max_local_toks, T_final, device, rank, world, use_ddp)
                else:
                    raise

        train_dir = args.data if os.path.isfile(os.path.join(args.data, "tokens.bin")) else os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(
            os.path.join(args.data, "tokenizer", "tokenizer.json"),
            os.path.join(args.data, "tokenizer.json"),
            os.path.join(os.path.dirname(os.path.abspath(train_dir)), "tokenizer", "tokenizer.json"),
        )
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)

        # 1. Start async streaming metadata scan on rank 0 BEFORE BPE fit + parallel retok
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

        # 2. Fit IsoHomoCopyTikTok BPE (`V=32,768`) strictly on `--data/train`
        t_tok0 = time.perf_counter()
        tok_fit_err = None
        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
                tok_out_tmp = os.path.join(args.out, "custom_tok.json")
                ctok = fit_copy_tokenizer(
                    src_toks, src_offs, src_dec,
                    target_vocab=args.target_vocab,
                    fit_docs=args.tok_fit_docs,
                    seed=args.seed,
                    slice_toks=args.tok_fit_slice_toks,
                    max_mb=args.tok_fit_max_mb,
                    tc_frac=args.tok_fit_tc_frac,
                    use_system_macros=bool(args.use_system_macros),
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
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = ToolArgsTokenTagger(ctok, mask_empty_args=bool(args.mask_empty_args))
        cats_mmap, pretag_s = pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join overlapped metadata scan + Within-Repo PPS + Unseen-Repo Holdout Split
        if rank == 0:
            try:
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
                k_hold = int(args.holdout_docs) if int(args.holdout_docs) > 0 else 0
                if smoke_mode and k_hold > 0:
                    k_hold = min(10, max(4, len(offs) // 12))
                holdout_docs = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len)
                holdout_set = set(holdout_docs)
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, meta, prompt_hashes, holdout_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                )
                fit_doc_ids = list(holdout_docs[0::2])
                val_doc_ids = list(holdout_docs[1::2])
                if not val_doc_ids and fit_doc_ids:
                    val_doc_ids = list(fit_doc_ids)

                def _canon_rk(s: str) -> str:
                    s = (s or "").strip().strip("/").lower()
                    if s.endswith(".git"):
                        s = s[:-4]
                    return s.replace("/", "__") if "/" in s else s

                res_arr_meta = meta[0] if (meta is not None and len(meta) >= 1) else None
                hr_set = set()
                if meta is not None and len(meta) >= 2 and meta[1] is not None:
                    repos_list = meta[1]
                    for d_i in holdout_docs:
                        if 0 <= int(d_i) < len(repos_list):
                            rk_s = _canon_rk(repos_list[int(d_i)])
                            if rk_s:
                                hr_set.add(rk_s)
                if not hr_set:
                    for d_i in holdout_docs:
                        src_i = int(doc_indices[int(d_i)])
                        rk_s = _canon_rk(_extract_exact_repo_key_marin(src_toks, src_offs, src_dec, src_i))
                        if rk_s:
                            hr_set.add(rk_s)
                hold_repo_keys = sorted(hr_set)

                r2_repo_keys = []
                if bool(args.extra_r01_gate) and float(args.extra_r2_keep) < 1.0:
                    rk_counts = collections.Counter()
                    if meta is not None and len(meta) >= 2 and meta[1] is not None:
                        repos_list = meta[1]
                        for d_i in range(len(offs)):
                            if d_i in holdout_set:
                                continue
                            if res_arr_meta is not None and int(res_arr_meta[d_i]) == 0:
                                continue
                            rk_s = _canon_rk(repos_list[d_i])
                            if rk_s:
                                rk_counts[rk_s] += 1
                    else:
                        for d_i in range(len(offs)):
                            if d_i in holdout_set:
                                continue
                            if res_arr_meta is not None and int(res_arr_meta[d_i]) == 0:
                                continue
                            src_i = int(doc_indices[d_i])
                            rk_s = _canon_rk(_extract_exact_repo_key_marin(src_toks, src_offs, src_dec, src_i))
                            if rk_s:
                                rk_counts[rk_s] += 1
                    min_r2 = 1 if res_arr_meta is not None else 2
                    r2_repo_keys = sorted(rk for rk, c in rk_counts.items() if c >= min_r2)

                plan_pkg = (
                    sess_hashes, shard_of, n_prompts, eff_shards,
                    holdout_docs, fit_doc_ids, val_doc_ids, p_inc, repo_ids, sel_stats, meta_s, meta_err,
                    hold_repo_keys, r2_repo_keys,
                )
            except BaseException as exc:
                traceback.print_exc()
                n_d = len(offs)
                sess_hashes = np.arange(1, n_d + 1, dtype=np.int64)
                shard_of = np.zeros(n_d, dtype=np.int32)
                holdout_docs = []
                fit_doc_ids = []
                val_doc_ids = []
                p_inc = np.ones(n_d, dtype=np.float64)
                repo_ids = np.zeros(n_d, dtype=np.int64)
                plan_pkg = (
                    sess_hashes, shard_of, 1, 1,
                    holdout_docs, fit_doc_ids, val_doc_ids, p_inc, repo_ids,
                    {"fallback": True}, 0.0, f"plan_fallback:{exc!r}", [], [],
                )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            sess_hashes, shard_of, n_prompts, eff_shards,
            holdout_docs, fit_doc_ids, val_doc_ids, p_inc, repo_ids, sel_stats, meta_s, meta_err,
            hold_repo_keys, r2_repo_keys,
        ) = plan_pkg
        holdout_set = set(holdout_docs)

        # 5. Build logical 24-visit attention-area cost model (`5:1` sliding-1024 : full-32K) + StageLoader cache
        mcfg = _build_inkling_cfg(args, ctok.vocab_size, ctok.bos_id, ctok.eos_id, T_final)
        logical_windows = []
        sw = int(mcfg["sliding_window_size"])
        ls_i, le_i, n_lp = int(mcfg["loop_start"]), int(mcfg["loop_end"]), int(mcfg["loop_num_passes"])
        for l_i in range(ls_i):
            logical_windows.append(-1 if ((l_i + 1) % 6 == 0) else sw)
        for _ in range(n_lp):
            for l_i in range(ls_i, le_i):
                logical_windows.append(-1 if ((l_i + 1) % 6 == 0) else sw)
        for l_i in range(le_i, int(mcfg["layers"])):
            logical_windows.append(-1 if ((l_i + 1) % 6 == 0) else sw)

        resampler = GoldenEpochResampler(
            p_inc, repo_ids, holdout_set, seed=args.seed + 777
        )

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=logical_windows,
                golden_part_tile=bool(args.golden_part_tile),
            )

        epoch_cache = {}
        for (T_s, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        # 6. Shared 10-Category LUTs (`0..8` + `9:empty_args=0.0`) + Model + ZeRO-1 `ShardedInklingMuonH` + `ToolCallMTPAdapter`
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
        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, True, True, True, False],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, int(args.hidden), device) if args.smem_ce else False

        opt = OZ.ShardedInklingMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            emb_wd=float(args.emb_wd),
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
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=int(args.hidden), device=device, world=world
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
            if args.head_drop > 0.0 and model.training:
                h = F.dropout(h, p=float(args.head_drop), training=True)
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
                emb_det = model.embed.weight.detach().to(h.dtype)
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
            return loss_main, st

        # 7. Unclocked warmup across distinct `N_loc` shapes BEFORE `clock.init()`
        # 7a. Start GPFS-backed `extra_worker.py` background streamer BEFORE GPU warmup (overlaps warmup!)
        extra_seen_files = set()
        extra_stop_file = ""
        extra_pool = ExtraShardPool(
            mode=str(args.extra_mode),
            rank=rank,
            world=world,
            seed=args.seed + 4242,
            body_p=float(args.extra_body_p),
            t0_share=float(args.extra_t0_share),
            anneal_start=float(args.extra_anneal_start),
            zero_frac=float(args.extra_zero_frac),
            ctx_warmup=int(args.extra_ctx_warmup),
        )
        if str(args.extra_mode) != "off" and float(args.extra_body_p) > 0.0:
            extra_meta_box = [None, None, None]
            if rank == 0:
                try:
                    os.makedirs(args.out, exist_ok=True)
                    tok_json_path = os.path.join(args.out, "custom_tok.json")
                    ctok.save(tok_json_path)
                    extra_dir = tempfile.mkdtemp(prefix="nanotb_extra_", dir=tempfile.gettempdir())
                    extra_stop_file = os.path.join(extra_dir, ".stop")
                    hold_repos_file = ""
                    if hold_repo_keys:
                        hold_repos_file = os.path.join(extra_dir, "hold_repos.txt")
                        with open(hold_repos_file, "w", encoding="utf-8") as fh:
                            fh.write("\n".join(hold_repo_keys) + "\n")
                    r2_repos_file = ""
                    if r2_repo_keys and float(args.extra_r2_keep) < 1.0:
                        r2_repos_file = os.path.join(extra_dir, "r2_repos.txt")
                        with open(r2_repos_file, "w", encoding="utf-8") as fh:
                            fh.write("\n".join(r2_repo_keys) + "\n")
                    extra_proc = start_extra_worker(
                        args,
                        tok_json=tok_json_path,
                        extra_dir=extra_dir,
                        stop_file=extra_stop_file,
                        train_dir=train_dir,
                        hold_repos_file=hold_repos_file,
                        r2_repos_file=r2_repos_file,
                    )
                    extra_meta_box = [extra_dir, extra_stop_file, None]
                except BaseException as exc:
                    traceback.print_exc()
                    extra_meta_box = [None, "", f"{type(exc).__name__}: {exc}"]
            if use_ddp:
                dist.broadcast_object_list(extra_meta_box, src=0)
            extra_dir, extra_stop_file, extra_err = extra_meta_box[0], extra_meta_box[1] or "", extra_meta_box[2]
            if extra_err is not None and rank == 0:
                print(f"[warn] extra_worker launch fallback to primary-only: {extra_err}", flush=True)

        # 7b. Unclocked warmup across distinct `N_loc` shapes BEFORE `clock.init()`
        init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        seen_nloc = set()
        for s_i, (T_s, B_s, _) in enumerate(stages):
            nloc_s = (B_s // world) * T_s
            if device.type != "cuda" and s_i > 0:
                break
            if nloc_s in seen_nloc:
                continue
            seen_nloc.add(nloc_s)
            warm_loader = StageLoader(
                toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            )
            b_warm = warm_loader.next(device)
            run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=0.05)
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

        if extra_dir:
            poll_extra_shards_ddp(extra_dir, extra_seen_files, extra_pool, rank, use_ddp)
            extra_pool.set_t_frac(0.0)

        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac = stages[0]
        base_bt = float(max(1, cur_T * cur_B))
        cur_batch_mult = 1.0
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0, extra_pool=extra_pool,
        )
        first_batch = loader.next(device)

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
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s Inkling2Mini "
                f"L={args.layers}->{args.layers + (args.loop_passes - 1) * (args.loop_end - args.loop_start)}v D={args.hidden} I={args.mlp_dim} H={args.heads}/{args.kv_heads}x{args.head_dim} "
                f"params={n_params/1e6:.2f}M(non_emb={n_non_emb/1e6:.2f}M,+mtp={n_mtp_p/1e6:.2f}M) "
                f"muon_buckets={[(k, len(v)) for k, v in opt.groups.items()]} "
                f"drop=(emb={args.emb_drop},head={args.head_drop}) emb_wd={args.emb_wd} lr_mult={args.lr_mult} "
                f"swa_k={args.swa_k} train_budget={m_budget_s:.1f}s smem_ce={smem_ok} stages={stages}",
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
        stage_start_s = 0.0
        total_tokens = 0
        stage_log = []
        step_curve = []
        elapsed_s = 0.0
        avg_dt = 0.18
        last_sync_step = 0
        last_sync_tot = 0.0

        swa_k = max(0, int(args.swa_k))
        swa_milestones = (
            [float(args.swa_start) + (0.985 - float(args.swa_start)) * (i / max(1, swa_k - 1)) for i in range(swa_k)]
            if swa_k >= 2
            else ([float(args.swa_start)] if swa_k == 1 else [])
        )
        swa_next_i = 0
        swa_acc = None
        swa_n = 0

        pema_gammas = [float(x.strip()) for x in str(args.pema_gammas).split(",") if x.strip()]
        pema_n_snaps = max(0, int(args.pema_n)) if pema_gammas else 0
        pema_milestones = (
            [float(args.pema_start) + (0.992 - float(args.pema_start)) * (i / max(1, pema_n_snaps - 1)) for i in range(pema_n_snaps)]
            if pema_n_snaps >= 2
            else ([float(args.pema_start)] if pema_n_snaps == 1 else [])
        )
        pema_next_i = 0
        pema_accs = [None for _ in pema_gammas]
        pema_wsums = [0.0 for _ in pema_gammas]
        pema_prev_f = max(0.0, float(args.pema_origin))
        pema_snaps_taken = 0
        extra_stopped = False

        max_w_ev_init = 1 if smoke_mode else 2
        fit_eval_docs = (
            _filter_docs_with_args(
                fit_doc_ids, cats_mmap, offs, T_final, max(1, T_final // 2), max_windows=max_w_ev_init
            )[: (4 if smoke_mode else 24)]
            if fit_doc_ids else []
        )
        if not fit_eval_docs and fit_doc_ids:
            fit_eval_docs = list(fit_doc_ids[: min(8, len(fit_doc_ids))])
        val_curve_docs = (
            _filter_docs_with_args(
                val_doc_ids, cats_mmap, offs, T_final, max(1, T_final // 2), max_windows=max_w_ev_init
            )[: (4 if smoke_mode else 24)]
            if val_doc_ids else []
        )
        if not val_curve_docs and val_doc_ids:
            val_curve_docs = list(val_doc_ids[: min(8, len(val_doc_ids))])
        if not fit_eval_docs:
            fit_eval_docs = list(val_curve_docs)
        curve_milestones = [0.25, 0.50, 0.75] if (not smoke_mode and bool(val_curve_docs)) else []
        curve_next_i = 0
        val_curve = []

        def _restore_bf16_act_weights():
            if opt._param_copy_dsts:
                torch._foreach_copy_(opt._param_copy_dsts, opt._param_copy_srcs)
            opt.head.data.copy_(opt.head_act)

        # 9. Timed training loop
        while True:
            step += 1
            stage_steps += 1
            total_tokens += cur_B * cur_T
            batch_cur = first_batch if step == 1 else loader.next(device)
            if step == 1:
                first_batch = None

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

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 20 else None
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
            )

            go = clock.stop()

            if extra_dir and not extra_stopped:
                if t_frac_sched >= float(args.extra_zero_frac):
                    extra_pool.set_t_frac(t_frac_sched)
                    if rank == 0 and extra_stop_file:
                        try:
                            with open(extra_stop_file, "w", encoding="utf-8") as fs:
                                fs.write("stop\n")
                        except OSError:
                            pass
                    extra_stopped = True
                elif step <= 6 or step % 16 == 0:
                    poll_extra_shards_ddp(extra_dir, extra_seen_files, extra_pool, rank, use_ddp)
                    extra_pool.set_t_frac(t_frac_sched)
                else:
                    extra_pool.set_t_frac(t_frac_sched)

            next_swa_frac = swa_milestones[swa_next_i] if swa_next_i < len(swa_milestones) else 2.0
            next_pema_frac = pema_milestones[pema_next_i] if pema_next_i < len(pema_milestones) else 2.0
            next_curve_frac = curve_milestones[curve_next_i] if curve_next_i < len(curve_milestones) else 2.0
            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (not go)
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (swa_next_i < len(swa_milestones) and t_frac_sched >= next_swa_frac - 0.015)
                or (pema_next_i < len(pema_milestones) and t_frac_sched >= next_pema_frac - 0.015)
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
                    # sr-69: in speedrun mode clock.stop() has no budget, so step mode needs its own wall stop before
                    # the judge's 9000 s kill. Rank 0 decides and all ranks follow, so they break on the same step.
                    if rank == 0:
                        wall_t[0] = time.perf_counter() - t_wall0
                    if use_ddp:
                        dist.broadcast(wall_t, src=0)
                    cap_hit = float(wall_t.item()) >= args.step_wall_cap
                    if cap_hit and rank == 0:
                        print(f"[warn] step_wall_cap {args.step_wall_cap:.0f}s hit at step {step}/{args.max_steps}", flush=True)

                t_sync_frac = step_clock_frac(step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
                need_swa = swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]
                need_pema = pema_next_i < len(pema_milestones) and t_sync_frac >= pema_milestones[pema_next_i]
                if need_swa or need_pema:
                    opt.sync_fp32_to_model()
                    if rank == 0:
                        snap_cpu = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                        if need_swa:
                            if swa_acc is None:
                                swa_acc = {k: v.clone() for k, v in snap_cpu.items()}
                            else:
                                for k, v in snap_cpu.items():
                                    swa_acc[k].add_(v)
                        if need_pema:
                            f_origin = float(args.pema_origin)
                            u_prev = max(0.0, pema_prev_f - f_origin)
                            u_cur = max(u_prev + 1e-5, float(t_sync_frac) - f_origin)
                            for g_i, gm in enumerate(pema_gammas):
                                w_g = max(1e-8, (u_cur ** (gm + 1.0)) - (u_prev ** (gm + 1.0)))
                                if pema_accs[g_i] is None:
                                    pema_accs[g_i] = {k: v * w_g for k, v in snap_cpu.items()}
                                else:
                                    for k, v in snap_cpu.items():
                                        pema_accs[g_i][k].add_(v, alpha=w_g)
                                pema_wsums[g_i] += w_g
                            pema_prev_f = max(pema_prev_f, float(t_sync_frac))
                        del snap_cpu
                    _restore_bf16_act_weights()
                    if need_swa:
                        swa_n += 1
                        while swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]:
                            swa_next_i += 1
                    if need_pema:
                        pema_snaps_taken += 1
                        while pema_next_i < len(pema_milestones) and t_sync_frac >= pema_milestones[pema_next_i]:
                            pema_next_i += 1

                if curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i] and val_curve_docs:
                    t_ev0 = time.perf_counter()
                    opt.sync_fp32_to_model()
                    model.eval()
                    vbpb_c = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, val_curve_docs,
                        fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                        max_windows=2,
                    )
                    model.train()
                    _restore_bf16_act_weights()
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
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                step_curve.append({
                    "step": int(step),
                    "tokens_b": round(total_tokens / 1e9, 4),
                    "clock_s": round(tot_r0, 2),
                    "loss": round(float(loss.item()), 5),
                    "args_nll": round(args_nll, 5),
                })
                ex_p0, ex_p1 = extra_pool.current_probs()
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}Kx{cur_B}) "
                    f"toks={total_tokens/1e9:.3f}B t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} ex=({ex_p0:.2f},{ex_p1:.2f}) "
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
                    "steps": stage_steps,
                    "end_s": round(elapsed_s, 2),
                    "step_s": round(stg_dt / max(1, stage_steps), 5),
                    "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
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
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next, extra_pool=extra_pool,
                    )
                    if rank == 0:
                        print(
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                            f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                            flush=True,
                        )

        # 10. Cleanly stop background loader + gather exact FP32 master weights
        loader.stop()
        loader = None
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train_done = max(0.0, float(clock.total()) - member_clock0) if rank == 0 else elapsed_s

        del ce_ws
        if mtp_ws is not None:
            del mtp_ws
        model.eval()
        opt.sync_fp32_to_model()
        del opt
        if mtp_mod is not None:
            del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Stop extra_worker subprocess cleanly before post-eval
        if rank == 0 and extra_stop_file:
            try:
                with open(extra_stop_file, "w", encoding="utf-8") as fs:
                    fs.write("stop\n")
            except OSError:
                pass
        if extra_proc is not None:
            try:
                extra_proc.wait(timeout=3.0)
            except Exception:
                try:
                    extra_proc.terminate()
                    extra_proc.wait(timeout=2.0)
                except Exception:
                    pass
            extra_proc = None
        extra_summary = extra_pool.summary()

        # 11. Auto-gated `{raw_final, norm_swa, sphere_pema_g*}` selection on `fit_eval_docs` + disjoint `1/tau*` on `val_curve_docs`
        swa_info = {"enabled": False, "winner": "raw_final", "n_snaps": int(swa_n), "pema_snaps": int(pema_snaps_taken)}
        temp_info = {"enabled": False, "best_tau": 1.0}
        if fit_eval_docs or val_curve_docs:
            eval_sel_docs = fit_eval_docs if fit_eval_docs else val_curve_docs
            eval_cal_docs = val_curve_docs if val_curve_docs else eval_sel_docs
            max_w_ev = 1 if smoke_mode else 2
            bpb_final = eval_static_val_bpb(
                model, ctok, toks, cats_mmap, offs, eval_sel_docs,
                fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                max_windows=max_w_ev,
            )
            best_bpb = bpb_final
            winner = "raw_final"
            cand_scores = {"raw_final": round(bpb_final, 6)}

            cand_names = []
            cand_sds = {}
            if swa_n >= 1 or pema_snaps_taken >= 1:
                if rank == 0:
                    try:
                        raw_final_cpu = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                        cand_sds["raw_final"] = raw_final_cpu
                        if swa_n >= 1 and swa_acc is not None:
                            for k, v in raw_final_cpu.items():
                                swa_acc[k].add_(v)
                            plain_swa_cpu = {k: (v / float(swa_n + 1)) for k, v in swa_acc.items()}
                            cand_sds["norm_swa"] = _build_norm_swa_state_dict(plain_swa_cpu, raw_final_cpu)
                            cand_names.append("norm_swa")
                            del plain_swa_cpu
                        if pema_snaps_taken >= 1:
                            f_origin = float(args.pema_origin)
                            u_prev = max(0.0, pema_prev_f - f_origin)
                            u_end = max(u_prev + 1e-5, 1.0 - f_origin)
                            for g_i, gm in enumerate(pema_gammas):
                                if pema_accs[g_i] is None:
                                    continue
                                w_g = max(1e-8, (u_end ** (gm + 1.0)) - (u_prev ** (gm + 1.0)))
                                w_tot_g = pema_wsums[g_i] + w_g
                                avg_g = {k: (pema_accs[g_i][k] + raw_final_cpu[k] * w_g) / float(w_tot_g) for k in raw_final_cpu}
                                cname = f"sphere_pema_g{gm:.2f}"
                                cand_sds[cname] = _build_norm_swa_state_dict(avg_g, raw_final_cpu)
                                cand_names.append(cname)
                                del avg_g
                    except BaseException:
                        traceback.print_exc()
                        cand_names = []
                names_box = [cand_names]
                if use_ddp and world > 1:
                    dist.broadcast_object_list(names_box, src=0)
                cand_names = names_box[0] if isinstance(names_box[0], list) else []

            if cand_names:
                tgt_dtypes = {k: v.dtype for k, v in model.state_dict().items()}
                for cname in cand_names:
                    load_ok = [True]
                    if rank == 0:
                        try:
                            sd_c = cand_sds[cname]
                            model.load_state_dict({k: v.to(device=device, dtype=tgt_dtypes[k]) for k, v in sd_c.items()})
                        except BaseException:
                            traceback.print_exc()
                            load_ok = [False]
                    if use_ddp and world > 1:
                        dist.broadcast_object_list(load_ok, src=0)
                    if not load_ok[0]:
                        continue
                    if use_ddp and world > 1:
                        for p in model.parameters():
                            dist.broadcast(p.data, src=0)
                    bpb_c = eval_static_val_bpb(
                        model, ctok, toks, cats_mmap, offs, eval_sel_docs,
                        fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                        max_windows=max_w_ev,
                    )
                    cand_scores[cname] = round(bpb_c, 6)
                    if bpb_c < best_bpb - 5e-5:
                        best_bpb = bpb_c
                        winner = cname

                if rank == 0:
                    try:
                        chosen_sd = cand_sds.get(winner, cand_sds["raw_final"])
                        model.load_state_dict({k: v.to(device=device, dtype=tgt_dtypes[k]) for k, v in chosen_sd.items()})
                    except BaseException:
                        traceback.print_exc()
                        winner, best_bpb = "raw_final", bpb_final
                w_obj = [winner, float(best_bpb)]
                if use_ddp and world > 1:
                    dist.broadcast_object_list(w_obj, src=0)
                    for p in model.parameters():
                        dist.broadcast(p.data, src=0)
                winner, best_bpb = w_obj[0], float(w_obj[1])
                swa_info = {
                    "enabled": winner != "raw_final",
                    "winner": winner,
                    "n_snaps": int(swa_n + 1) if swa_n >= 1 else 0,
                    "pema_snaps": int(pema_snaps_taken + 1) if pema_snaps_taken >= 1 else 0,
                    "scores": cand_scores,
                    "gain": round(bpb_final - best_bpb, 6),
                }
                if rank == 0:
                    print(f"[post_avg] scores={cand_scores} -> winner={winner} (gain={bpb_final - best_bpb:+.5f})", flush=True)
                del cand_sds
            swa_acc = None
            pema_accs = None

            # Disjoint unseen-repo `1/tau*` `lm_head` temperature calibration (folded into static `lm_head.weight`)
            if bool(args.temp_cal) and eval_cal_docs:
                taus = [round(0.88 + 0.01 * i, 4) for i in range(33)]
                tau_bpbs = eval_tau_grid(
                    model, ctok, toks, cats_mmap, offs, eval_cal_docs, taus,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev,
                )
                idx_1 = taus.index(1.0)
                bpb_tau1 = tau_bpbs[idx_1]
                best_t_idx = int(np.argmin(np.asarray(tau_bpbs, dtype=np.float64)))
                best_tau = float(taus[best_t_idx])
                best_tau_bpb = float(tau_bpbs[best_t_idx])
                tau_gain = bpb_tau1 - best_tau_bpb
                if tau_gain >= 1e-5 and abs(best_tau - 1.0) > 1e-6:
                    model.lm_head.weight.data.mul_(1.0 / best_tau)
                    applied_tau = best_tau
                else:
                    applied_tau = 1.0
                    best_tau_bpb = bpb_tau1
                temp_info = {
                    "enabled": applied_tau != 1.0,
                    "best_tau": round(applied_tau, 4),
                    "bpb_tau1": round(bpb_tau1, 6),
                    "bpb_best": round(best_tau_bpb, 6),
                    "gain": round(bpb_tau1 - best_tau_bpb, 6),
                }
                best_bpb = best_tau_bpb
                if rank == 0:
                    print(
                        f"[temp_cal] tau=1.0:{bpb_tau1:.5f} -> tau*={applied_tau:.2f}:{best_tau_bpb:.5f} "
                        f"(gain={bpb_tau1 - best_tau_bpb:+.5f})",
                        flush=True,
                    )

            val_curve.append({
                "frac": 1.0,
                "step": int(step),
                "tokens_b": round(total_tokens / 1e9, 4),
                "clock_s": round(t_train_done, 1),
                "val_bpb": round(best_bpb, 6),
                "winner": winner,
                "tau": temp_info.get("best_tau", 1.0),
            })

        # 12. KNOWN_FAILURES.md #2: Barrier + destroy_process_group BEFORE rank-0 checkpoint save & tmpfs cleanup!
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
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
                    "extra": extra_summary,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                    "stages": stage_log,
                    "swa": swa_info,
                    "temp_cal": temp_info,
                    "val_curve": val_curve,
                    "step_curve": step_curve,
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] Inkling2Mini steps={step} total_toks={total_tokens/1e9:.3f}B "
                f"clock={t_train_done:.1f}s wall={time.perf_counter()-t_wall0:.1f}s "
                f"swa={swa_info} temp={temp_info} extra={extra_summary}",
                flush=True,
            )
    finally:
        if loader is not None:
            loader.stop()
        if extra_proc is not None:
            try:
                extra_proc.terminate()
                extra_proc.wait(timeout=2.0)
            except Exception:
                pass
        if rank == 0 and extra_dir and os.path.isdir(extra_dir):
            shutil.rmtree(extra_dir, ignore_errors=True)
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


