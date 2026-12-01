"""Heterogeneous 2-Member DeltaPKM-CopyFormer Ensemble (`916.9M` total = `439.2M` `Deep-16` + `477.7M` `Wide-12`,
`678.2M` active + `238.7M` zero-FLOP Contextual PKM) + `PAT_TRUE_SYM` `CopyTikTok` (`V=32,768`)
+ Full-Context Role-Weighted Synthesis-Specialist CE + Annealed MLP Dropout + Decoupled PKM/Embed WD + Tail SWA
+ Zero-Stale-KV `Last-SwiGLU + 3TS` `DynEval` + 2-Head 7-Gram 4-Channel `SessionPointer` + `<eos>`-Safe `RenderCopy`
(`sr-19/exp02`, default 2.5h `9,000s` slot).
"""
import os

# Per-rank isolated /tmp JIT caches BEFORE `import torch` / `triton` to avoid GPFS lock races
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
    ap.add_argument("--arch_preset", type=str, default="prod", choices=["prod", "smoke", "custom"])
    ap.add_argument("--ensemble_members", type=int, default=2)
    ap.add_argument("--m0_frac", type=float, default=0.52)
    ap.add_argument("--preflight_peak", type=int, default=1)
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,8192,2048,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--pkm_k_sub", type=int, default=320)
    ap.add_argument("--pkm_d_v", type=int, default=256)
    ap.add_argument("--mlp_dropout", type=float, default=0.04)
    ap.add_argument("--pkm_wd", type=float, default=0.04)
    ap.add_argument("--embed_wd", type=float, default=0.03)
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
    # 3-Stage Constant-Token Progressive Context (`8192x32 -> 16384x16 -> 32768x8`) + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.14)
    ap.add_argument("--stage2_end", type=float, default=0.50)
    ap.add_argument("--warmup_steps", type=int, default=40)
    ap.add_argument("--wsd_decay", type=float, default=0.72)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.78)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.18)
    ap.add_argument("--dup_rel", type=float, default=0.24)
    ap.add_argument("--meta_timeout_s", type=float, default=110.0)
    # PAT_TRUE_SYM Repo-Stratified `4200 x 4K` + `12% <tool_call>` BPE tokenizer (`V=32,768`)
    ap.add_argument("--tok_pat", type=str, default="true_sym", choices=["true_sym", "iso_homo"])
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=4200)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=68.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.12)
    ap.add_argument("--retok_max_s", type=float, default=150.0)
    # Full-Context Role-Weighted Synthesis-Specialist CE (`resp_scale=0.0` fix: strong `<tool_response>` retention)
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.28)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_copy_src", type=float, default=0.50)
    ap.add_argument("--w_tc_shell", type=float, default=0.42)
    ap.add_argument("--w_reply", type=float, default=0.32)
    ap.add_argument("--w_think", type=float, default=0.22)
    ap.add_argument("--w_user", type=float, default=0.32)
    ap.add_argument("--w_sys", type=float, default=0.05)
    ap.add_argument("--w_tool", type=float, default=0.22)
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.45)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=32768)
    # Post-loop 4-Stage Unseen-Repo Calibration (`Last-SwiGLU+3TS DynEval` + `SessionPointer` + Ensemble + `RenderCopy`)
    ap.add_argument("--dyn_eval", type=int, default=1)
    ap.add_argument("--dyn_holdout_docs", type=int, default=32)
    ap.add_argument("--holdout_docs", type=int, default=64)
    ap.add_argument("--dyn_chunk", type=int, default=256)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--use_pointer", type=int, default=1)
    ap.add_argument("--pointer_iters", type=int, default=240)
    ap.add_argument("--use_render_bonus", type=int, default=1)
    ap.add_argument("--smoke_force_tta", type=int, default=0)
    ap.add_argument("--use_suffix_prior", type=int, default=1)
    ap.add_argument("--mask_think_loops", type=int, default=1)
    ap.add_argument("--tail_swa", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.88)
    ap.add_argument("--train_wall_limit", type=float, default=8260.0)
    ap.add_argument("--cal_reserve_s", type=float, default=260.0)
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


def mask_think_loops_inplace(ids_s: np.ndarray, cats_s: np.ndarray, k: int = 12, min_reps: int = 3):
    """Sets `cats_s` -> `9` (`0.0` loss weight) on degenerate `<think>` (`cat == 3`) exact `>= min_reps` repetition loops."""
    n = int(len(ids_s))
    if n < k * (min_reps + 1):
        return 0
    is_th = cats_s == 3
    if int(is_th.sum()) < k * (min_reps + 1):
        return 0
    ids64 = ids_s.astype(np.uint64, copy=False)
    P = np.uint64(1315423911)
    h = np.zeros(n - k + 1, dtype=np.uint64)
    for j in range(k):
        h = h * P + (ids64[j : n - k + 1 + j] + np.uint64(1))
    seen = {}
    drop = np.zeros(n, dtype=bool)
    th_win = is_th[: n - k + 1] & is_th[k - 1 :]
    idxs = np.flatnonzero(th_win)
    for i in idxs:
        hv = int(h[i])
        prev = seen.get(hv)
        if prev is not None:
            last_pos, cnt, period = prev
            gap = int(i) - last_pos
            if 0 < gap <= 96 and (period == 0 or abs(gap - period) <= 2):
                cnt += 1
                seen[hv] = (int(i), cnt, gap if period == 0 else period)
                if cnt >= min_reps:
                    drop[i : min(n, int(i) + max(k, gap))] = True
            elif gap > 96:
                seen[hv] = (int(i), 1, 0)
        else:
            seen[hv] = (int(i), 1, 0)
    drop &= is_th
    n_drop = int(drop.sum())
    if n_drop > 0:
        cats_s[drop] = np.uint8(9)
    return n_drop


def pretag_corpus_parallel(
    toks: np.ndarray,
    offs: np.ndarray,
    tagger: ToolArgsTokenTagger,
    eos_id: int,
    tmp_dir: str,
    rank: int,
    world: int,
    use_ddp: bool,
    mask_think_loops: bool = True,
):
    """Tags all sessions in `toks` ONCE across all `world` ranks in parallel, writing `merged_cats.u8`."""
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
                if mask_think_loops and len(ids_no_eos) >= 48:
                    mask_think_loops_inplace(ids_no_eos, c_arr[:len(ids_no_eos)])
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
    """Picks up to `k_holdout` singleton-repo (or singleton-prompt) sessions strictly from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < max(16, k_holdout * 4):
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


def assemble_and_tag_bin_fast(toks: np.ndarray, cats_mmap: np.ndarray, segs, T: int, bos_id: int, eos_id: int):
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` (`100%` bit-exact to `assemble_and_tag_bin`)."""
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
            self._thr.join(timeout=5.0)
            self._thr = None
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self._in_flight_slot = None
        self._slots = []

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


def compute_layer_windows(mcfg: dict) -> list:
    mixer_types = tuple(mcfg["mixer_types"])
    gau_windows = tuple(mcfg["gau_windows"])
    n_layers = int(mcfg["layers"])
    delta_c = int(mcfg.get("delta_chunk", 64))
    out = []
    g_cnt = 0
    for l_i in range(n_layers):
        if mixer_types[l_i] == "gau":
            w_raw = int(gau_windows[g_cnt % len(gau_windows)])
            g_cnt += 1
            out.append(-1 if (w_raw < 0 or l_i == n_layers - 1) else w_raw)
        else:
            out.append(delta_c)
    return out


def build_member_mcfg(member_idx: int, args, ctok: M.CopyTikTok, eot_id: int, T_final: int) -> dict:
    holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
    preset = str(args.arch_preset)
    common = dict(
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        eot_id=eot_id,
        seq_len=T_final,
        bos_align=False,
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
        mlp_dropout=float(args.mlp_dropout),
    )
    if preset == "prod":
        base = M.CONFIG_DEEP16 if member_idx == 0 else M.CONFIG_WIDE12
        return dict(base, **common)
    if preset == "smoke":
        if member_idx == 0:
            return dict(
                M.CONFIG,
                **common,
                layers=6,
                hidden=128,
                inter=320,
                heads=2,
                kv_heads=2,
                gate_groups=2,
                head_dim=64,
                rope_dim=32,
                pkm_k_sub=8,
                pkm_d_v=32,
                mixer_types=("gau", "delta", "gau", "gau", "delta", "gau"),
                gau_windows=(128, 256, 512, -1),
                mlp_layers=(1, 3, 5),
                pkm_layers=(2, 4),
            )
        return dict(
            M.CONFIG,
            **common,
            layers=4,
            hidden=256,
            inter=512,
            heads=4,
            kv_heads=4,
            gate_groups=2,
            head_dim=64,
            rope_dim=32,
            pkm_k_sub=8,
            pkm_d_v=64,
            mixer_types=("gau", "delta", "gau", "gau"),
            gau_windows=(128, 256, -1),
            mlp_layers=(1, 3),
            pkm_layers=(2,),
        )
    base_mt = list(M.CONFIG["mixer_types"])
    mixer_types = tuple(base_mt[i % len(base_mt)] for i in range(args.layers))
    if mixer_types and mixer_types[0] != "gau":
        mixer_types = ("gau",) + mixer_types[1:]
    gau_windows = tuple(M.CONFIG["gau_windows"])
    if args.layers == len(M.CONFIG["mixer_types"]):
        mlp_layers = tuple(M.CONFIG["mlp_layers"])
        pkm_layers = tuple(M.CONFIG["pkm_layers"])
    else:
        mlp_layers = tuple(i for i in range(args.layers) if i % 2 == 1 or i == args.layers - 1)
        pkm_layers = tuple(i for i in range(args.layers - 1) if i % 3 == 2)
    return dict(
        M.CONFIG,
        **common,
        layers=args.layers,
        hidden=args.hidden,
        inter=args.inter,
        heads=args.heads,
        kv_heads=args.kv_heads,
        gate_groups=args.gate_groups,
        head_dim=args.head_dim,
        rope_dim=args.rope_dim,
        pkm_k_sub=args.pkm_k_sub,
        pkm_d_v=args.pkm_d_v,
        mixer_types=mixer_types,
        gau_windows=gau_windows,
        mlp_layers=mlp_layers,
        pkm_layers=pkm_layers,
    )


def run_peak_vram_preflight(mcfgs: list, T_final: int, ce_chunk: int, rank: int, world: int, device: torch.device, args):
    """Step-0 peak-shape (`N_loc = T_final x 1`) forward + backward + optimizer preflight (`KNOWN_FAILURES.md` #6)."""
    if device.type != "cuda" or not bool(args.preflight_peak):
        return []
    reports = []
    for m_i, mcfg in enumerate(mcfgs):
        t0 = time.perf_counter()
        _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])
        assert fa3_glob and fa3_win, (
            f"FA3 required on CUDA for member {m_i} (H={mcfg['heads']}, KV={mcfg['kv_heads']}, D_h={mcfg['head_dim']})"
        )
        torch.cuda.reset_peak_memory_stats(device)
        model = M.MHGAU(mcfg).to(device)
        model.reset_parameters(args.seed + 101 * m_i)
        model.set_mlp_dropout(float(args.mlp_dropout))
        opt = OZ.ShardedSplitMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            pkm_wd=args.pkm_wd,
            embed_wd=args.embed_wd,
        )
        N_loc = int(T_final)
        ce_c = min(int(ce_chunk), N_loc)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_c, vocab=int(mcfg["vocab"]), hidden=int(mcfg["hidden"]), device=device, world=world
        )
        use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
        mtp_cap = min(int(args.mtp_cap), N_loc)
        mtp_mod = ToolCallMTPAdapter(int(mcfg["hidden"]), eps=mcfg["eps"]).to(device) if use_mtp else None
        mtp_ws = (
            CK.DenseBF16CEWorkspace(
                chunk=mtp_cap, vocab=int(mcfg["vocab"]), hidden=int(mcfg["hidden"]),
                device=device, world=1, alloc_wgrad=False,
            )
            if use_mtp else None
        )
        rope_cos, rope_sin = M.rope_tables(N_loc, int(mcfg["rope_dim"]), mcfg["rope_theta"], device)
        ids = torch.randint(0, max(8, int(mcfg["vocab"]) - 16), (N_loc,), dtype=torch.long, device=device)
        tgt = torch.randint(0, max(8, int(mcfg["vocab"]) - 16), (N_loc,), dtype=torch.long, device=device)
        cu = torch.tensor([0, N_loc], dtype=torch.int32, device=device)
        pos_ids = torch.arange(N_loc, dtype=torch.long, device=device)
        doc_keep = pos_ids > 0
        cos = rope_cos.index_select(0, pos_ids)
        sin = rope_sin.index_select(0, pos_ids)
        log_pos = torch.log1p(pos_ids.float() * (1.0 / 16.0))
        sink_local = ~doc_keep
        w_tot = torch.ones(N_loc, dtype=torch.float32, device=device)
        a_mask = torch.zeros(N_loc, dtype=torch.float32, device=device)
        w_sum = w_tot.sum()
        head_works = []
        opt.zero_grads()
        h = model.hidden(
            ids, cos, sin, doc_keep, cu, N_loc,
            log_pos=log_pos, sink_local=sink_local, n_seqs=1,
            bf16_layer_views=opt.bf16_layer_views,
            w_ve_all_leaf=opt.w_ve_all_leaf,
            pkm_values_leaf=opt.pkm_values_leaf,
        )
        loss = CK.FusedDenseBF16CE.apply(
            h, opt.head_act, tgt, w_tot, a_mask,
            w_sum, None, 1.0, ce_ws, opt.g_head_sh, head_works, None,
            None, 0.0, True,
        )
        if use_mtp and mtp_mod is not None and mtp_ws is not None and N_loc >= 4:
            k_m = min(mtp_cap, N_loc - 2)
            idx_m = torch.arange(k_m, dtype=torch.long, device=device)
            W_det = opt.head_act.detach()
            emb_det = model.embed.weight.detach()
            z2 = mtp_mod.head2(h.index_select(0, idx_m), emb_det.index_select(0, tgt.index_select(0, idx_m)))
            wm = torch.ones(k_m, dtype=torch.float32, device=device)
            zm = torch.zeros(k_m, dtype=torch.float32, device=device)
            l2 = CK.FusedDenseBF16CE.apply(
                z2, W_det, tgt.index_select(0, idx_m + 1), wm, zm,
                wm.sum(), None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
            )
            loss = loss + 0.04 * l2
        loss.backward()
        opt.step(0.0, 0.0, ce_ws.gW_fp32_pad, head_works, mom_cd_frac=0.0, batch_mult=1.0)
        torch.cuda.synchronize(device)
        peak_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
        dt_s = round(time.perf_counter() - t0, 2)
        n_p = sum(p.numel() for p in model.parameters())
        rep = {"member": m_i, "params_M": round(n_p / 1e6, 2), "N_loc": N_loc, "peak_gb": peak_gb, "s": dt_s}
        reports.append(rep)
        if rank == 0:
            print(f"[preflight_vram m{m_i}] {rep}", flush=True)
        del h, loss, ids, tgt, cos, sin, mtp_ws, mtp_mod, ce_ws, opt, model
        gc.collect()
        torch.cuda.empty_cache()
    return reports


def verify_dyn_causality(model, ctok: M.CopyTikTok, device: torch.device, seq_len: int, dyn_cfg: dict, head_fisher) -> float:
    """Prefix-perturbation causality check (`nanotb.bpb.causal_check` logic, `<eos>` + non-chunk-aligned `cut`)."""
    c_sz = max(64, int(dyn_cfg.get("chunk", 256)))
    T_chk = min(int(seq_len), max(c_sz * 3 + 73, 640))
    if T_chk < 16:
        return 0.0
    w_wrap = M._M(model, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=head_fisher)
    g = torch.Generator().manual_seed(4242)
    V = int(model.c["vocab"])
    x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    if T_chk > 96:
        x[0, T_chk // 3] = int(model.c["eos_id"])
    tc_id = ctok.token_to_id("<tool_call>")
    if tc_id is not None and T_chk > 160:
        x[0, T_chk // 2 - 20] = int(tc_id)
    y = x.clone()
    cut = T_chk // 2 + 17
    y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    return float((lx - ly).abs().max().item())


def verify_full_stack_causality(wrapper, ctok: M.CopyTikTok, seq_len: int) -> float:
    """End-to-end causality check across Ensemble + `Last-SwiGLU+3TS DynEval` + `SessionPointer` + `RenderCopy`."""
    T_chk = min(int(seq_len), 840)
    if T_chk < 32:
        return 0.0
    g = torch.Generator().manual_seed(9191)
    V = int(ctok.vocab_size)
    x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    eos_id = int(ctok.eos_id)
    tr_s = ctok.token_to_id("<tool_response>")
    tr_e = ctok.token_to_id("</tool_response>")
    tc_s = ctok.token_to_id("<tool_call>")
    tc_e = ctok.token_to_id("</tool_call>")
    if T_chk >= 320:
        if tr_s is not None and tr_e is not None:
            x[0, 24] = int(tr_s)
            x[0, 96] = int(tr_e)
        if tc_s is not None and tc_e is not None:
            x[0, 110] = int(tc_s)
            x[0, 180] = int(tc_e)
        x[0, 210] = eos_id
        if tr_s is not None and tr_e is not None:
            x[0, 230] = int(tr_s)
            x[0, 300] = int(tr_e)
        if tc_s is not None:
            x[0, 320] = int(tc_s)
    cut = T_chk // 2 + 23
    y = x.clone()
    y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = wrapper.logits(x)[:, :cut]
    ly = wrapper.logits(y)[:, :cut]
    return float((lx - ly).abs().max().item())


def prepare_holdout_eval_windows(
    holdout_texts: list,
    ctok: M.CopyTikTok,
    seq_len: int,
    dyn_chunk: int,
    rank: int,
    world: int,
    use_ddp: bool,
    device: torch.device,
    smoke_mode: bool = False,
):
    """8-way parallel doc span extraction + global longest-first window sharding (`KNOWN_FAILURES.md` #2)."""
    n_docs = len(holdout_texts)
    doc_bytes = torch.zeros((max(1, n_docs),), dtype=torch.float64, device=device)
    if n_docs == 0:
        return [], doc_bytes

    min_doc_toks = 16 if smoke_mode else max(64, int(dyn_chunk))
    local_wins = []
    for d_idx in range(rank, n_docs, world):
        text = holdout_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > max(32768, seq_len * 8):
            text = text[: max(32768, seq_len * 8)]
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
        doc_bytes[d_idx] = float(a_bytes)
        S = max(1, seq_len // 2)
        lo, prev, w_ord = 0, 0, 0
        n_tok = len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids = np.asarray(ids_list[lo:hi], dtype=np.int32)
            win_mask = np.asarray(a_mask[lo:hi], dtype=np.bool_)
            if len(win_ids) > sf and bool(win_mask[sf:].any()):
                local_wins.append((int(len(win_ids)), int(d_idx), int(w_ord), int(sf), win_ids, win_mask[sf:]))
                w_ord += 1
            if hi == n_tok or (smoke_mode and w_ord >= 2):
                break
            prev = hi
            lo += S

    if use_ddp and world > 1:
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)
        gathered = [None for _ in range(world)]
        dist.all_gather_object(gathered, local_wins)
        all_wins = [w for sub in gathered if sub for w in sub]
    else:
        all_wins = local_wins

    all_wins.sort(key=lambda x: (-x[0], x[1], x[2]))
    my_wins = all_wins[rank::world]
    return my_wins, doc_bytes


def calibrate_member_dyneval(
    model,
    ctok: M.CopyTikTok,
    head_fisher: torch.Tensor,
    my_wins: list,
    doc_bytes: torch.Tensor,
    n_docs: int,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    smoke_force_tta: bool = False,
    max_wall_s: float = 40.0,
):
    """Window-sharded `Last-SwiGLU + 3TS Spherical Krause-RMS DynEval` calibration (`x_pre` cached once/window)."""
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
        "lr_mlp": 0.0,
    }
    if n_docs == 0 or float(doc_bytes.sum().item()) <= 0.0:
        return static_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    candidates = [
        static_cfg,
        {
            "name": "3ts_512_head_proper", "enabled": True, "head_mode": "sph_multits", "chunk": 512,
            "eta_ultra": 0.28, "eta_fast": 0.34, "eta_slow": 0.14,
            "dec_ultra": 0.45, "dec_fast": 0.14, "dec_slow": 0.014,
            "max_rel_tan": 0.30, "gamma_conj": 0.12, "gamma_neg": 1.00, "r0_pow": 0.90, "lr_mlp": 0.0,
        },
        {
            "name": "3ts_256_head_proper", "enabled": True, "head_mode": "sph_multits", "chunk": 256,
            "eta_ultra": 0.28, "eta_fast": 0.34, "eta_slow": 0.14,
            "dec_ultra": 0.40, "dec_fast": 0.11, "dec_slow": 0.010,
            "max_rel_tan": 0.30, "gamma_conj": 0.12, "gamma_neg": 1.00, "r0_pow": 0.90, "lr_mlp": 0.0,
        },
        {
            "name": "3ts_512_mlp_proper", "enabled": True, "head_mode": "sph_multits", "chunk": 512,
            "eta_ultra": 0.28, "eta_fast": 0.34, "eta_slow": 0.14,
            "dec_ultra": 0.45, "dec_fast": 0.14, "dec_slow": 0.014,
            "max_rel_tan": 0.30, "gamma_conj": 0.12, "gamma_neg": 1.00, "r0_pow": 0.90,
            "lr_mlp": 0.0032, "mlp_decay": 0.05, "w_think_ident": 0.12,
        },
        {
            "name": "3ts_256_mlp_proper", "enabled": True, "head_mode": "sph_multits", "chunk": 256,
            "eta_ultra": 0.28, "eta_fast": 0.34, "eta_slow": 0.14,
            "dec_ultra": 0.40, "dec_fast": 0.11, "dec_slow": 0.010,
            "max_rel_tan": 0.30, "gamma_conj": 0.12, "gamma_neg": 1.00, "r0_pow": 0.90,
            "lr_mlp": 0.0030, "mlp_decay": 0.04, "w_think_ident": 0.12,
        },
        {
            "name": "3ts_256_mlp_tilt", "enabled": True, "head_mode": "sph_multits", "chunk": 256,
            "eta_ultra": 0.30, "eta_fast": 0.36, "eta_slow": 0.15,
            "dec_ultra": 0.40, "dec_fast": 0.11, "dec_slow": 0.010,
            "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.80, "r0_pow": 0.90,
            "lr_mlp": 0.0032, "mlp_decay": 0.04, "w_think_ident": 0.12,
        },
    ]
    if smoke_mode:
        c_sm = 64
        candidates = [
            dict(static_cfg, chunk=c_sm),
            dict(candidates[2], chunk=c_sm),
            dict(candidates[4], chunk=c_sm),
        ]

    n_cand = len(candidates)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)

    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    cached = []
    with torch.no_grad():
        for (_, d_idx, _, sf, win_ids_np, sel_mask_np) in my_wins:
            if time.perf_counter() - t0 >= max_wall_s * 0.60:
                break
            ids_list = win_ids_np.tolist()
            ids_2d = torch.from_numpy(win_ids_np.astype(np.int64, copy=False)).unsqueeze(0).to(device)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            cos_r = rope_cos.index_select(0, pos_r)
            sin_r = rope_sin.index_select(0, pos_r)
            ids_1d = ids_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
            x_pre = model.hidden_pre_last_mlp(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(ids_list)),
                log_pos=lp_r, sink_local=sink_r, n_seqs=1,
            )
            h_stat = M.finish_static_last_mlp(model, x_pre)
            w_np, reset_np = M.compute_causal_role_and_reset(ids_list, w_helper._role_tbl, w_think_ident=0.12)
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            sel_mask = torch.from_numpy(sel_mask_np).to(device=device, dtype=torch.bool)
            cached.append((d_idx, sf, ids_1d, sel_mask, x_pre.cpu(), h_stat.cpu(), w_tgt, w_np, reset_np))

        for (d_idx, sf, ids_1d, sel_mask, x_pre_cpu, h_stat_cpu, w_tgt, w_np, reset_np) in cached:
            x_pre_g = x_pre_cpu.to(device, non_blocking=True)
            h_stat_g = h_stat_cpu.to(device, non_blocking=True)
            T_w = ids_1d.shape[0]
            for c_idx, c_cfg in enumerate(candidates):
                logits, _ = M.dyn_logits_and_h(
                    model, x_pre_g, ids_1d, w_tgt, w_np, reset_np,
                    w_helper.head_fisher, c_cfg, bij_lut=w_helper._bij_lut,
                    h_static_cached=h_stat_g,
                )
                nll_bits = F.cross_entropy(logits[sf - 1 : T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                doc_bits[c_idx, d_idx] += float(nll_bits[sel_mask].double().sum().item())
            del x_pre_g, h_stat_g

    del cached
    if use_ddp and world > 1:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)

    valid_d = (doc_bytes > 0) & (doc_bits[0] > 0)
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item()) if n_valid > 0 else 0.0
    if n_valid == 0 or total_bytes <= 0:
        return static_cfg, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    cand_bpb = (doc_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    per_doc_bpb = (doc_bits[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    base_bpb = cand_bpb[0]

    best_idx = 0
    best_gain = 0.0
    best_win_rate = 0.0
    for c_idx in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_idx]
        wins = float(np.mean(per_doc_bpb[c_idx] < per_doc_bpb[0] - 1e-6))
        if gain >= 0.00018 and wins >= 0.56 and gain > best_gain:
            best_idx = c_idx
            best_gain = gain
            best_win_rate = wins

    if smoke_mode and smoke_force_tta and best_idx == 0 and n_cand >= 3:
        best_idx = 2
        best_gain = base_bpb - cand_bpb[2]

    cau_smoke = (
        max(verify_dyn_causality(model, ctok, device, seq_len, cs, head_fisher) for cs in candidates[1:])
        if smoke_mode else 0.0
    )

    if best_idx > 0:
        chosen = dict(candidates[best_idx])
        shrink = 0.94
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head", "lr_mlp"):
            if k_lr in chosen and float(chosen[k_lr]) > 0.0:
                chosen[k_lr] = round(float(chosen[k_lr]) * shrink, 6)
        cau_diff = max(cau_smoke, verify_dyn_causality(model, ctok, device, seq_len, chosen, head_fisher))
        if not (math.isfinite(cau_diff) and cau_diff <= 1e-4):
            chosen = static_cfg
            status = f"rejected_causality:{cau_diff:.3e}"
        else:
            status = f"enabled:{chosen.get('name', best_idx)}"
    else:
        chosen = static_cfg
        cau_diff = cau_smoke
        status = "kept_static"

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
        "causal_max_diff": float(cau_diff),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return chosen, info


def calibrate_ensemble_and_rendercopy(
    members: list,
    ctok: M.CopyTikTok,
    my_wins: list,
    doc_bytes: torch.Tensor,
    n_docs: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    use_render_bonus: bool = True,
    smoke_mode: bool = False,
    smoke_force_tta: bool = False,
    max_wall_s: float = 45.0,
):
    """Jointly calibrates probability-space ensemble weights `w` + `<eos>`-safe `RenderCopy Bonus` on unseen holdout."""
    from rendercopy import Bonus, candidates as rc_candidates

    t0 = time.perf_counter()
    n_m = len(members)
    default_w = [1.0 / n_m] * n_m
    if n_docs == 0 or float(doc_bytes.sum().item()) <= 0.0:
        return default_w, None, {"status": "no_holdout_docs", "weights": default_w}

    ln2 = math.log(2.0)
    nonrc_lp = [[] for _ in range(n_m)]
    nonrc_doc = []
    rc_rows = []

    with torch.no_grad():
        for (_, d_idx, _, sf, win_ids_np, sel_mask_np) in my_wins:
            if time.perf_counter() - t0 >= max_wall_s * 0.72:
                break
            T_w = int(len(win_ids_np))
            if T_w <= sf:
                continue
            ids_list = win_ids_np.tolist()
            ids_2d = torch.from_numpy(win_ids_np.astype(np.int64, copy=False)).unsqueeze(0).to(device)
            rel_sel = np.flatnonzero(sel_mask_np)
            if len(rel_sel) == 0:
                continue
            q_scored_np = (sf - 1) + rel_sel
            tgt_scored_np = win_ids_np[q_scored_np + 1].astype(np.int64, copy=False)

            if use_render_bonus:
                rc_pos_np, rc_cands_np, rc_feats_np = rc_candidates(ids_list, ctok)
            else:
                rc_pos_np = np.empty(0, dtype=np.int64)
                rc_cands_np = np.empty((0, 12), dtype=np.int64)
                rc_feats_np = np.empty((0, 12, 14), dtype=np.float32)

            rc_map = {int(p): idx_r for idx_r, p in enumerate(rc_pos_np.tolist())}
            is_rc_mask = np.array([int(p) in rc_map for p in q_scored_np.tolist()], dtype=np.bool_)

            q_scored_t = torch.from_numpy(q_scored_np).to(device=device, dtype=torch.long)
            tgt_scored_t = torch.from_numpy(tgt_scored_np).to(device=device, dtype=torch.long)

            lps_win = [
                mem.logits(ids_2d, as_logprob=True, apply_render_bonus=False)[0]
                for mem in members
            ]

            non_idx_np = np.flatnonzero(~is_rc_mask)
            if len(non_idx_np) > 0:
                ni_t = torch.from_numpy(non_idx_np).to(device=device, dtype=torch.long)
                q_non = q_scored_t.index_select(0, ni_t)
                y_non = tgt_scored_t.index_select(0, ni_t)
                for m_i in range(n_m):
                    lp_y = lps_win[m_i].index_select(0, q_non).gather(1, y_non[:, None]).squeeze(1)
                    nonrc_lp[m_i].append(lp_y.detach())
                nonrc_doc.append(torch.full((len(non_idx_np),), int(d_idx), dtype=torch.long, device=device))

            rc_idx_np = np.flatnonzero(is_rc_mask)
            if len(rc_idx_np) > 0:
                ri_t = torch.from_numpy(rc_idx_np).to(device=device, dtype=torch.long)
                q_rc = q_scored_t.index_select(0, ri_t)
                y_rc = tgt_scored_t.index_select(0, ri_t)
                rc_ord = np.array([rc_map[int(q_scored_np[ii])] for ii in rc_idx_np.tolist()], dtype=np.int64)
                c_rc = torch.from_numpy(rc_cands_np[rc_ord]).to(device=device, dtype=torch.long)
                f_rc = torch.from_numpy(rc_feats_np[rc_ord]).to(device=device, dtype=torch.float32)
                lp_c_m = []
                lp_y_m = []
                lp_mx_m = []
                for m_i in range(n_m):
                    rows_m = lps_win[m_i].index_select(0, q_rc).float()
                    lp_c_m.append(rows_m.gather(1, c_rc).detach())
                    lp_y_m.append(rows_m.gather(1, y_rc[:, None]).squeeze(1).detach())
                    lp_mx_m.append(rows_m.amax(dim=-1).detach())
                rc_rows.append((int(d_idx), c_rc, f_rc, y_rc, lp_c_m, lp_y_m, lp_mx_m))
            del lps_win

    if nonrc_doc:
        cat_non_doc = torch.cat(nonrc_doc, dim=0)
        cat_non_lp = [torch.cat(nonrc_lp[m_i], dim=0) for m_i in range(n_m)]
    else:
        cat_non_doc = torch.empty(0, dtype=torch.long, device=device)
        cat_non_lp = [torch.empty(0, dtype=torch.float32, device=device) for _ in range(n_m)]

    if rc_rows:
        cat_rc_doc = torch.cat(
            [torch.full((r[1].shape[0],), r[0], dtype=torch.long, device=device) for r in rc_rows], dim=0
        )
        cat_rc_c = torch.cat([r[1] for r in rc_rows], dim=0)
        cat_rc_f = torch.cat([r[2] for r in rc_rows], dim=0)
        cat_rc_y = torch.cat([r[3] for r in rc_rows], dim=0)
        cat_rc_lpc = [torch.cat([r[4][m_i] for r in rc_rows], dim=0) for m_i in range(n_m)]
        cat_rc_lpy = [torch.cat([r[5][m_i] for r in rc_rows], dim=0) for m_i in range(n_m)]
        cat_rc_mx = [torch.cat([r[6][m_i] for r in rc_rows], dim=0) for m_i in range(n_m)]
    else:
        cat_rc_doc = torch.empty(0, dtype=torch.long, device=device)
        cat_rc_c = torch.empty((0, 12), dtype=torch.long, device=device)
        cat_rc_f = torch.empty((0, 12, 14), dtype=torch.float32, device=device)
        cat_rc_y = torch.empty(0, dtype=torch.long, device=device)
        cat_rc_lpc = [torch.empty((0, 12), dtype=torch.float32, device=device) for _ in range(n_m)]
        cat_rc_lpy = [torch.empty(0, dtype=torch.float32, device=device) for _ in range(n_m)]
        cat_rc_mx = [torch.empty(0, dtype=torch.float32, device=device) for _ in range(n_m)]
    del rc_rows, nonrc_lp, nonrc_doc

    def _mix_lp(tensors_by_m, w_vec):
        res = tensors_by_m[0] + math.log(max(1e-8, w_vec[0]))
        for m_i in range(1, len(w_vec)):
            res = torch.logaddexp(res, tensors_by_m[m_i] + math.log(max(1e-8, w_vec[m_i])))
        return res

    w_grid = (
        [[1.0]]
        if n_m == 1
        else [[round(w0, 4), round(1.0 - w0, 4)] for w0 in (0.0, 0.25, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.75, 1.0)]
    )
    grid_doc_bits = torch.zeros((len(w_grid), n_docs), dtype=torch.float64, device=device)
    with torch.no_grad():
        for g_i, wv in enumerate(w_grid):
            if cat_non_doc.numel() > 0:
                nll_non = -_mix_lp(cat_non_lp, wv).double() / ln2
                grid_doc_bits[g_i].scatter_add_(0, cat_non_doc, nll_non)
            if cat_rc_doc.numel() > 0:
                nll_rc0 = -_mix_lp(cat_rc_lpy, wv).double() / ln2
                grid_doc_bits[g_i].scatter_add_(0, cat_rc_doc, nll_rc0)

    if use_ddp and world > 1:
        dist.all_reduce(grid_doc_bits, op=dist.ReduceOp.SUM)

    valid_d = (doc_bytes > 0) & (grid_doc_bits[0] > 0)
    tot_bytes = float(doc_bytes[valid_d].sum().item()) if int(valid_d.sum().item()) > 0 else 0.0
    if tot_bytes <= 0.0:
        return default_w, None, {"status": "zero_scored_bytes", "weights": default_w}

    grid_bpb = (grid_doc_bits[:, valid_d].sum(dim=1) / tot_bytes).cpu().tolist()
    best_g = int(np.argmin(grid_bpb))
    chosen_w = list(w_grid[best_g])
    ens_base_bpb = float(grid_bpb[best_g])

    # Fit shared `<eos>`-safe `RenderCopy Bonus` (`6` MLP features -> `[M, 12]` exact log-partition NLL)
    chosen_bonus = None
    rc_info = {"enabled": False}
    tot_rc_rows_t = torch.tensor([float(cat_rc_y.numel())], dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(tot_rc_rows_t, op=dist.ReduceOp.SUM)
    tot_rc_rows = int(round(tot_rc_rows_t.item()))

    if use_render_bonus and (tot_rc_rows >= 32 or (smoke_mode and smoke_force_tta)):
        bonus_net = Bonus().to(device)
        if use_ddp and world > 1:
            for p in bonus_net.parameters():
                dist.broadcast(p.data, src=0)
        if cat_rc_y.numel() > 0:
            lp_c_mix = _mix_lp(cat_rc_lpc, chosen_w).detach()
            lp_y_mix = _mix_lp(cat_rc_lpy, chosen_w).detach()
            # Approximate row max log-prob of mixture cleanly from member maxes & candidates
            mx_mix = torch.maximum(_mix_lp(cat_rc_mx, chosen_w), lp_c_mix.amax(dim=-1)).detach()
            peak_gap = (mx_mix / 3.0)[:, None, None].expand(-1, 12, 1)
            f_en_all = torch.cat([cat_rc_f, (lp_c_mix.clamp(min=-24.0) / 6.0)[:, :, None], peak_gap], dim=2).detach()
            good_rc = cat_rc_f[:, :, 0] != 0
            hit_mask = (cat_rc_c == cat_rc_y[:, None]) & good_rc
        else:
            lp_c_mix = lp_y_mix = f_en_all = good_rc = hit_mask = None

        opt_b = torch.optim.AdamW(bonus_net.parameters(), lr=0.015, weight_decay=0.01)
        n_b_steps = 8 if smoke_mode else 48
        for _ in range(n_b_steps):
            opt_b.zero_grad(set_to_none=True)
            if f_en_all is not None and f_en_all.shape[0] > 0:
                b_pred = bonus_net(f_en_all)
                b_masked = b_pred.masked_fill(~good_rc, -80.0)
                new_lse = torch.logaddexp(
                    torch.zeros(b_pred.shape[0], dtype=torch.float32, device=device),
                    torch.logsumexp(b_masked, dim=-1),
                )
                has_hit = hit_mask.any(dim=-1)
                b_hit = (b_pred * hit_mask.float()).sum(dim=-1)
                new_tgt = torch.where(has_hit, torch.logaddexp(lp_y_mix, b_hit), lp_y_mix)
                loss_sum = (new_lse - new_tgt).sum()
            else:
                loss_sum = sum(p.sum() * 0.0 for p in bonus_net.parameters())
            loss_b = loss_sum / max(1.0, float(tot_rc_rows))
            loss_b.backward()
            if use_ddp and world > 1:
                for p in bonus_net.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            torch.nn.utils.clip_grad_norm_(bonus_net.parameters(), 2.0)
            opt_b.step()

        bonus_net.eval()
        rc_delta_bits = torch.zeros(1, dtype=torch.float64, device=device)
        with torch.no_grad():
            if f_en_all is not None and f_en_all.shape[0] > 0:
                b_pred = bonus_net(f_en_all)
                b_masked = b_pred.masked_fill(~good_rc, -80.0)
                new_lse = torch.logaddexp(
                    torch.zeros(b_pred.shape[0], dtype=torch.float32, device=device),
                    torch.logsumexp(b_masked, dim=-1),
                )
                has_hit = hit_mask.any(dim=-1)
                b_hit = (b_pred * hit_mask.float()).sum(dim=-1)
                new_tgt = torch.where(has_hit, torch.logaddexp(lp_y_mix, b_hit), lp_y_mix)
                nll_after = (new_lse - new_tgt).double() / ln2
                nll_before = (-lp_y_mix).double() / ln2
                rc_delta_bits[0] = (nll_before - nll_after).sum()
        if use_ddp and world > 1:
            dist.all_reduce(rc_delta_bits, op=dist.ReduceOp.SUM)
        rc_gain_bpb = float(rc_delta_bits.item()) / tot_bytes
        if rc_gain_bpb >= 0.00005 or (smoke_mode and smoke_force_tta):
            chosen_bonus = bonus_net
            rc_info = {"enabled": True, "rc_rows": tot_rc_rows, "gain_bpb": round(rc_gain_bpb, 6)}
        else:
            rc_info = {"enabled": False, "rc_rows": tot_rc_rows, "gain_bpb": round(rc_gain_bpb, 6)}

    ens_info = {
        "weights": chosen_w,
        "w_grid_bpb": {str(w_grid[i]): round(grid_bpb[i], 6) for i in range(len(w_grid))},
        "ens_bpb_before_rc": round(ens_base_bpb, 6),
        "rendercopy": rc_info,
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return chosen_w, chosen_bonus, ens_info


def train_one_member(
    m_idx: int,
    mcfg: dict,
    member_budget_s: float,
    member_max_steps: int,
    stages: list,
    ctok: M.CopyTikTok,
    toks,
    cats_mmap,
    offs: np.ndarray,
    tagger: ToolArgsTokenTagger,
    w_tc_shell: float,
    w_reply: float,
    anneal_min: float,
    epoch_cache: dict,
    pack_fn,
    start_ep: int,
    start_frac: float,
    args,
    rank: int,
    world: int,
    use_ddp: bool,
    device: torch.device,
):
    """Trains one heterogeneous `DeltaPKMCopyFormer` member with constant-`N_loc` stages, annealed MLP dropout, & Tail SWA."""
    t_m0 = time.perf_counter()
    member_seed = int(args.seed + 137 * m_idx)
    torch.manual_seed(member_seed)
    T_final = int(mcfg["seq_len"])
    hidden_m = int(mcfg["hidden"])
    rope_dim_m = int(mcfg["rope_dim"])
    eot_id = int(mcfg["eot_id"])
    max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

    model = M.MHGAU(mcfg).to(device)
    model.reset_parameters(member_seed)
    _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])
    if device.type == "cuda":
        assert fa3_glob and fa3_win, f"FA3 missing for member m{m_idx}"

    opt = OZ.ShardedSplitMuonH(
        model, rank=rank, world=world,
        horizon_b2=bool(args.horizon_b2),
        mom_warm_steps=200,
        pkm_wd=args.pkm_wd,
        embed_wd=args.embed_wd,
    )
    if args.compile and device.type == "cuda":
        opt.warmup_compiled_helpers()
    rope_cos, rope_sin = M.rope_tables(T_final, rope_dim_m, mcfg["rope_theta"], device)

    use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
    mtp_cap = min(int(args.mtp_cap), max_local_toks)
    if use_mtp:
        mtp_mod = ToolCallMTPAdapter(hidden_m, eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(member_seed)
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
        mtp_opt = torch.optim.AdamW(
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
            fused=torch.cuda.is_available(),
        )
        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=mtp_cap, vocab=ctok.vocab_size, hidden=hidden_m, device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
    else:
        mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
        mtp_params = []

    w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, False], dtype=torch.bool, device=device)

    if args.use_suffix_prior:
        from pointer import tables as ptr_tables
        from suffix_prior import target_odds
        can_cpu, em_cpu = ptr_tables(ctok, tagger.canon_lut)
        can_gpu, esc_gpu = can_cpu.to(device), em_cpu[1].to(device)
    else:
        target_odds = can_gpu = esc_gpu = None
    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = (int(np.sum(tagger.phi_arr >= 0)) > 0) and (args.beta_conj_max > 0.0)

    ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=hidden_m, device=device, world=world
    )
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]

    base_scale = (512.0 / float(hidden_m)) ** 0.5 * args.lr_mult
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
        p_drop = float(args.mlp_dropout) * max(0.0, 1.0 - t_frac / max(1e-6, float(args.stage2_end)))
        return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, p_drop

    def run_step(batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float, t_frac_cur: float, batch_mult: float, n_seqs_cur: int):
        ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
        vf = valid.to(torch.float32)
        cat_idx = cat_tgt.long()
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, p_drop = compute_aux_schedules(t_frac_cur)
        model.set_mlp_dropout(p_drop)

        w_lut_cur = (
            af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut
            + w6_cur * w_synth_lut + w7_cur * w_copy_lut
        )
        w_tot = w_lut_cur.index_select(0, cat_idx) * vf
        a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * vf
        if args.use_suffix_prior and t_frac_cur > 0.16 and target_odds is not None:
            odds = target_odds(ids, tgt, pos_ids, can_gpu, esc_gpu)
            a_mask = a_mask * (1.0 + odds)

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
                log_pos=log_pos, sink_local=sink_local, n_seqs=n_seqs_cur,
                bf16_layer_views=opt.bf16_layer_views,
                w_ve_all_leaf=opt.w_ve_all_leaf,
                pkm_values_leaf=opt.pkm_values_leaf,
            )
        else:
            h = model.hidden(
                ids, cos, sin, doc_keep, cu, mx,
                log_pos=log_pos, sink_local=sink_local, n_seqs=n_seqs_cur,
            )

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
                z2 = mtp_mod.head2(h.index_select(0, idx2), emb_det.index_select(0, tgt.index_select(0, idx2)))
                loss2 = CK.FusedDenseBF16CE.apply(
                    z2, W_det, tgt.index_select(0, idx2 + 1), w2_sel, mtp_zero_amask[:m2],
                    w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                )
                total_loss = total_loss + lam2_cur * loss2
            if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                m3 = idx3.numel()
                z3 = mtp_mod.head3(
                    h.index_select(0, idx3),
                    emb_det.index_select(0, tgt.index_select(0, idx3)),
                    emb_det.index_select(0, tgt.index_select(0, idx3 + 1)),
                )
                loss3 = CK.FusedDenseBF16CE.apply(
                    z3, W_det, tgt.index_select(0, idx3 + 2), w3_sel, mtp_zero_amask[:m3],
                    w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                )
                total_loss = total_loss + lam3_cur * loss3

        total_loss.backward()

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

        if not use_direct_leaf:
            opt.sync_fp32_to_model()
        return loss_main, st

    cur_stage_idx = 0
    cur_T, cur_B, cur_end_frac = stages[0]
    cur_n_seqs = max(1, cur_B // world)
    base_bt = float(max(1, cur_T * cur_B))
    cur_batch_mult = 1.0
    loader_seed = int(args.seed + 1000 + 333 * m_idx)
    loader = StageLoader(
        toks, cats_mmap, cur_T, cur_B, rank, world, loader_seed,
        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        start_ep=start_ep, start_frac=start_frac,
    )
    first_batch = loader.next(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    if use_ddp and world > 1:
        dist.barrier()

    t_loop0 = time.perf_counter()
    budget_s = max(5.0, float(member_budget_s))
    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters())
        n_pkm_p = model.pkm_values.numel() if model.pkm_values is not None else 0
        print(
            f"[member m{m_idx} start] L={mcfg['layers']} D={hidden_m} H={mcfg['heads']}/{mcfg['kv_heads']} "
            f"params={n_params/1e6:.2f}M(pkm={n_pkm_p/1e6:.2f}M) budget={budget_s:.1f}s "
            f"start_cursor=(ep={start_ep},frac={start_frac:.3f}) stages={stages}",
            flush=True,
        )

    step = 0
    stage_steps = 0
    stage_start_s = 0.0
    total_tokens = 0
    stage_log = []
    ctrl_t = torch.zeros(2, dtype=torch.float32, device=device)
    elapsed_s = 0.0
    avg_dt = 0.25
    last_sync_step = 0
    last_sync_tot = 0.0
    swa_w_sum = 0.0
    swa_snaps = 0
    next_swa_tf = float(args.swa_start)
    swa_state = None
    end_ep, end_frac = start_ep, start_frac

    try:
        while True:
            step += 1
            stage_steps += 1
            total_tokens += cur_B * cur_T
            batch_cur = first_batch if step == 1 else loader.next(device)
            if step == 1:
                first_batch = None

            if member_max_steps > 0:
                t_frac_sched = (step - 0.5) / float(max(1, member_max_steps))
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
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, n_seqs_cur=cur_n_seqs,
            )

            if args.tail_swa and (
                (member_max_steps == 0 and t_frac_sched >= next_swa_tf)
                or (member_max_steps >= 4 and step >= max(1, member_max_steps - 2))
            ):
                with torch.no_grad():
                    w_sn = 1.0 + 2.0 * max(0.0, (t_frac_sched - args.swa_start) / max(1e-6, 1.0 - args.swa_start))
                    if swa_state is None:
                        swa_state = {
                            "P_sh": {k: v.float().clone() * w_sn for k, v in opt.P_sh.items()},
                            "head_sh": opt.head_sh.float().clone() * w_sn,
                            "pkm_sh": opt.pkm_sh.float().clone() * w_sn if opt.pkm is not None else None,
                            "adam": [p.detach().float().clone() * w_sn for p in opt.adam_params],
                        }
                    else:
                        for k, v in opt.P_sh.items():
                            swa_state["P_sh"][k].add_(v.float(), alpha=w_sn)
                        swa_state["head_sh"].add_(opt.head_sh.float(), alpha=w_sn)
                        if opt.pkm is not None and swa_state["pkm_sh"] is not None:
                            swa_state["pkm_sh"].add_(opt.pkm_sh.float(), alpha=w_sn)
                        for acc_p, p in zip(swa_state["adam"], opt.adam_params):
                            acc_p.add_(p.detach().float(), alpha=w_sn)
                    swa_w_sum += w_sn
                    swa_snaps += 1
                    next_swa_tf = max(next_swa_tf + 0.018, t_frac_sched + 0.015)

            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (member_max_steps == 0 and elapsed_s >= max(0.0, budget_s - 12.0))
                or (member_max_steps > 0 and step >= member_max_steps)
            )
            go = True
            if near_boundary:
                if rank == 0:
                    now_el = float(time.perf_counter() - t_loop0)
                    go_f = 1.0 if (member_max_steps > 0 or now_el < budget_s) else 0.0
                    ctrl_t[0] = now_el
                    ctrl_t[1] = go_f
                if use_ddp and world > 1:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t[0].item())
                go = bool(ctrl_t[1].item() > 0.5)
                if step > last_sync_step:
                    avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                elapsed_s = new_tot
            else:
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

            if rank == 0 and (step == 1 or step % args.log_every == 0 or not go or (member_max_steps > 0 and step >= member_max_steps)):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = float(time.perf_counter() - t_loop0)
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                print(
                    f"[m{m_idx}] step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={tot_r0:6.1f}s/{budget_s:.0f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} lr={lr_cur:.5f} swa={swa_snaps}",
                    flush=True,
                )

            if not go or (member_max_steps > 0 and step >= member_max_steps):
                end_ep, end_frac = loader.cursor_state(stage_steps)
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

            t_frac_next = (step / float(max(1, member_max_steps))) if member_max_steps > 0 else (elapsed_s / max(1.0, budget_s))
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if member_max_steps == 0 and not near_boundary:
                    if rank == 0:
                        ctrl_t[0] = float(time.perf_counter() - t_loop0)
                    if use_ddp and world > 1:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t[0].item())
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
                    cur_n_seqs = max(1, cur_B // world)
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, loader_seed,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                    )
                    if rank == 0:
                        print(
                            f"[m{m_idx} stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B}",
                            flush=True,
                        )
    finally:
        if loader is not None:
            loader.stop()
            loader = None

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_loop_done = float(time.perf_counter() - t_loop0)

    del ce_ws
    if mtp_ws is not None:
        del mtp_ws
    if mtp_mod is not None:
        del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views

    if args.tail_swa and swa_state is not None and swa_snaps >= 2 and swa_w_sum > 0.0:
        with torch.no_grad():
            inv_w = 1.0 / swa_w_sum
            for k, v in swa_state["P_sh"].items():
                opt.P_sh[k].copy_(v * inv_w)
            opt.head_sh.copy_(swa_state["head_sh"] * inv_w)
            if opt.pkm is not None and swa_state["pkm_sh"] is not None:
                opt.pkm_sh.copy_(swa_state["pkm_sh"] * inv_w)
            for p, acc_p in zip(opt.adam_params, swa_state["adam"]):
                p.copy_((acc_p * inv_w).to(p.dtype))
        del swa_state

    model.set_mlp_dropout(0.0)
    model.eval()
    row_nu_final = opt.sync_fp32_to_model()
    head_fisher = build_head_fisher_precond(
        row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
    ).detach().cpu()

    del opt
    model_cpu = model.cpu()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    m_summary = {
        "member": m_idx,
        "steps": int(step),
        "total_tokens": int(total_tokens),
        "loop_s": round(t_loop_done, 2),
        "wall_s": round(time.perf_counter() - t_m0, 2),
        "tokens_per_s": int(round(total_tokens / max(1e-6, t_loop_done))),
        "swa_snaps": int(swa_snaps),
        "stages": stage_log,
        "end_cursor": (int(end_ep), round(float(end_frac), 4)),
    }
    return model_cpu, head_fisher, m_summary, end_ep, end_frac


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


class _TokStub:
    def __init__(self, vocab_size: int, bos_id: int = 1, eos_id: int = 2):
        self.vocab_size = int(vocab_size)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)


def _run_main():
    t_wall0 = time.perf_counter()
    args = parse()
    use_ddp = "RANK" in os.environ
    ddp_timeout = datetime.timedelta(seconds=300)
    if use_ddp:
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group("nccl", device_id=device, timeout=ddp_timeout)
        else:
            dist.init_process_group("gloo", timeout=ddp_timeout)
            device = torch.device("cpu")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    retok_tmp_dir = None
    save_pkg = None
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        n_members = max(1, int(args.ensemble_members))
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)

        # 0. Step-0 CUDA + FA3 + Peak-Stage-3 VRAM Preflight BEFORE CPU BPE fit & retok (`KNOWN_FAILURES.md` #6)
        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), int(args.target_vocab))] = None
        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()

        stub_tok = _TokStub(int(args.target_vocab))
        pre_mcfgs = [build_member_mcfg(m_i, args, stub_tok, eot_id=3, T_final=T_final) for m_i in range(n_members)]
        smem_ok = (
            all(CK.verify_dense_bf16_ce(int(args.target_vocab), int(mc["hidden"]), device) for mc in pre_mcfgs)
            if (args.smem_ce and device.type == "cuda")
            else False
        )
        preflight_reports = run_peak_vram_preflight(
            pre_mcfgs, T_final=T_final, ce_chunk=int(args.ce_chunk),
            rank=rank, world=world, device=device, args=args,
        )
        if use_ddp and world > 1:
            dist.barrier()

        train_dir = os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)

        # 1. Start async streaming metadata scan on rank 0 BEFORE BPE fit + parallel retok
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

        pre_hold_src = set()
        if (args.dyn_eval or args.use_pointer) and len(src_offs) >= 32:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(len(src_offs), size=min(96, max(2, len(src_offs) // 8)), replace=False)
            pre_hold_src = set(int(x) for x in cand_pool)

        # 2. Fit `PAT_TRUE_SYM` / `IsoHomoCopy` BPE (`V=32,768`, `4200 x 4K` + `12% <tool_call>`) strictly on `--data/train`
        pat_str = M.PAT_TRUE_SYM if str(args.tok_pat) == "true_sym" else M.ISO_HOMO_COPY_BPE_PAT
        t_tok0 = time.perf_counter()
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            tok_out_tmp = os.path.join(args.out, "custom_tok.json")
            ctok = fit_copy_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=args.target_vocab,
                fit_docs=args.tok_fit_docs,
                seed=args.seed,
                pat_str=pat_str,
                exclude_src_set=pre_hold_src,
                slice_toks=args.tok_fit_slice_toks,
                max_mb=args.tok_fit_max_mb,
                tc_frac=args.tok_fit_tc_frac,
            )
            ctok.save(tok_out_tmp)
        if use_ddp and world > 1:
            dist.barrier()
        if rank != 0:
            ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Multi-rank parallel corpus re-tokenization + 10-category transducer-canonicalized pre-tagging
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp,
            mask_think_loops=bool(args.mask_think_loops),
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join overlapped metadata scan + Within-Repo PPS + Unseen Singleton-Repo Holdout Split
        smoke_mode = (0 < args.max_steps <= 16) or (args.arch_preset == "smoke" and 0 < args.max_steps <= 32)
        smoke_force_tta = bool(args.smoke_force_tta)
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
            k_hold = max(
                int(args.holdout_docs) if args.use_pointer else 0,
                int(args.dyn_holdout_docs) if (args.dyn_eval or n_members > 1 or args.use_render_bonus) else 0,
            )
            if smoke_mode and k_hold > 0:
                k_hold = min(6, max(2, len(offs) // 8))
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
            plan_pkg = (sess_hashes, shard_of, n_prompts, eff_shards, holdout_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err)
        else:
            plan_pkg = None

        if use_ddp and world > 1:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        sess_hashes, shard_of, n_prompts, eff_shards, holdout_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err = plan_pkg
        holdout_set = set(holdout_docs)

        resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)

        holdout_texts = []
        if args.dyn_eval or n_members > 1 or args.use_render_bonus:
            n_hd_txt = min(len(holdout_docs), max(1, int(args.dyn_holdout_docs)))
            for d_i in holdout_docs[:n_hd_txt]:
                src_i = int(doc_indices[d_i])
                slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
                s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
                holdout_texts.append(s_txt)

        # 5. Constant-`N_loc` 3-Stage Progressive Context Schedule (`8192x32 -> 16384x16 -> 32768x8`)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(128, T_final // 4)
            B1 = B_final * 4
            T2 = max(256, T_final // 2)
            B2 = B_final * 2
            T3 = T_final
            B3 = B_final
            stages = [
                (T1, B1, float(args.stage1_end)),
                (T2, B2, float(args.stage2_end)),
                (T3, B3, 2.0),
            ]
        else:
            stages = [(T_final, B_final, 2.0)]

        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        member_mcfgs = [build_member_mcfg(m_i, args, ctok, eot_id=eot_id, T_final=T_final) for m_i in range(n_members)]
        layer_windows = compute_layer_windows(member_mcfgs[0])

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

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp and world > 1:
            dist.barrier()

        setup_wall_s = time.perf_counter() - t_wall0
        env_b = float(os.environ.get("NANOTB_BUDGET_SECONDS", "9000.0"))
        score_margin_s = (680.0 if n_members > 1 else 480.0) if env_b >= 3600.0 else max(45.0, 0.12 * env_b)
        wall_target_s = (
            min(float(args.train_wall_limit), env_b - score_margin_s)
            if args.train_wall_limit > 0
            else (env_b - score_margin_s)
        )
        cal_reserve_s = min(float(args.cal_reserve_s), 0.25 * max(60.0, wall_target_s - setup_wall_s))
        bcast_t = torch.zeros(1, dtype=torch.float64, device=device)
        if rank == 0:
            bcast_t[0] = max(12.0, wall_target_s - setup_wall_s - cal_reserve_s)
        if use_ddp and world > 1:
            dist.broadcast(bcast_t, src=0)
        total_train_budget_s = float(bcast_t[0].item())

        if rank == 0:
            print(
                f"[setup] wall={setup_wall_s:.1f}s train_budget={total_train_budget_s:.1f}s cal_reserve={cal_reserve_s:.1f}s "
                f"wall_target={wall_target_s:.1f}s(env_b={env_b:.0f}s) tok_pat={args.tok_pat} tok_fit={t_tok_fit:.1f}s "
                f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"V={ctok.vocab_size} conj={tagger.conj_stats} members={n_members} preset={args.arch_preset} "
                f"stages={stages} sel={sel_stats}",
                flush=True,
            )

        # 6. Sequential Multi-Member Training (`Deep-16` 439.2M + `Wide-12` 477.7M)
        models_cpu = []
        fishers_cpu = []
        member_summaries = []
        cur_ep, cur_frac = 0, 0.0
        for m_i in range(n_members):
            if args.max_steps > 0:
                m_budget_s = total_train_budget_s / float(n_members)
            elif n_members == 1:
                m_budget_s = total_train_budget_s
            elif m_i == 0:
                m_budget_s = total_train_budget_s * float(args.m0_frac)
            else:
                if rank == 0:
                    rem_all = max(8.0, wall_target_s - (time.perf_counter() - t_wall0) - cal_reserve_s)
                    bcast_t[0] = rem_all / float(max(1, n_members - m_i))
                if use_ddp and world > 1:
                    dist.broadcast(bcast_t, src=0)
                m_budget_s = float(bcast_t[0].item())

            mod_cpu, fsh_cpu, m_sum, end_ep, end_frac = train_one_member(
                m_idx=m_i,
                mcfg=member_mcfgs[m_i],
                member_budget_s=m_budget_s,
                member_max_steps=int(args.max_steps),
                stages=stages,
                ctok=ctok,
                toks=toks,
                cats_mmap=cats_mmap,
                offs=offs,
                tagger=tagger,
                w_tc_shell=w_tc_shell,
                w_reply=w_reply,
                anneal_min=anneal_min,
                epoch_cache=epoch_cache,
                pack_fn=pack_fn,
                start_ep=cur_ep,
                start_frac=cur_frac,
                args=args,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                device=device,
            )
            models_cpu.append(mod_cpu)
            fishers_cpu.append(fsh_cpu)
            member_summaries.append(m_sum)
            # Advance next member onto distinct golden-epoch offset for decorrelated errors
            cur_ep = int(end_ep) + 1
            cur_frac = 0.0

        # 7. Window-Sharded 4-Stage Post-Loop Calibration (`KNOWN_FAILURES.md` #2)
        t_cal0 = time.perf_counter()
        my_wins, doc_bytes = prepare_holdout_eval_windows(
            holdout_texts, ctok, seq_len=T_final, dyn_chunk=int(args.dyn_chunk),
            rank=rank, world=world, use_ddp=use_ddp, device=device, smoke_mode=smoke_mode,
        )

        dyn_cfgs = []
        dyn_infos = []
        ptr_heads_cpu = []
        ptr_infos = []
        member_wrappers = []

        from fit_pointer import fit as fit_session_pointer

        per_m_share = 0.80 / float(max(1, n_members))
        for m_i in range(n_members):
            mod_gpu = models_cpu[m_i].to(device)
            mod_gpu.eval()
            fsh_gpu = fishers_cpu[m_i].to(device)

            if args.dyn_eval:
                dyn_c, dyn_inf = calibrate_member_dyneval(
                    mod_gpu, ctok, fsh_gpu, my_wins, doc_bytes, len(holdout_texts),
                    seq_len=T_final, dyn_chunk=int(args.dyn_chunk),
                    device=device, rank=rank, world=world, use_ddp=use_ddp,
                    smoke_mode=smoke_mode, smoke_force_tta=smoke_force_tta,
                    max_wall_s=max(12.0, 0.42 * per_m_share * cal_reserve_s),
                )
            else:
                dyn_c = {"enabled": False, "lr_head": 0.0, "lr_mlp": 0.0}
                dyn_inf = {"status": "disabled"}
            dyn_cfgs.append(dyn_c)
            dyn_infos.append(dyn_inf)

            ptr_h = None
            ptr_inf = {"enabled": False}
            if args.use_pointer:
                ptr_cand, ptr_inf = fit_session_pointer(
                    mod_gpu, ctok, toks, cats_mmap, offs, tagger,
                    rank=rank, world=world, seed=args.seed + 137 * m_i,
                    holdout=holdout_docs, out="",
                    n_train_iters=int(args.pointer_iters),
                    smoke_mode=smoke_mode,
                    dyn_cfg=dyn_c,
                    head_fisher=fsh_gpu,
                    out_filename="",
                    max_wall_s=max(15.0, 0.58 * per_m_share * cal_reserve_s),
                )
                if float(ptr_inf.get("gain_bpb", 0.0)) >= 0.0 or (smoke_mode and smoke_force_tta):
                    ptr_h = ptr_cand
                    ptr_inf["enabled"] = True
                else:
                    ptr_inf["enabled"] = False
            ptr_heads_cpu.append({k: v.detach().cpu() for k, v in ptr_h.state_dict().items()} if ptr_h is not None else None)
            ptr_infos.append(ptr_inf)
            if rank == 0:
                print(f"[cal m{m_i}] dyn={dyn_inf.get('status')}({dyn_inf.get('best_gain_bpb', 0.0):+.5f}) ptr={ptr_inf}", flush=True)

            member_wrappers.append(
                M._M(mod_gpu, ctok, device, T_final, dyn_cfg=dyn_c, head_fisher=fsh_gpu, pointer=ptr_h, bonus=None)
            )

        if n_members > 1 or args.use_render_bonus:
            chosen_weights, chosen_bonus, ens_info = calibrate_ensemble_and_rendercopy(
                member_wrappers, ctok, my_wins, doc_bytes, len(holdout_texts),
                device=device, rank=rank, world=world, use_ddp=use_ddp,
                use_render_bonus=bool(args.use_render_bonus),
                smoke_mode=smoke_mode, smoke_force_tta=smoke_force_tta,
                max_wall_s=max(15.0, 0.16 * cal_reserve_s),
            )
        else:
            chosen_weights = [1.0 / n_members] * n_members
            chosen_bonus = None
            ens_info = {"weights": chosen_weights, "rendercopy": {"enabled": False}}

        # Stage D: End-to-End Full-Stack Causality Self-Audit (`<= 1e-4`, 10x stricter than judge `1e-3`)
        cau_t = torch.zeros(2, dtype=torch.float64, device=device)
        if rank == 0:
            if n_members == 1:
                member_wrappers[0].bonus = chosen_bonus
                full_wrap = member_wrappers[0]
            else:
                full_wrap = M._EnsembleM(member_wrappers, ctok, device, T_final, weights=chosen_weights, bonus=chosen_bonus)
            cau_diff = verify_full_stack_causality(full_wrap, ctok, T_final)
            strip_code = 0.0
            if not (math.isfinite(cau_diff) and cau_diff <= 1e-4):
                chosen_bonus = None
                if n_members == 1:
                    member_wrappers[0].bonus = None
                else:
                    full_wrap.bonus = None
                cau_diff = verify_full_stack_causality(full_wrap, ctok, T_final)
                strip_code = 1.0
            if not (math.isfinite(cau_diff) and cau_diff <= 1e-4):
                for mw in member_wrappers:
                    mw.dyn_cfg = {"enabled": False, "lr_head": 0.0, "lr_mlp": 0.0}
                dyn_cfgs = [{"enabled": False, "lr_head": 0.0, "lr_mlp": 0.0} for _ in range(n_members)]
                cau_diff = verify_full_stack_causality(full_wrap, ctok, T_final)
                strip_code = 2.0
            cau_t[0] = float(cau_diff)
            cau_t[1] = strip_code
        if use_ddp and world > 1:
            dist.broadcast(cau_t, src=0)
        full_causal_diff = float(cau_t[0].item())
        if int(round(cau_t[1].item())) >= 1:
            chosen_bonus = None
            ens_info["rendercopy"] = {"enabled": False, "reason": "causality_strip"}
        if int(round(cau_t[1].item())) >= 2:
            dyn_cfgs = [{"enabled": False, "lr_head": 0.0, "lr_mlp": 0.0} for _ in range(n_members)]

        cal_wall_s = round(time.perf_counter() - t_cal0, 2)

        # Snapshot CPU state dicts on rank 0 BEFORE tearing down `dist` (`KNOWN_FAILURES.md` #2)
        if rank == 0:
            member_sds_cpu = [
                {k: v.detach().cpu() for k, v in member_wrappers[m_i].model.state_dict().items()}
                for m_i in range(n_members)
            ]
            bonus_sd_cpu = (
                {k: v.detach().cpu() for k, v in chosen_bonus.state_dict().items()}
                if chosen_bonus is not None else None
            )
            save_pkg = {
                "ctok": ctok,
                "tok_src_path": tok_src_path,
                "n_members": n_members,
                "T_final": T_final,
                "member_mcfgs": member_mcfgs,
                "member_sds_cpu": member_sds_cpu,
                "fishers_cpu": [f.cpu() for f in fishers_cpu],
                "ptr_sds_cpu": ptr_heads_cpu,
                "bonus_sd_cpu": bonus_sd_cpu,
                "dyn_cfgs": dyn_cfgs,
                "chosen_weights": chosen_weights,
                "summary": {
                    "members": member_summaries,
                    "total_steps": sum(m["steps"] for m in member_summaries),
                    "total_tokens": sum(m["total_tokens"] for m in member_summaries),
                    "setup_s": round(setup_wall_s, 2),
                    "cal_s": cal_wall_s,
                    "preflight_vram": preflight_reports,
                    "dyn_calibration": dyn_infos,
                    "pointers": ptr_infos,
                    "ensemble": ens_info,
                    "full_stack_causal_max_diff": full_causal_diff,
                    "smem_ce": bool(smem_ok),
                    "triton_trunk": bool(M.TK._HAS_TRITON),
                    "tok_pat": str(args.tok_pat),
                    "conj_stats": tagger.conj_stats,
                    "selection": sel_stats,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }

        del member_wrappers, models_cpu, fishers_cpu, my_wins, doc_bytes
        del cats_mmap, toks, src_toks
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        # Synchronize ranks, clean temp dir, and DESTROY process group BEFORE rank-0 checkpoint disk writes!
        if use_ddp and dist.is_initialized():
            dist.barrier()
        _cleanup_retok_dir(retok_tmp_dir, rank)
        retok_tmp_dir = None
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()

        if rank == 0 and save_pkg is not None:
            t_save0 = time.perf_counter()
            os.makedirs(args.out, exist_ok=True)
            save_pkg["ctok"].save(os.path.join(args.out, "custom_tok.json"))
            n_m_s = save_pkg["n_members"]
            members_cfg_list = []
            for m_i in range(n_m_s):
                w_fn = "model.pt" if n_m_s == 1 else f"member_{m_i}.pt"
                f_fn = "head_fisher.pt" if n_m_s == 1 else f"head_fisher_{m_i}.pt"
                p_fn = "pointer.pt" if n_m_s == 1 else f"pointer_{m_i}.pt"
                torch.save(save_pkg["member_sds_cpu"][m_i], os.path.join(args.out, w_fn))
                torch.save(save_pkg["fishers_cpu"][m_i], os.path.join(args.out, f_fn))
                has_ptr = save_pkg["ptr_sds_cpu"][m_i] is not None
                if has_ptr:
                    torch.save(save_pkg["ptr_sds_cpu"][m_i], os.path.join(args.out, p_fn))
                members_cfg_list.append({
                    "member": m_i,
                    "model": save_pkg["member_mcfgs"][m_i],
                    "weights": w_fn,
                    "dyn_eval": save_pkg["dyn_cfgs"][m_i],
                    "head_fisher": f_fn,
                    "pointer": p_fn if has_ptr else "",
                })

            has_bonus = save_pkg["bonus_sd_cpu"] is not None
            if has_bonus:
                torch.save(save_pkg["bonus_sd_cpu"], os.path.join(args.out, "bonus.pt"))

            save_s = round(time.perf_counter() - t_save0, 2)
            wall_s = round(time.perf_counter() - t_wall0, 2)
            save_pkg["summary"]["save_s"] = save_s
            save_pkg["summary"]["wall_s"] = wall_s

            cfg_out = {
                "seq_len": save_pkg["T_final"],
                "tokenizer_path": save_pkg["tok_src_path"],
                "ensemble_weights": save_pkg["chosen_weights"],
                "bonus_file": "bonus.pt" if has_bonus else "",
                "members": members_cfg_list,
                "model": save_pkg["member_mcfgs"][0],
                "dyn_eval": save_pkg["dyn_cfgs"][0],
                "train_summary": save_pkg["summary"],
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] members={n_m_s} steps={save_pkg['summary']['total_steps']} "
                f"toks={save_pkg['summary']['total_tokens']/1e9:.3f}B cal={cal_wall_s:.1f}s "
                f"save={save_s:.1f}s wall={wall_s:.1f}s weights={save_pkg['chosen_weights']} "
                f"rc={save_pkg['summary']['ensemble'].get('rendercopy')} "
                f"causal_diff={full_causal_diff:.3e}",
                flush=True,
            )
    finally:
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
