"""Group C Scale-and-Merge Flagship (`[C][unlimited]` 6h): Heterogeneous K=2 Pure-Trunk CoreMoE Ensemble.

Merges:
  - Member 0 (`wide_16e`): Wide Looped Inkling-2-CoreMoE (`D=1024, 12L=24v, 1s@1024 + top2/16@1024`,
    `505.34M` phys / `241.10M` active / `1,208.11M` logical)
  - Member 1 (`deep18_8e`): Deep Looped Inkling-2-CoreMoE (`D=896, 18L=30v, 1s@896 + top2/8@896`,
    `338.54M` phys / `251.84M` active / `644.55M` logical; 5 full-32K attention visits)
  - Shared Group B anti-memorization stack (0.000s eval cost): `IsoHomoCopyTikTok` (`V=32,768`),
    `AtomicThink` 9-class tagger, `TM-SARS` + Two-Phase Quality Annealing + Golden-Ratio Cross-Epoch Jitter,
    `RepoSlug-Equiv` (epoch >= 1 exact-length chimeric `/workspace/<org>__<repo>` replacement),
    `RowEq-AdamH` (`head_row_eq`), strict unseen-repo `resolved=1` holdout + seen-train memorization-gap logging
  - Shared Group D fast ops: `ShardedMuonH` (2D + 3D MoE expert Frobenius spheres), dynamic cooldown `beta2 -> 0.985`,
    compile-away `SurfaceEmbedding`, annealed detached-head `TF-MTP-{2,3}`, `1 - sqrt` WSD cooldown,
    Multi-Horizon Frobenius-Sphere SWA/BEMA selection, and 3-scalar unseen-repo probability-mixture calibration.

100% Rule 1 compliant (pure static causal LM trunks; `test_time_adaptation = False`; zero copy/pointer/TTT).
Trains ONLY on `--data` (`/data/train`).
"""
from __future__ import annotations

import os

# Per-rank isolated /tmp JIT caches BEFORE importing torch/triton (prevents 8-rank GPFS lock races)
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
import gzip
import hashlib
import json
import math
import queue
import re
import shutil
import signal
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
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
import lexical as LEX
import model as M
import optim_muonh as OM
import slug_equiv as SE

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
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

# ---------------------------------------------------------------------------------------------- CLI
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seq-len", "--seq_len", dest="seq_len", type=int, default=32768)
    ap.add_argument("--micro-batch", "--micro_batch", dest="micro_batch", type=int, default=1)
    ap.add_argument("--grad-accum", "--grad_accum", dest="grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", "--adam_lr", dest="adam_lr", type=float, default=0.008)
    ap.add_argument("--lr-mult", "--lr_mult", dest="lr_mult", type=float, default=0.85)
    ap.add_argument("--min-lr-frac", type=float, default=0.015)
    ap.add_argument("--cooldown-start", type=float, default=0.55)
    ap.add_argument("--swa-wide-start", type=float, default=0.68)
    ap.add_argument("--swa-start", type=float, default=0.78)
    ap.add_argument("--swa-every", type=int, default=4)
    ap.add_argument("--ctx-warmup", type=int, default=128,
                    help="Interior mid-doc slice warmup tokens masked from CE loss when off > 0")
    ap.add_argument("--beta2-init", type=float, default=0.98)
    ap.add_argument("--beta2-final", type=float, default=0.985)
    ap.add_argument("--moe-bias-lr", type=float, default=0.002)
    ap.add_argument("--moe-bias-max", type=float, default=0.5)
    ap.add_argument("--mtp-weight", type=float, default=0.12)
    ap.add_argument("--use-surface-emb", type=int, default=1)
    ap.add_argument("--use-surf-head", type=int, default=1,
                    help="Compile-away 4-channel SurfHead on lm_head.weight (DualSurface; folds bit-exactly at save)")
    # Ensemble & upgraded Group B anti-memorization controls
    ap.add_argument("--members", type=str, default="deep24_qwen_ve",
                    help="Comma-separated presets: base_8e, wide_16e, deep18_8e, deep24_qwen_ve, deep16_qwen_ve, tiny_wide, tiny_deep, tiny_qwen_ve")
    ap.add_argument("--member-shares", type=str, default="1.0",
                    help="Comma-separated clocked budget shares summing to 1.0")
    ap.add_argument("--head-row-eq", type=float, default=0.25,
                    help="RowEq-AdamH gentle radial norm equilibrium strength on lm_head.weight (0 = off)")
    ap.add_argument("--wd-emb", type=float, default=0.04,
                    help="Decoupled weight decay on embed.weight & untied ve_embeds (0 = off)")
    ap.add_argument("--emb-drop", type=float, default=0.03,
                    help="Annealed embedding output dropout (shut off cleanly before SWA)")
    ap.add_argument("--head-drop", type=float, default=0.03,
                    help="Annealed final hidden-state dropout before lm_head (shut off cleanly before SWA)")
    ap.add_argument("--drop-off-frac", type=float, default=0.85,
                    help="Progress fraction at which emb_drop/head_drop reach 0.0 (clamped <= swa_wide_start)")
    ap.add_argument("--cat-loss-mode", type=str, default="annealed_ctx", choices=("annealed_ctx", "sharp"),
                    help="Category token loss schedule: cooldown-annealed context loss (annealed_ctx) or sharp")
    ap.add_argument("--logit-softcap", type=str, default="auto", choices=("auto", "none", "asym_sigmoid"),
                    help="Override logit softcap mode (auto = use preset default)")
    ap.add_argument("--slug-equiv-prob", type=float, default=0.50,
                    help="RepoSlug-Equiv chimeric slug replacement probability on epoch >= 1 before cooldown")
    ap.add_argument("--vocab", type=int, default=M.CONFIG_WIDE_16E["vocab"])
    ap.add_argument("--checkpoint-loop", type=int, default=1)
    # Data / TM-SARS / tokenizer flags
    ap.add_argument("--fit-docs", type=int, default=3200)
    ap.add_argument("--fit-max-mb", type=float, default=72.0)
    ap.add_argument("--retok-max-s", type=float, default=360.0)
    ap.add_argument("--repo-alpha", type=float, default=0.25)
    ap.add_argument("--dup-alpha", type=float, default=0.35)
    ap.add_argument("--res0-p1", type=float, default=0.85)
    ap.add_argument("--res0-p2", type=float, default=0.35)
    ap.add_argument("--qual-anneal-frac", type=float, default=0.72)
    ap.add_argument("--val-repo-frac", type=float, default=0.025)
    ap.add_argument("--val-windows", type=int, default=160)
    ap.add_argument("--probe-windows", type=int, default=64)
    ap.add_argument("--eval-every-s", type=float, default=900.0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int, default=0)
    ap.add_argument("--max-docs", type=int, default=0,
                    help="Optional cap on source docs for fast local smokes (0 = full corpus)")
    ap.add_argument("--extra-dirs", type=str, default="extra/a,extra/b1,extra/b3,extra/b4",
                    help="Optional Stage-1 extra train dirs under /data/train (comma-separated, or ;-separated per member)")
    ap.add_argument("--extra-stage-frac", type=float, default=0.55,
                    help="Progress fraction where Stage-1 extra mixing ends and Stage-2 100% /data/train cooldown begins")
    ap.add_argument("--extra-mix-prob", type=float, default=0.70,
                    help="Probability of drawing a Stage-1 micro-batch from ExtraStreamBuffer when t_frac < extra_stage_frac")
    ap.add_argument("--extra-resolved-only", type=int, default=1,
                    help="Filter Stage-1 extra sessions to resolved==1 when available (1=on, 0=all)")
    ap.add_argument("--wall-budget", type=float, default=0.0,
                    help="Optional wall-clock budget override in seconds (0 = read NANOTB_TRAIN_SECONDS / budget.json)")
    args, _ = ap.parse_known_args()
    return args


def _resolve_budget_seconds(args) -> float:
    if args.wall_budget > 0:
        return float(args.wall_budget)
    cb = clock.budget_seconds()
    if math.isfinite(cb) and cb > 0:
        return float(cb)
    bjson = os.path.join(HERE, "budget.json")
    if os.path.isfile(bjson):
        try:
            b = float(json.load(open(bjson)).get("seconds", 21600.0))
            if math.isfinite(b) and b > 0:
                return b
        except Exception:
            pass
    return 21600.0


# ----------------------------------------------- async streaming metadata scanner (overlapped with BPE fit/retok)
_META_WORKER_CODE = r"""
import re, sys, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
max_docs = int(sys.argv[4]) if len(sys.argv) > 4 else 0
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')
re_lang = re.compile(rb'"language"\s*:\s*"([^"]*)"')
re_src = re.compile(rb'"task_source"\s*:\s*"([^"]*)"')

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
    try:
        import shutil, subprocess
        if shutil.which("gzip"):
            p = subprocess.Popen(["gzip", "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=4194304)
            try:
                while True:
                    buf = p.stdout.read(4194304)
                    if not buf:
                        break
                    yield buf
            finally:
                p.stdout.close()
                p.wait()
            if p.returncode == 0:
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

rows = []
def emit_hdr(hdr):
    idx = hdr.find(b'"text":')
    if idx > 0:
        hdr = hdr[:idx]
    mr = re_res.search(hdr)
    mk = re_repo.search(hdr) or re_repo2.search(hdr)
    mi = re_inst.search(hdr)
    ml = re_lang.search(hdr)
    ms = re_src.search(hdr)
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    lk = ml.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if ml else ""
    sk = ms.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if ms else ""
    rows.append(f"{rv}\t{rk}\t{ik}\t{lk}\t{sk}\n")

need_hdr = True
hdr_buf = bytearray()
stop_scan = False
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
                if max_docs > 0 and len(rows) >= max_docs:
                    stop_scan = True
                    break
            else:
                rem = 1024 - len(hdr_buf)
                if rem > 0:
                    hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                need_hdr = (len(hdr_buf) < 1024)
                break
        else:
            nl = chunk.find(b"\n", pos)
            if nl >= 0:
                if hdr_buf:
                    emit_hdr(bytes(hdr_buf))
                hdr_buf.clear()
                pos = nl + 1
                need_hdr = True
                if max_docs > 0 and len(rows) >= max_docs:
                    stop_scan = True
                    break
            else:
                break
    if stop_scan:
        break
if hdr_buf and not stop_scan:
    emit_hdr(bytes(hdr_buf))

tmp = out_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    f.writelines(rows)
import os
os.replace(tmp, out_path)
"""


class AsyncMetadataScanner:
    """Streams `(resolved, repo_key, instance_id, language, task_source)` from `sessions.jsonl.gz` in background."""

    def __init__(self, data_dir: str, timeout_s: float = 90.0, max_docs: int = 0):
        self.proc = None
        self.out_path = None
        self.t0 = time.perf_counter()
        cand = None
        for p in (
            os.path.join(data_dir, "sessions.jsonl.gz"),
            os.path.join(os.path.dirname(os.path.abspath(data_dir)), "sessions.jsonl.gz"),
        ):
            if os.path.isfile(p):
                cand = p
                break
        if cand is None:
            return
        fd, out_p = tempfile.mkstemp(prefix="nanotb_meta_", suffix=".tsv")
        os.close(fd)
        self.out_path = out_p
        try:
            self.proc = subprocess.Popen(
                [sys.executable, "-c", _META_WORKER_CODE, cand, out_p, str(float(timeout_s)), str(int(max_docs))],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            self.proc = None

    def collect(self, n_docs: int, max_wait_s: float = 35.0):
        resolved = np.full(n_docs, -1, dtype=np.int8)
        repo_ids = np.arange(n_docs, dtype=np.int32)
        inst_ids = np.arange(n_docs, dtype=np.int32)
        stratum_ids = np.zeros(n_docs, dtype=np.int32)
        info = {"ok": False, "n_rows": 0, "n_repos": n_docs, "n_strata": 1, "n_res1": 0, "n_res0": 0}
        if self.proc is None or self.out_path is None:
            return resolved, repo_ids, inst_ids, stratum_ids, info
        try:
            rc = self.proc.wait(timeout=max(1.0, float(max_wait_s)))
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            rc = -1
        try:
            if rc == 0 and os.path.isfile(self.out_path):
                with open(self.out_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                n_rows = len(lines)
                if n_rows > 0:
                    repo_map: dict[str, int] = {}
                    inst_map: dict[str, int] = {}
                    strat_map: dict[str, int] = {}
                    n_fill = min(n_docs, n_rows)
                    for i in range(n_fill):
                        parts = lines[i].rstrip("\n").split("\t")
                        rv = int(parts[0]) if len(parts) > 0 and parts[0] else -1
                        rk = parts[1] if len(parts) > 1 else ""
                        ik = parts[2] if len(parts) > 2 else ""
                        lk = parts[3] if len(parts) > 3 else ""
                        sk = parts[4] if len(parts) > 4 else ""
                        resolved[i] = rv
                        repo_ids[i] = repo_map.setdefault(rk if rk else f"_anon_{i}", len(repo_map))
                        inst_ids[i] = inst_map.setdefault(ik if ik else f"_inst_{i}", len(inst_map))
                        st_key = f"{lk or 'unk'}|{sk or 'unk'}"
                        stratum_ids[i] = strat_map.setdefault(st_key, len(strat_map))
                    info = {
                        "ok": True,
                        "n_rows": n_rows,
                        "n_repos": len(repo_map),
                        "n_insts": len(inst_map),
                        "n_strata": len(strat_map),
                        "n_res1": int((resolved == 1).sum()),
                        "n_res0": int((resolved == 0).sum()),
                        "scan_s": round(time.perf_counter() - self.t0, 2),
                    }
        finally:
            try:
                if os.path.isfile(self.out_path):
                    os.unlink(self.out_path)
            except OSError:
                pass
        return resolved, repo_ids, inst_ids, stratum_ids, info


# -------------------------------------------------------------------------------- source data & CopyTikTok fit
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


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
        self._pa = None
        self._pa_pb = None
        try:
            import pyarrow as _pa
            self._pa = _pa
            self._pa_pb = _pa.array(pb, type=_pa.large_binary())
        except Exception:
            self._pa = None
            self._pa_pb = None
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
        if self._pa_pb is not None:
            pa = self._pa
            sl = np.ascontiguousarray(toks[lo:hi], dtype=np.uint32)
            arr = self._pa_pb.take(pa.Array.from_buffers(pa.uint32(), len(sl), [None, pa.py_buffer(sl)]))
            _, offsets, data = arr.buffers()
            if data is None or offsets is None:
                return "", has_bos, has_eos
            end = int(np.frombuffer(offsets, dtype=np.int64, count=len(sl) + 1)[-1])
            return str(memoryview(data)[:end], "utf-8", "replace"), has_bos, has_eos
        pb = self.pb
        raw_b = b"".join(map(pb.__getitem__, toks[lo:hi].tolist()))
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


def load_source_corpus(data_dir: str):
    """Loads source uint32 token stream and [N_docs, 2] document offsets from `--data` (train ONLY)."""
    for sub in ("", "train"):
        d = os.path.join(data_dir, sub) if sub else data_dir
        tbin = os.path.join(d, "tokens.bin")
        if os.path.isfile(tbin):
            meta_p = os.path.join(d, "meta.json")
            dtype = np.uint32
            if os.path.isfile(meta_p):
                md = json.load(open(meta_p))
                if md.get("dtype") == "uint16":
                    dtype = np.uint16
            toks = np.memmap(tbin, dtype=dtype, mode="r")
            didx_p = os.path.join(d, "offsets.npy")
            if not os.path.isfile(didx_p):
                didx_p = os.path.join(d, "doc_idx.npy")
            if os.path.isfile(didx_p):
                didx = np.load(didx_p)
                if didx.ndim == 2 and didx.shape[1] == 2:
                    offs = didx.astype(np.int64)
                else:
                    d1 = didx.astype(np.int64)
                    if d1[0] != 0:
                        d1 = np.concatenate([[0], d1])
                    if d1[-1] != len(toks):
                        d1 = np.concatenate([d1, [len(toks)]])
                    offs = np.stack([d1[:-1], d1[1:]], axis=1)
            else:
                # Fallback: split by EOS or fixed 32K chunks
                eos_pos = np.flatnonzero(toks == M.EOS_ID)
                if len(eos_pos) > 0:
                    ends = eos_pos + 1
                    if ends[-1] < len(toks):
                        ends = np.concatenate([ends, [len(toks)]])
                    starts = np.concatenate([[0], ends[:-1]])
                    offs = np.stack([starts, ends], axis=1)
                else:
                    step = min(32768, max(1, len(toks)))
                    starts = np.arange(0, len(toks), step, dtype=np.int64)
                    ends = np.minimum(starts + step, len(toks))
                    offs = np.stack([starts, ends], axis=1)
            return toks, offs, d
    raise FileNotFoundError(f"tokens.bin not found under {data_dir}")


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_hash_str(s: str) -> int:
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(s[:32768]):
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
    max_mb: float = 72.0,
    slice_toks: int = 4096,
    tc_frac: float = 0.10,
) -> M.CopyTikTok:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    n_avail = len(src_offs)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)
    raw_budget = int(max(4.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(512, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2)))
    if cand_n < n_avail:
        cand_idxs = rng.choice(n_avail, size=cand_n, replace=False).tolist()
    else:
        cand_idxs = list(range(n_avail))
        rng.shuffle(cand_idxs)

    texts, overflow, seen_repos = [], [], set()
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
        pre_tokenizers.Split(Regex(M.ISO_HOMO_COPY_BPE_PAT), behavior="isolated", invert=False),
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
        pat_str=M.ISO_HOMO_COPY_BPE_PAT,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
    )
    for s in texts[:min(6, len(texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip failed"
    return ctok


# ---------------------------------------------- Group-D AtomicThink-upgraded 9-class role & copy-source tagger
class FastToolArgsTagger:
    """9-category token tagger (`0..8`) with Group-D `AtomicThink` fast skip (sr-56/span-role-tagger).

    Categories:
      0: tool_dead   1: sys         2: user        3: think_dead  4: reply
      5: tc_shell    6: args_synth  7: args_copy   8: copy_src
    """

    def __init__(self, tok: M.CopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.nl_id = tok.token_to_id("\n")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        _, _, canon_lut, _ = M.build_transducer_conjugate_tables(tok, tok.vocab_size)
        self.canon_lut = canon_lut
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

    def tag_doc(self, ids_arr: np.ndarray) -> np.ndarray:
        n_ids = len(ids_arr)
        if n_ids == 0:
            return np.zeros(0, dtype=np.uint8)
        if not self.enabled:
            return np.full(n_ids, 6, dtype=np.uint8)

        sh_positions = np.flatnonzero(ids_arr == self.sh_id)
        eots = np.flatnonzero(ids_arr == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(n_ids, 6, dtype=np.uint8)

        full_cat = np.zeros(n_ids, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        t_open, t_close, nl_id = self.think_open, self.think_close, self.nl_id
        eot_ptr = 0

        for p_raw in sh_positions:
            p = int(p_raw)
            if p >= n_ids:
                break
            if self._match_role(ids_arr, p, self.asst_ids, eh):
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
                loc_cat = np.full(q - c_start + 1, 4, dtype=np.uint8)

                if body_end > c_start:
                    body_ids = ids_arr[c_start:body_end]
                    body_cat = loc_cat[:len(body_ids)]
                    # Group-D AtomicThink fast skip: skip b"".join over <think>...</think> when atomic
                    tok_skip = 0
                    if t_open is not None and t_close is not None:
                        k0 = 1 if (len(body_ids) > 0 and nl_id is not None and int(body_ids[0]) == nl_id) else 0
                        if k0 < len(body_ids) and int(body_ids[k0]) == t_open:
                            rel_closes = np.flatnonzero(body_ids[k0 + 1:] == t_close)
                            if len(rel_closes) > 0:
                                tok_skip = k0 + 1 + int(rel_closes[0]) + 1
                                body_cat[:tok_skip] = 3
                            else:
                                body_cat[:] = 3
                                tok_skip = len(body_ids)

                    rem_ids = body_ids[tok_skip:]
                    if len(rem_ids) > 0:
                        b_raw = b"".join(pb[int(t)] for t in rem_ids)
                        lens = pb_lens[rem_ids]
                        ends = np.cumsum(lens, dtype=np.int64)
                        last_b = ends - 1
                        valid_tok = lens > 0
                        pos = 0
                        if tok_skip == 0:
                            if b_raw.startswith(b"\n"):
                                pos = 1
                            if b_raw.startswith(b"<think>", pos):
                                mt = THINK_B.match(b_raw, pos)
                                pos = mt.end() if mt else len(b_raw)
                                rem_cat = body_cat[tok_skip:]
                                rem_cat[valid_tok & (last_b < pos)] = 3
                        rem_cat = body_cat[tok_skip:]
                        is_sc = valid_tok & (last_b >= pos)
                        if b"<tool_call>" in b_raw[pos:]:
                            tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]
                            arg_spans = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(b_raw, pos)]
                            if tc_spans:
                                ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                                te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                                jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                                is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                                rem_cat[is_tc] = 5
                            if arg_spans:
                                s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                                e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                                j = np.searchsorted(s_arr, last_b, side="right") - 1
                                is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                                rem_cat[is_arg] = 6
                full_cat[c_start:q + 1] = loc_cat

            elif self._match_role(ids_arr, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 2

            elif self._match_role(ids_arr, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 1

        # Escape-aware canonicalized 2-gram prequential split (6=synth vs 7=copy) + hindsight copy_src (8)
        arg_pos = np.flatnonzero(full_cat == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            canon_ids = self.canon_lut[ids_arr.astype(np.int64)]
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
            src_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_mask[valid_qc] = True
                src_mask[valid_qc + 1] = True
            full_cat[src_mask & ((full_cat == 0) | (full_cat == 3))] = 8
        return full_cat


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 3.0) + (2 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_exp04_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_exp04_")


def retok_and_tag_parallel(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    ctok: M.CopyTikTok,
    tagger: FastToolArgsTagger,
    args,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Fused 1-pass parallel retokenization + 9-class tagging across all DDP ranks into shared memmaps."""
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    if rank == 0:
        try:
            if getattr(args, "max_docs", 0) > 0:
                n_use = min(n_total, int(args.max_docs))
            elif 0 < args.max_steps <= 24 and args.seq_len < 8192:
                n_use = min(n_total, max(96, args.max_steps * args.micro_batch * args.grad_accum * 8))
            else:
                cal_n = min(n_total, 24)
                cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
                cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
                cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
                tc0 = time.perf_counter()
                ctok.encode_batch_numpy(cal_texts, num_threads=threads_per_rank)
                tc = max(1e-3, time.perf_counter() - tc0)
                cal_mb_s = (cal_bytes / 1e6) / tc
                est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
                est_wall_s = est_total_mb / max(0.5, cal_mb_s * world * 0.75)
                if est_wall_s <= args.retok_max_s:
                    n_use = n_total
                else:
                    frac = max(0.60, min(1.0, args.retok_max_s / est_wall_s))
                    n_use = min(n_total, max(1, int(round(n_total * frac))))
            est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
            tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
            meta = ["ok", tmp_dir, int(n_use)]
        except Exception as e:
            traceback.print_exc()
            meta = ["err", repr(e), 0]
    else:
        meta = [None, None, 0]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[0] != "ok":
        raise RuntimeError(f"retok_and_tag_parallel rank-0 setup failed: {meta[1]}")
    tmp_dir, n_use = meta[1], int(meta[2])

    doc_indices = (
        np.linspace(0, n_total - 1, n_use, dtype=np.int64)
        if n_use < n_total
        else np.arange(n_total, dtype=np.int64)
    )
    bounds = np.linspace(0, len(doc_indices), world + 1, dtype=np.int64)
    my_docs = doc_indices[bounds[rank]:bounds[rank + 1]]

    tok_shard = os.path.join(tmp_dir, f"tok_{rank}.u16")
    cat_shard = os.path.join(tmp_dir, f"cat_{rank}.u8")
    my_lens = []
    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    bs_enc = 64

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=threads_per_rank) as _enc_pool, \
            open(tok_shard, "wb") as f_tok, open(cat_shard, "wb") as f_cat:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = my_docs[i0:i0 + bs_enc]
            texts, flags = [], []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                texts.append(s)
                flags.append((hb, he))
            enc_list = ctok.encode_batch_numpy(texts, num_threads=threads_per_rank, executor=_enc_pool)
            tok_parts, cat_parts = [], []
            for ids, (hb, he) in zip(enc_list, flags):
                n_ids_i = int(len(ids))
                n_i = n_ids_i + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if n_ids_i > 0:
                    arr[pos:pos + n_ids_i] = ids
                    pos += n_ids_i
                if he:
                    arr[pos] = eos_id
                cats = tagger.tag_doc(arr[:-1] if he else arr)
                if he:
                    cats_full = np.empty(n_i, dtype=np.uint8)
                    cats_full[:-1] = cats
                    cats_full[-1] = 0
                else:
                    cats_full = cats
                tok_parts.append(arr)
                cat_parts.append(cats_full)
                my_lens.append(n_i)
            if tok_parts:
                f_tok.write(np.concatenate(tok_parts).tobytes())
                f_cat.write(np.concatenate(cat_parts).tobytes())

    if use_ddp:
        all_lens = [None] * world
        dist.all_gather_object(all_lens, my_lens)
    else:
        all_lens = [my_lens]

    shard_toks = [int(sum(ls)) for ls in all_lens]
    total_toks = sum(shard_toks)
    merged_tok = os.path.join(tmp_dir, "merged.u16")
    merged_cat = os.path.join(tmp_dir, "merged_cats.u8")

    trunc_err = [None]
    if rank == 0:
        try:
            with open(merged_tok, "wb") as f_m:
                f_m.truncate(total_toks * 2)
            with open(merged_cat, "wb") as f_c:
                f_c.truncate(total_toks)
        except Exception as e:
            traceback.print_exc()
            trunc_err[0] = repr(e)
    if use_ddp:
        dist.broadcast_object_list(trunc_err, src=0)
    if trunc_err[0] is not None:
        raise RuntimeError(f"retok_and_tag_parallel merge allocation failed: {trunc_err[0]}")

    tok_off = sum(shard_toks[:rank]) * 2
    cat_off = sum(shard_toks[:rank])
    if shard_toks[rank] > 0:
        for src_p, dst_p, byte_off in ((tok_shard, merged_tok, tok_off), (cat_shard, merged_cat, cat_off)):
            fd_out = os.open(dst_p, os.O_WRONLY)
            try:
                with open(src_p, "rb") as f_in:
                    cur = byte_off
                    while True:
                        buf = f_in.read(16 << 20)
                        if not buf:
                            break
                        os.pwrite(fd_out, buf, cur)
                        cur += len(buf)
            finally:
                os.close(fd_out)
    for p_rm in (tok_shard, cat_shard):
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
    new_toks = np.memmap(merged_tok, dtype=np.uint16, mode="r", shape=(total_toks,))
    new_cats = np.memmap(merged_cat, dtype=np.uint8, mode="r", shape=(total_toks,))
    return new_toks, new_cats, new_offs, doc_indices, tmp_dir, round(time.perf_counter() - t0, 2)


# -------------------------------------------- Group-B TM-SARS + Adaptive Multi-Window Golden-Ratio Jitter Loader
class TMSARSLoader:
    """Task-Matched Stratum-Balanced Anti-Memorization Repo Sampler with Adaptive Multi-Window Golden-Ratio Jitter."""

    PHI = 0.6180339887498949

    def __init__(
        self,
        toks: np.ndarray,
        cats: np.ndarray,
        offs: np.ndarray,
        train_docs: np.ndarray,
        resolved: np.ndarray,
        repo_ids: np.ndarray,
        inst_ids: np.ndarray,
        stratum_ids: np.ndarray,
        seq_len: int,
        micro_batch: int,
        eos_id: int,
        repo_alpha: float,
        dup_alpha: float,
        res0_p1: float,
        res0_p2: float,
        seed: int,
        rank: int,
        world: int,
        slug_equiv: SE.RepoSlugEquiv | None = None,
        slug_equiv_prob: float = 0.0,
        ctx_warmup: int = 1024,
    ):
        self.toks = toks
        self.cats = cats
        self.offs = offs
        self.train_docs = np.asarray(train_docs, dtype=np.int64)
        self.T = int(seq_len)
        self.B = int(micro_batch)
        self.eos_id = int(eos_id)
        self.rng = np.random.default_rng(seed + 9973 * (rank + 1) + 17 * world)
        self.slug_equiv = slug_equiv
        self.slug_equiv_prob = float(slug_equiv_prob)
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.slug_replacements = 0

        # Build two sampling CDFs: Phase 1 (diverse) and Phase 2 (quality-annealed toward resolved=1)
        self.cdf_p1 = self._build_cdf(resolved, repo_ids, inst_ids, stratum_ids, repo_alpha, dup_alpha, res0_p1)
        self.cdf_p2 = self._build_cdf(resolved, repo_ids, inst_ids, stratum_ids, repo_alpha, dup_alpha, res0_p2)
        self.visits = np.zeros(len(self.train_docs), dtype=np.int32)

    def _build_cdf(self, resolved, repo_ids, inst_ids, stratum_ids, repo_alpha, dup_alpha, res0_rel):
        td = self.train_docs
        n = len(td)
        if n == 0:
            return np.ones(1, dtype=np.float64)
        res = resolved[td]
        rep = repo_ids[td]
        ins = inst_ids[td]
        st = stratum_ids[td]

        # Target stratum shares = resolved=1 share per stratum (fallback to uniform doc count if no res1)
        n_strata = int(st.max()) + 1 if len(st) else 1
        res1_mask = (res == 1)
        if res1_mask.sum() >= 16:
            st_counts = np.bincount(st[res1_mask], minlength=n_strata).astype(np.float64)
        else:
            st_counts = np.bincount(st, minlength=n_strata).astype(np.float64)
        st_shares = st_counts / max(1.0, st_counts.sum())

        # Within-stratum anti-memorization weights (repo_alpha + instance dedup + resolution quality)
        _, rep_inv, rep_cnt = np.unique(rep, return_inverse=True, return_counts=True)
        _, ins_inv, ins_cnt = np.unique(ins, return_inverse=True, return_counts=True)
        w_repo = np.power(rep_cnt[rep_inv].astype(np.float64), float(repo_alpha) - 1.0)
        w_inst = np.power(ins_cnt[ins_inv].astype(np.float64), float(dup_alpha) - 1.0)
        w_res = np.where(res == 1, 1.0, float(res0_rel))
        # Token-length fairness weight: eliminates 2.96x short-doc over-repetition & >64K starvation (0.99x ratio)
        doc_lens = (self.offs[td, 1] - self.offs[td, 0]).astype(np.float64)
        w_len = np.clip(0.95 * doc_lens / float(max(1, self.T)), 0.85, 5.0)
        base_w = w_repo * w_inst * w_res * w_len

        # Normalize within each stratum to match target stratum share
        w = np.zeros(n, dtype=np.float64)
        for s_id in range(n_strata):
            if st_shares[s_id] <= 0:
                continue
            m = (st == s_id)
            tot_s = base_w[m].sum()
            if tot_s > 0:
                w[m] = base_w[m] * (st_shares[s_id] / tot_s)
        tot = w.sum()
        if tot <= 0:
            w = np.full(n, 1.0 / n, dtype=np.float64)
        else:
            w /= tot
        cdf = np.cumsum(w)
        cdf[-1] = 1.0
        return cdf

    def _draw_local_idx(self, phase2: bool) -> int:
        cdf = self.cdf_p2 if phase2 else self.cdf_p1
        u = float(self.rng.random())
        return int(min(len(self.train_docs) - 1, np.searchsorted(cdf, u)))

    def next_batch(self, phase2: bool, device: torch.device, allow_slug_equiv: bool = False):
        B, T = self.B, self.T
        ids_np = np.empty((B, T), dtype=np.int64)
        cats_np = np.empty((B, T), dtype=np.uint8)
        warm_np = np.zeros((B, T), dtype=bool)
        use_se = bool(allow_slug_equiv and self.slug_equiv is not None and self.slug_equiv_prob > 0.0)
        cw = self.ctx_warmup
        for b in range(B):
            pos = 0
            while pos < T:
                loc = self._draw_local_idx(phase2)
                d_idx = int(self.train_docs[loc])
                s0, s1 = int(self.offs[d_idx, 0]), int(self.offs[d_idx, 1])
                L = s1 - s0
                if L <= 1:
                    continue
                k_vis = int(self.visits[loc])
                self.visits[loc] = k_vis + 1
                rem = T - pos
                seg_a = pos
                off = 0
                if L <= rem:
                    epoch_idx = k_vis
                    ids_np[b, pos:pos + L] = self.toks[s0:s1]
                    cats_np[b, pos:pos + L] = self.cats[s0:s1]
                    if ids_np[b, pos + L - 1] != self.eos_id and (pos + L) < T:
                        # Ensure clean document separation if doc lacked trailing EOS
                        ids_np[b, pos + L - 1] = self.eos_id
                    pos += L
                elif pos == 0:
                    # Adaptive Multi-Window Tiling + Golden-Ratio Cross-Epoch Offset Jitter
                    span = L - T
                    n_tiles = max(1, (L + T - 1) // T)
                    tile_idx = k_vis % n_tiles
                    epoch_idx = k_vis // n_tiles
                    if epoch_idx == 0:
                        if n_tiles == 1:
                            off = 0
                        elif tile_idx == n_tiles - 1:
                            off = span  # exact tail coverage on visit 0
                        else:
                            off = int(round((tile_idx / float(n_tiles - 1)) * span))
                    else:
                        base_frac = (tile_idx / float(max(1, n_tiles))) + (epoch_idx * self.PHI)
                        off = int((base_frac % 1.0) * span)
                    ids_np[b, :T] = self.toks[s0 + off:s0 + off + T]
                    cats_np[b, :T] = self.cats[s0 + off:s0 + off + T]
                    pos = T
                else:
                    # Pack tail (first residual hit) or golden-jittered interior slice into remaining slot
                    span_r = L - rem
                    n_tiles = max(1, (L + T - 1) // T)
                    epoch_idx = k_vis // n_tiles
                    if k_vis == 0:
                        off = span_r
                    else:
                        off = int(((k_vis * self.PHI) % 1.0) * span_r)
                    ids_np[b, pos:T] = self.toks[s0 + off:s0 + off + rem]
                    cats_np[b, pos:T] = self.cats[s0 + off:s0 + off + rem]
                    pos = T
                if off > 0 and cw > 0:
                    seg_len = pos - seg_a
                    w_len_i = min(cw, seg_len // 4)
                    if w_len_i > 0:
                        warm_np[b, seg_a:seg_a + w_len_i] = True
                if use_se and epoch_idx >= 1 and float(self.rng.random()) < self.slug_equiv_prob:
                    self.slug_replacements += self.slug_equiv.apply_inplace(ids_np[b, seg_a:pos], d_idx, self.rng)

        ids_2d = torch.from_numpy(ids_np)
        cu, mx = M.doc_boundaries(ids_2d, self.eos_id)
        cats_2d = torch.from_numpy(cats_np)
        warm_2d = torch.from_numpy(warm_np)
        return (
            ids_2d.to(device, non_blocking=True),
            cats_2d.to(device, non_blocking=True),
            warm_2d.to(device, non_blocking=True),
            cu.to(device, non_blocking=True),
            mx,
        )


def _resolve_member_extra_files(extra_dirs_arg: str, m_idx: int, data_root: str) -> list[str]:
    """Resolve Stage-1 extra `sessions.jsonl.gz` files strictly inside `data_root` (`/data/train`)."""
    spec = (extra_dirs_arg or "").strip()
    if not spec:
        return []
    parts = [p.strip() for p in spec.split(";")]
    my_spec = parts[m_idx] if m_idx < len(parts) else parts[-1]
    if not my_spec:
        return []
    root_real = os.path.realpath(data_root)
    files: list[str] = []
    for raw in my_spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if not os.path.isabs(tok):
            cand = os.path.join(root_real, tok)
        else:
            cand = tok
        if os.path.isdir(cand):
            cand = os.path.join(cand, "sessions.jsonl.gz")
        if not os.path.isfile(cand):
            continue
        real_p = os.path.realpath(cand)
        if not (real_p == root_real or real_p.startswith(root_real + os.sep)):
            raise ValueError(f"Refusing extra path outside data_root ({root_real}): {real_p}")
        files.append(real_p)
    return files


class ExtraStreamBuffer:
    """Zero-stall per-rank background streamer for Stage-1 `/data/train/extra/` sessions.

    Decompresses, encodes with `CopyTikTok`, tags with `FastToolArgsTagger`, and packs `(B, T)` windows
    in a tiny daemon thread (`~5 MB` RAM, `0.0 s` setup time, `0.0 s` GPU wait via non-blocking `try_next_batch`).
    """

    def __init__(
        self,
        files: list[str],
        ctok: M.CopyTikTok,
        tagger: FastToolArgsTagger,
        seq_len: int,
        micro_batch: int,
        ctx_warmup: int,
        resolved_only: bool,
        seed: int,
        rank: int,
        world: int,
        max_queue: int = 24,
    ):
        self.files = list(files)
        self.ctok = ctok
        self.tagger = tagger
        self.T = int(seq_len)
        self.B = int(micro_batch)
        self.eos_id = int(ctok.eos_id)
        self.bos_id = int(ctok.bos_id)
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.resolved_only = bool(resolved_only)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.rng = np.random.default_rng(int(seed) + 7919 * (self.rank + 1) + 31 * self.world)
        self._q: queue.Queue = queue.Queue(maxsize=max(4, int(max_queue)))
        self._stop = threading.Event()
        self.batches_served = 0
        self.docs_encoded = 0
        self._thread = threading.Thread(target=self._run, name=f"extra_stream_r{self.rank}", daemon=True)
        self._thread.start()

    def _put_batch(self, ids_np: np.ndarray, cats_np: np.ndarray, warm_np: np.ndarray) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put((ids_np, cats_np, warm_np), timeout=0.25)
                return True
            except queue.Full:
                continue
        return False

    def _encode_doc_chunk(self, texts: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
        cleaned = []
        for s in texts:
            if s.startswith("<|begin_of_text|>"):
                s = s[len("<|begin_of_text|>"):]
            if s.endswith("<|end_of_text|>"):
                s = s[:-len("<|end_of_text|>")]
            cleaned.append(s)
        enc_list = self.ctok.encode_batch_numpy(cleaned, num_threads=2)
        out = []
        bos_id, eos_id = self.bos_id, self.eos_id
        for ids in enc_list:
            n_ids = int(len(ids))
            if n_ids <= 2:
                continue
            n_full = n_ids + 2
            arr = np.empty(n_full, dtype=np.int64)
            arr[0] = bos_id
            arr[1:1 + n_ids] = ids
            arr[-1] = eos_id
            cats = self.tagger.tag_doc(arr[:-1])
            cats_full = np.empty(n_full, dtype=np.uint8)
            cats_full[:-1] = cats
            cats_full[-1] = 0
            out.append((arr, cats_full))
        return out

    def _run(self):
        B, T, cw = self.B, self.T, self.ctx_warmup
        ids_np = np.empty((B, T), dtype=np.int64)
        cats_np = np.empty((B, T), dtype=np.uint8)
        warm_np = np.zeros((B, T), dtype=bool)
        b_idx = 0
        pos = 0
        file_order = list(self.files)
        try:
            while not self._stop.is_set():
                self.rng.shuffle(file_order)
                for fpath in file_order:
                    if self._stop.is_set():
                        break
                    text_buf: list[str] = []
                    seen_f = 0
                    kept_f = 0
                    res_filter = self.resolved_only
                    try:
                        with gzip.open(fpath, "rt", encoding="utf-8", errors="ignore") as fp:
                            for line_idx, line in enumerate(fp):
                                if self._stop.is_set():
                                    break
                                if (line_idx % self.world) != self.rank:
                                    continue
                                try:
                                    rec = json.loads(line)
                                except Exception:
                                    continue
                                seen_f += 1
                                if res_filter:
                                    rv = rec.get("resolved", -1)
                                    if rv not in (1, True):
                                        if seen_f >= 128 and kept_f == 0:
                                            res_filter = False
                                        else:
                                            continue
                                txt = rec.get("text")
                                if not isinstance(txt, str) or len(txt) < 64:
                                    continue
                                kept_f += 1
                                text_buf.append(txt)
                                if len(text_buf) >= 8:
                                    docs = self._encode_doc_chunk(text_buf)
                                    text_buf.clear()
                                    for d_ids, d_cats in docs:
                                        if self._stop.is_set():
                                            break
                                        self.docs_encoded += 1
                                        L = len(d_ids)
                                        # Tile long docs or pack short docs identically to TMSARSLoader
                                        d_off = 0
                                        while d_off < L and not self._stop.is_set():
                                            rem = T - pos
                                            take = min(L - d_off, rem)
                                            seg_a = pos
                                            ids_np[b_idx, pos:pos + take] = d_ids[d_off:d_off + take]
                                            cats_np[b_idx, pos:pos + take] = d_cats[d_off:d_off + take]
                                            if d_off > 0 and cw > 0:
                                                w_len_i = min(cw, take // 4)
                                                if w_len_i > 0:
                                                    warm_np[b_idx, seg_a:seg_a + w_len_i] = True
                                            pos += take
                                            d_off += take
                                            if pos >= T:
                                                b_idx += 1
                                                pos = 0
                                                if b_idx >= B:
                                                    if not self._put_batch(ids_np, cats_np, warm_np):
                                                        return
                                                    ids_np = np.empty((B, T), dtype=np.int64)
                                                    cats_np = np.empty((B, T), dtype=np.uint8)
                                                    warm_np = np.zeros((B, T), dtype=bool)
                                                    b_idx = 0
                                            # Don't spend more than 2 tiles on a single ultra-long doc; always isolate with eos_id
                                            if d_off >= 2 * T:
                                                if pos > 0:
                                                    ids_np[b_idx, pos - 1] = self.eos_id
                                                    cats_np[b_idx, pos - 1] = 0
                                                break
                    except Exception:
                        continue
        except Exception:
            pass

    def try_next_batch(self, device: torch.device):
        if self._stop.is_set():
            return None
        try:
            ids_np, cats_np, warm_np = self._q.get_nowait()
        except queue.Empty:
            return None
        self.batches_served += 1
        ids_2d = torch.from_numpy(ids_np)
        cu, mx = M.doc_boundaries(ids_2d, self.eos_id)
        cats_2d = torch.from_numpy(cats_np)
        warm_2d = torch.from_numpy(warm_np)
        return (
            ids_2d.to(device, non_blocking=True),
            cats_2d.to(device, non_blocking=True),
            warm_2d.to(device, non_blocking=True),
            cu.to(device, non_blocking=True),
            mx,
        )

    def close(self):
        self._stop.set()
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)


def build_holdout_windows(
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    doc_ids: np.ndarray,
    seq_len: int,
    max_windows: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build deterministic tail-aligned evaluation windows `(ids[T], cats[T])` from `doc_ids`."""
    T = int(seq_len)
    windows: list[tuple[np.ndarray, np.ndarray]] = []
    if len(doc_ids) == 0 or max_windows <= 0:
        return windows
    cur_i = []
    cur_c = []
    cur_len = 0
    for d in doc_ids:
        s0, s1 = int(offs[d, 0]), int(offs[d, 1])
        L = s1 - s0
        if L <= 4:
            continue
        if L >= T:
            # Take tail window (richest in final tool_args & resolution)
            off = L - T
            windows.append((
                np.array(toks[s0 + off:s0 + off + T], dtype=np.int64, copy=True),
                np.array(cats[s0 + off:s0 + off + T], dtype=np.uint8, copy=True),
            ))
            if len(windows) >= max_windows:
                break
        else:
            cur_i.append(np.array(toks[s0:s1], dtype=np.int64, copy=True))
            cur_c.append(np.array(cats[s0:s1], dtype=np.uint8, copy=True))
            cur_len += L
            if cur_len >= T:
                cat_i = np.concatenate(cur_i)[:T].copy()
                cat_c = np.concatenate(cur_c)[:T].copy()
                windows.append((cat_i, cat_c))
                cur_i, cur_c, cur_len = [], [], 0
                if len(windows) >= max_windows:
                    break
    return windows


# --------------------------------------------------------------------------------- ChunkedCE & Detached-Head TF-MTP
class ChunkedCE(torch.autograd.Function):
    """Memory-lean chunked cross-entropy with exact optional Asymmetric Sigmoid Logit Softcap."""

    @staticmethod
    def forward(ctx, h, W32, tgt, w, chunk: int, gW_accum: torch.Tensor, grad_scale: float, softcap_mode: str = "none"):
        W = W32.to(torch.bfloat16)
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        N, D = h.shape
        gh = torch.empty((N, D), dtype=torch.bfloat16, device=h.device)
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        gs = float(grad_scale)
        use_asym = (softcap_mode == "asym_sigmoid")
        sc_slope = 23.0 / 7.5
        for i in range(0, N, chunk):
            hi = h[i:i + chunk]
            ti = tgt[i:i + chunk]
            wi = w[i:i + chunk]
            raw = (hi @ W.t()).float()
            if use_asym:
                sig = torch.sigmoid((raw + 5.0) * (1.0 / 7.5))
                lg = 23.0 * sig
            else:
                lg = raw
            lse = torch.logsumexp(lg, dim=-1)
            loss += ((lse - lg.gather(1, ti[:, None]).squeeze(1)) * wi).sum()
            p = torch.exp(lg - lse[:, None])
            p.scatter_add_(1, ti[:, None], torch.full((ti.shape[0], 1), -1.0, device=h.device, dtype=torch.float32))
            if use_asym:
                p.mul_(sc_slope * sig * (1.0 - sig))
            gi = (p * (wi * inv_n)[:, None]).to(torch.bfloat16)
            gW_accum.add_((gi.t() @ hi).float(), alpha=gs)
            gh[i:i + chunk] = gi @ W
        ctx.save_for_backward(gh)
        return loss * inv_n

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return gh * go.to(gh.dtype), None, None, None, None, None, None, None


class DetachedMTPHeads(nn.Module):
    """Training-only lightweight residual `TF-MTP-{2,3}` heads sharing detached `lm_head.weight` (0 inference params)."""

    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.proj2 = nn.Linear(hidden, hidden, bias=False)
        self.proj3 = nn.Linear(hidden, hidden, bias=False)
        self.reset_parameters(42)

    @torch.no_grad()
    def reset_parameters(self, seed: int):
        g = torch.Generator(device=self.proj2.weight.device).manual_seed(seed + 777)
        nn.init.trunc_normal_(self.proj2.weight, 0.0, 0.02, -0.06, 0.06, generator=g)
        nn.init.trunc_normal_(self.proj3.weight, 0.0, 0.02, -0.06, 0.06, generator=g)

    def loss(
        self,
        h: torch.Tensor,
        W_det_bf16: torch.Tensor,
        ids_2d: torch.Tensor,
        cats_2d: torch.Tensor,
        eos_id: int,
        softcap_mode: str = "none",
    ) -> torch.Tensor:
        B, T = ids_2d.shape
        if T <= 4:
            return h.new_zeros((), dtype=torch.float32)
        h3 = h.view(B, T, -1)
        # Same-document mask: disallow crossing EOS
        is_eos = (ids_2d == eos_id)
        doc_id = is_eos.int().cumsum(dim=1) - is_eos.int()
        # Focus MTP strictly on assistant / tool_args tokens (cats 4..7)
        m2 = (cats_2d[:, :-2] >= 4) & (cats_2d[:, :-2] <= 7) & (doc_id[:, :-2] == doc_id[:, 2:])
        m3 = (cats_2d[:, :-3] >= 4) & (cats_2d[:, :-3] <= 7) & (doc_id[:, :-3] == doc_id[:, 3:])

        tot = h.new_zeros((), dtype=torch.float32)
        w_sum = 0.0
        for weight, mask, shift, proj in ((0.6, m2, 2, self.proj2), (0.4, m3, 3, self.proj3)):
            idx = torch.nonzero(mask.reshape(-1), as_tuple=False).flatten()
            if idx.numel() == 0:
                continue
            # Cap at 4096 tokens per micro-batch for predictable <3% compute overhead
            if idx.numel() > 4096:
                step_s = max(1, idx.numel() // 4096)
                idx = idx[::step_s][:4096]
            h_src = h3[:, :-shift, :].reshape(-1, h3.shape[-1]).index_select(0, idx)
            tgt = ids_2d[:, shift:].reshape(-1).index_select(0, idx)
            hn = M.unweighted_rms_norm_f32(h_src, self.eps).to(torch.bfloat16)
            hp = (h_src.float() + F.linear(hn, proj.weight.to(torch.bfloat16)).float()).to(torch.bfloat16)
            # Chunked CE over at most 2048 rows to keep peak VRAM tiny
            l_acc = h.new_zeros((), dtype=torch.float32)
            for j in range(0, hp.shape[0], 2048):
                lg = (hp[j:j + 2048] @ W_det_bf16.t()).float()
                if softcap_mode and softcap_mode != "none":
                    lg = M.apply_logit_softcap(lg, softcap_mode)
                l_acc = l_acc + F.cross_entropy(lg, tgt[j:j + 2048], reduction="sum")
            tot = tot + weight * (l_acc / float(hp.shape[0]))
            w_sum += weight
        return tot / max(1e-6, w_sum) if w_sum > 0 else tot


# --------------------------------------------------------------------------------------------- Evaluation
@torch.no_grad()
def evaluate_windows(
    model: nn.Module,
    windows: list[tuple[np.ndarray, np.ndarray]],
    pb_lens_t: torch.Tensor,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
) -> dict:
    """Computes exact tool_args BPB (`cats in {6,7}`) and overall BPB across `windows` distributed over all ranks."""
    model.eval()
    was_compiled = M.set_compiled_blocks(False)
    softcap_mode = str(model.c.get("logit_softcap", "none"))
    try:
        W_raw = model.lm_head.weight
        if getattr(model, "head_surface_rows", None) is not None:
            W_raw = LEX.compose_vocab(W_raw, model.head_surface_rows)
        W = W_raw.to(torch.bfloat16)
        nll_args = torch.zeros((), device=device, dtype=torch.float64)
        bytes_args = torch.zeros((), device=device, dtype=torch.float64)
        nll_all = torch.zeros((), device=device, dtype=torch.float64)
        bytes_all = torch.zeros((), device=device, dtype=torch.float64)

        mine = range(rank, len(windows), world)
        for wi in mine:
            ids_np, cats_np = windows[wi]
            ids_2d = torch.from_numpy(ids_np).unsqueeze(0).to(device)
            cats_t = torch.from_numpy(cats_np).to(device)
            cu, mx = M.doc_boundaries(ids_2d, eos_id)
            h = model.hidden(ids_2d.flatten(), cu, mx)
            tgt = ids_2d[0, 1:]
            tgt_cats = cats_t[1:]
            valid = (ids_2d[0, :-1] != eos_id)
            is_args = valid & ((tgt_cats == 6) | (tgt_cats == 7))
            t_bytes = pb_lens_t[tgt].double()
            h_pred = h[:-1]

            for i in range(0, h_pred.shape[0], 4096):
                lg = (h_pred[i:i + 4096] @ W.t()).float()
                if softcap_mode and softcap_mode != "none":
                    lg = M.apply_logit_softcap(lg, softcap_mode)
                ti = tgt[i:i + 4096]
                nll = (torch.logsumexp(lg, dim=-1) - lg.gather(1, ti[:, None]).squeeze(1)).double()
                vi = valid[i:i + 4096]
                ai = is_args[i:i + 4096]
                bi = t_bytes[i:i + 4096]
                nll_all += (nll * vi.double()).sum()
                bytes_all += (bi * vi.double()).sum()
                nll_args += (nll * ai.double()).sum()
                bytes_args += (bi * ai.double()).sum()
    finally:
        M.set_compiled_blocks(was_compiled)

    vec = torch.stack([nll_args, bytes_args, nll_all, bytes_all])
    if use_ddp:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    ln2 = math.log(2.0)
    bpb_args = float((vec[0] / vec[1].clamp(min=1.0)).item() / ln2)
    bpb_all = float((vec[2] / vec[3].clamp(min=1.0)).item() / ln2)
    model.train()
    return {
        "bpb_args": bpb_args,
        "bpb_all": bpb_all,
        "bytes_args": int(vec[1].item()),
        "n_windows": len(windows),
    }


# --------------------------------------------------------------------------------------------- Helpers
def _lr_mult_1_minus_sqrt(t_frac: float, step: int, warmup_steps: int, cooldown_start: float, min_lr_frac: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max(0.05, float(step + 1) / float(warmup_steps))
    if t_frac <= cooldown_start:
        return 1.0
    u = min(1.0, max(0.0, (t_frac - cooldown_start) / max(1e-6, 1.0 - cooldown_start)))
    return float(min_lr_frac) + (1.0 - float(min_lr_frac)) * (1.0 - math.sqrt(u))


def _cat_weights(t_frac: float, device: torch.device, mode: str = "annealed_ctx") -> torch.Tensor:
    # Categories 0..8: tool_dead, sys, user, think_dead, reply, tc_shell, args_synth, args_copy, copy_src
    if mode == "sharp":
        w1 = torch.tensor([0.10, 0.05, 0.15, 0.35, 0.80, 1.00, 3.00, 3.00, 0.65], dtype=torch.float32, device=device)
        w2 = torch.tensor([0.04, 0.02, 0.08, 0.25, 0.65, 1.15, 4.50, 4.50, 0.45], dtype=torch.float32, device=device)
        alpha = min(1.0, max(0.0, (t_frac - 0.65) / 0.20))
        return w1 + alpha * (w2 - w1)
    # Cooldown-annealed context loss (higher multi-epoch context supervision early, sharp tool_args specialization late)
    w1 = torch.tensor([0.33, 0.15, 0.50, 0.50, 0.70, 1.00, 2.00, 2.00, 0.65], dtype=torch.float32, device=device)
    w2 = torch.tensor([0.06, 0.03, 0.12, 0.20, 0.55, 1.10, 4.00, 4.00, 0.40], dtype=torch.float32, device=device)
    alpha = min(1.0, max(0.0, (t_frac - 0.60) / 0.40))
    return w1 + alpha * (w2 - w1)


def _allreduce_grads_bucketed(params: list[nn.Parameter], world: int):
    if world <= 1:
        return []
    works = []
    # Coalesce by dtype (all fp32 in our model)
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return works
    # Flat coalesced buffer per group -> 1 NCCL all_reduce per optimizer group instead of 100+ tiny calls
    flat = torch.cat([g.reshape(-1) for g in grads])
    work = dist.all_reduce(flat, op=dist.ReduceOp.AVG, async_op=True)
    return [(work, flat, grads)]


def _finish_bucket(handles):
    for work, flat, grads in handles:
        work.wait()
        off = 0
        for g in grads:
            n = g.numel()
            g.copy_(flat[off:off + n].view_as(g))
            off += n


def _build_member_config(preset: str, args, ctok: M.CopyTikTok) -> dict:
    p = preset.strip().lower()
    if p == "base_8e":
        c = dict(M.CONFIG)
    elif p == "wide_16e":
        c = dict(M.CONFIG_WIDE_16E)
    elif p == "deep18_8e":
        c = dict(M.CONFIG_DEEP18_8E)
    elif p == "deep24_qwen_ve":
        c = dict(M.CONFIG_DEEP24_QWEN_VE)
    elif p == "deep16_qwen_ve":
        c = dict(M.CONFIG_DEEP16_QWEN_VE)
    elif p == "tiny_qwen_ve":
        c = dict(M.CONFIG_TINY_QWEN_VE)
    elif p == "tiny_wide":
        c = dict(M.CONFIG_WIDE_16E)
        c.update(
            hidden=64, inter=128, layers=12, heads=4, kv_heads=2, head_dim=16,
            d_rel=16, rel_extent=16, sliding_window_size=64,
            loop_start=3, loop_end=9, loop_num_passes=2, loop_gate_rank=16,
            moe_enable=True, moe_start=3, moe_end=9,
            moe_num_experts=4, moe_top_k=2, moe_shared_inter=64, moe_expert_inter=64,
        )
    elif p == "tiny_deep":
        c = dict(M.CONFIG_DEEP18_8E)
        c.update(
            hidden=80, inter=160, layers=18, heads=5, kv_heads=1, head_dim=16,
            d_rel=16, rel_extent=16, sliding_window_size=64,
            loop_start=6, loop_end=12, loop_num_passes=2, loop_gate_rank=16,
            moe_enable=True, moe_start=6, moe_end=12,
            moe_num_experts=4, moe_top_k=2, moe_shared_inter=64, moe_expert_inter=64,
        )
    else:
        raise ValueError(f"Unknown member preset: {preset!r}")

    c["vocab"] = int(ctok.vocab_size)
    c["bos_id"] = int(ctok.bos_id)
    c["eos_id"] = int(ctok.eos_id)
    c["seq_len"] = int(args.seq_len)
    if c.get("arch", "inkling2_coremoe") == "inkling2_coremoe":
        c["qk_l2_clip_threshold"] = 2.0 * math.sqrt(float(c["head_dim"]))
        c["checkpoint_loop"] = bool(args.checkpoint_loop)
    if getattr(args, "logit_softcap", "auto") != "auto":
        c["logit_softcap"] = str(args.logit_softcap)
    return c


def _save_folded_checkpoint(model: nn.Module, path: str):
    """Fold compile-away DualSurface (`InSurface` + `SurfHead`) into standard static weights (0 eval cost)."""
    if getattr(model, "surface_rows", None) is not None:
        LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
        model.surface_rows = None
    if getattr(model, "head_surface_rows", None) is not None:
        LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
        model.head_surface_rows = None
    save_sd = {}
    for k, v in model.state_dict().items():
        vc = v.detach().cpu()
        if vc.is_floating_point() and vc.numel() >= 65536 and ("load_bias" not in k):
            save_sd[k] = vc.to(torch.bfloat16)
        else:
            save_sd[k] = vc.float() if vc.is_floating_point() else vc
    tmp = path + ".tmp"
    torch.save(save_sd, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def calibrate_ensemble(
    members_meta: list[dict],
    out_dir: str,
    val_windows: list[tuple[np.ndarray, np.ndarray]],
    pb_lens_t: torch.Tensor,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
) -> tuple[list[float], list[float], dict]:
    """Single-pass exact 3-scalar `(w0, tau0, tau1)` calibration on unseen-repo `resolved=1` `<tool_args>` BPB."""
    K = len(members_meta)
    if K == 0:
        return [], [], {}
    if K == 1 or not val_windows:
        w_eq = [1.0 / float(K)] * K
        t_eq = [1.0] * K
        return w_eq, t_eq, {"mode": "default_equal"}

    assert K == 2, "Exact 3-scalar grid calibrator supports K=2 members"
    M.set_compiled_blocks(False)
    models = []
    sc_modes = []
    for mem in members_meta:
        m = M.build_model(mem["model_config"]).to(device)
        sd = torch.load(os.path.join(out_dir, mem["weights_file"]), map_location=device, weights_only=True)
        m.load_state_dict(sd)
        m.eval()
        if device.type == "cuda":
            m.prepare_bf16_eval()
        models.append(m)
        sc_modes.append(str(mem["model_config"].get("logit_softcap", "none")))

    W0 = models[0].lm_head.weight.to(torch.bfloat16)
    W1 = models[1].lm_head.weight.to(torch.bfloat16)
    sc0, sc1 = sc_modes[0], sc_modes[1]

    TAUS = [0.94, 0.97, 1.00, 1.02, 1.04, 1.06, 1.09, 1.12, 1.16]
    W0S = [0.00, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 1.00]
    NT, NW = len(TAUS), len(W0S)

    log_w0 = torch.tensor([math.log(w) if w > 0.0 else float("-inf") for w in W0S], dtype=torch.float32, device=device)
    log_w1 = torch.tensor([math.log(1.0 - w) if w < 1.0 else float("-inf") for w in W0S], dtype=torch.float32, device=device)
    lw0_v = log_w0.view(1, 1, NW, 1)
    lw1_v = log_w1.view(1, 1, NW, 1)

    grid_nll = torch.zeros((NT, NT, NW), device=device, dtype=torch.float64)
    bytes_args = torch.zeros((), device=device, dtype=torch.float64)

    mine = range(rank, len(val_windows), world)
    for wi in mine:
        ids_np, cats_np = val_windows[wi]
        ids_2d = torch.from_numpy(ids_np).unsqueeze(0).to(device)
        cats_t = torch.from_numpy(cats_np).to(device)
        cu, mx = M.doc_boundaries(ids_2d, eos_id)
        flat = ids_2d.flatten()
        h0 = models[0].hidden(flat, cu, mx)[:-1]
        h1 = models[1].hidden(flat, cu, mx)[:-1]

        tgt = ids_2d[0, 1:]
        tgt_cats = cats_t[1:]
        valid = (ids_2d[0, :-1] != eos_id)
        is_args = valid & ((tgt_cats == 6) | (tgt_cats == 7))
        arg_idx = torch.nonzero(is_args, as_tuple=False).flatten()
        if arg_idx.numel() == 0:
            continue

        h0_a = h0.index_select(0, arg_idx)
        h1_a = h1.index_select(0, arg_idx)
        tgt_a = tgt.index_select(0, arg_idx)
        bytes_args += pb_lens_t[tgt_a].double().sum()

        # Process in chunks of 1024 -> ~130 MB scratch for logits, ~5 MB for [NT, NT, NW, chunk]
        for c0 in range(0, arg_idx.numel(), 1024):
            c1 = min(arg_idx.numel(), c0 + 1024)
            lg0 = (h0_a[c0:c1] @ W0.t()).float()
            lg1 = (h1_a[c0:c1] @ W1.t()).float()
            if sc0 and sc0 != "none":
                lg0 = M.apply_logit_softcap(lg0, sc0)
            if sc1 and sc1 != "none":
                lg1 = M.apply_logit_softcap(lg1, sc1)
            ti = tgt_a[c0:c1]
            B_c = ti.shape[0]
            g0 = lg0.gather(1, ti[:, None]).squeeze(1)
            g1 = lg1.gather(1, ti[:, None]).squeeze(1)

            lp0 = torch.empty((NT, B_c), device=device, dtype=torch.float32)
            lp1 = torch.empty((NT, B_c), device=device, dtype=torch.float32)
            for ti_i, tau in enumerate(TAUS):
                inv_t = 1.0 / tau
                lp0[ti_i] = g0 * inv_t - torch.logsumexp(lg0 * inv_t, dim=-1)
                lp1[ti_i] = g1 * inv_t - torch.logsumexp(lg1 * inv_t, dim=-1)

            # Exact mixture log-prob: logaddexp(log(w0) + lp0[t0], log(1-w0) + lp1[t1])
            mix_lp = torch.logaddexp(lp0[:, None, None, :] + lw0_v, lp1[None, :, None, :] + lw1_v)
            grid_nll += (-mix_lp.double()).sum(dim=-1)

    if use_ddp:
        dist.all_reduce(grid_nll, op=dist.ReduceOp.SUM)
        dist.all_reduce(bytes_args, op=dist.ReduceOp.SUM)

    ln2 = math.log(2.0)
    denom = float(bytes_args.clamp(min=1.0).item()) * ln2
    bpb_grid = (grid_nll / denom).cpu().numpy()

    idx_t1 = TAUS.index(1.00)
    idx_w0 = W0S.index(0.00)
    idx_w5 = W0S.index(0.50)
    idx_w1 = W0S.index(1.00)

    m0_bpb_t1 = float(bpb_grid[idx_t1, idx_t1, idx_w1])
    m1_bpb_t1 = float(bpb_grid[idx_t1, idx_t1, idx_w0])
    m0_bpb_best = float(bpb_grid[:, idx_t1, idx_w1].min())
    m1_bpb_best = float(bpb_grid[idx_t1, :, idx_w0].min())
    ens_eq_bpb = float(bpb_grid[idx_t1, idx_t1, idx_w5])

    best_flat = int(np.argmin(bpb_grid))
    bi0, bi1, bw = np.unravel_index(best_flat, bpb_grid.shape)
    best_bpb = float(bpb_grid[bi0, bi1, bw])
    best_w0 = float(W0S[bw])
    best_t0 = float(TAUS[bi0])
    best_t1 = float(TAUS[bi1])

    cal_info = {
        "bytes_args": int(bytes_args.item()),
        "n_windows": len(val_windows),
        "m0_bpb_t1": round(m0_bpb_t1, 6),
        "m1_bpb_t1": round(m1_bpb_t1, 6),
        "m0_bpb_best_tau": round(m0_bpb_best, 6),
        "m1_bpb_best_tau": round(m1_bpb_best, 6),
        "ens_equal_bpb": round(ens_eq_bpb, 6),
        "ens_cal_bpb": round(best_bpb, 6),
        "gain_vs_best_single": round(min(m0_bpb_t1, m1_bpb_t1) - best_bpb, 6),
        "best_w": [best_w0, round(1.0 - best_w0, 4)],
        "best_tau": [best_t0, best_t1],
    }

    del models, W0, W1
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return [best_w0, 1.0 - best_w0], [best_t0, best_t1], cal_info


def train_single_member(
    m_idx: int,
    n_members: int,
    preset: str,
    member_seed: int,
    clk_start: float,
    clk_end: float,
    t_wall0: float,
    wall_end: float,
    args,
    ctok: M.CopyTikTok,
    tagger: FastToolArgsTagger,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    train_docs: np.ndarray,
    resolved: np.ndarray,
    repo_ids: np.ndarray,
    inst_ids: np.ndarray,
    stratum_ids: np.ndarray,
    val_windows: list[tuple[np.ndarray, np.ndarray]],
    probe_windows: list[tuple[np.ndarray, np.ndarray]],
    slug_equiv: SE.RepoSlugEquiv | None,
    pb_lens_t: torch.Tensor,
    sig_stop: dict,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
) -> tuple[dict, list[tuple], bool]:
    """Train one ensemble member (`Inkling2CoreMoE` or `DeepQwen3KVsconvVE`) over `[clk_start, clk_end]`."""
    c = _build_member_config(preset, args, ctok)
    softcap_mode = str(c.get("logit_softcap", "none"))
    model = M.build_model(c).to(device)
    model.init_weights(member_seed)

    if args.use_surface_emb or args.use_surf_head:
        s_rows = LEX.surface_rows(ctok.pb, tagger.canon_lut, specials=ctok.special_tokens.values()).to(device)
        if args.use_surface_emb:
            model.surface_rows = s_rows.clone()
            LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
        if args.use_surf_head:
            model.head_surface_rows = s_rows.clone()
            LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

    mtp = DetachedMTPHeads(c["hidden"], c["eps"]).to(device) if args.mtp_weight > 0 else None
    mtp_params = list(mtp.parameters()) if mtp is not None else []

    opt = OM.ShardedMuonH(
        model,
        extra_adam_params=mtp_params,
        momentum=0.95,
        beta1=0.9,
        beta2=args.beta2_init,
        eps=1e-20,
        max_grad_norm=1.0,
        head_row_eq=args.head_row_eq,
        wd_emb=args.wd_emb,
        rank=rank,
        world=world,
    )

    pc = model.param_counts()
    member_budget_s = max(1.0, clk_end - clk_start)
    if rank == 0:
        arch = c.get("arch", "inkling2_coremoe")
        if arch == "qwen3_kvsconv_ve":
            print(
                f"[M{m_idx}:{preset}] arch=qwen3_kvsconv_ve phys={pc['total_params']/1e6:.2f}M "
                f"(ve={pc.get('ve_params', 0)/1e6:.2f}M) D={c['hidden']} L={c['layers']} "
                f"H={c['heads']}/{c['kv_heads']}x{c['head_dim']} inter={c['inter']} "
                f"softcap={softcap_mode} budget={member_budget_s:.1f}s "
                f"row_eq={args.head_row_eq} wd_emb={args.wd_emb} drop=({args.emb_drop},{args.head_drop}) "
                f"cat={args.cat_loss_mode} slug_p={args.slug_equiv_prob}",
                flush=True,
            )
        else:
            print(
                f"[M{m_idx}:{preset}] arch=inkling2_coremoe phys={pc['total_params']/1e6:.2f}M "
                f"active={pc['active_total_params']/1e6:.2f}M logical={pc['logical_total_params']/1e6:.2f}M "
                f"D={c['hidden']} L={c['layers']}({c['loop_start']}..{c['loop_end']}x{c['loop_num_passes']}) "
                f"E={c['moe_num_experts']} K={c['moe_top_k']} softcap={softcap_mode} budget={member_budget_s:.1f}s "
                f"row_eq={args.head_row_eq} wd_emb={args.wd_emb} drop=({args.emb_drop},{args.head_drop}) "
                f"cat={args.cat_loss_mode} slug_p={args.slug_equiv_prob}",
                flush=True,
            )

    # Unclocked compile warm-up for this member's exact shapes (weights reset cleanly afterwards!)
    compile_s = 0.0
    if args.compile and device.type == "cuda":
        M.compile_blocks()
        tc0 = time.perf_counter()
        w_ids = torch.zeros((args.micro_batch, args.seq_len), dtype=torch.long, device=device)
        w_cu, w_mx = M.doc_boundaries(w_ids, c["eos_id"])
        h_w = model.hidden(w_ids.flatten(), w_cu, w_mx)
        gW_tmp = torch.zeros_like(model.lm_head.weight, dtype=torch.float32)
        l_w = ChunkedCE.apply(
            h_w, model.lm_head.weight, torch.roll(w_ids.flatten(), -1),
            torch.ones(w_ids.numel(), device=device), 4096, gW_tmp, 1.0, softcap_mode,
        )
        l_w.backward()
        model.zero_grad(set_to_none=True)
        if mtp is not None:
            mtp.zero_grad(set_to_none=True)
        del w_ids, w_cu, h_w, gW_tmp, l_w
        torch.cuda.synchronize()
        model.init_weights(member_seed)
        if model.surface_rows is not None:
            LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
        if model.head_surface_rows is not None:
            LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)
        if mtp is not None:
            mtp.reset_parameters(member_seed)
        model.collect_moe_counts()
        compile_s = time.perf_counter() - tc0
        if rank == 0:
            print(f"[M{m_idx}:{preset}] compile warm-up done in {compile_s:.1f}s (weights reset)", flush=True)

    loader = TMSARSLoader(
        toks, cats, offs, train_docs, resolved, repo_ids, inst_ids, stratum_ids,
        seq_len=args.seq_len, micro_batch=args.micro_batch, eos_id=c["eos_id"],
        repo_alpha=args.repo_alpha, dup_alpha=args.dup_alpha,
        res0_p1=args.res0_p1, res0_p2=args.res0_p2,
        seed=member_seed, rank=rank, world=world,
        slug_equiv=slug_equiv, slug_equiv_prob=args.slug_equiv_prob,
        ctx_warmup=args.ctx_warmup,
    )
    extra_files = _resolve_member_extra_files(getattr(args, "extra_dirs", ""), m_idx, args.data)
    extra_stream = None
    extra_batches_total = 0
    extra_rng = np.random.default_rng(member_seed + 4242 * (rank + 1))
    extra_stage_f = float(getattr(args, "extra_stage_frac", 0.60))
    extra_mix_p = float(getattr(args, "extra_mix_prob", 0.70))
    if extra_files and extra_stage_f > 0.0 and extra_mix_p > 0.0:
        extra_stream = ExtraStreamBuffer(
            files=extra_files,
            ctok=ctok,
            tagger=tagger,
            seq_len=args.seq_len,
            micro_batch=args.micro_batch,
            ctx_warmup=args.ctx_warmup,
            resolved_only=bool(getattr(args, "extra_resolved_only", 1)),
            seed=member_seed,
            rank=rank,
            world=world,
        )
        if rank == 0:
            print(
                f"[M{m_idx}:{preset}] ExtraStreamBuffer active: {len(extra_files)} files "
                f"stage_frac={extra_stage_f:.2f} mix_p={extra_mix_p:.2f} res1_only={bool(args.extra_resolved_only)}",
                flush=True,
            )

    swa_32 = OM.SphereWeightTracker(model, mode="swa") if rank == 0 else None
    swa_22 = OM.SphereWeightTracker(model, mode="swa") if rank == 0 else None
    swa_10 = OM.SphereWeightTracker(model, mode="swa") if rank == 0 else None
    bema_99 = OM.SphereWeightTracker(model, mode="ema", beta=0.99) if rank == 0 else None
    swa_wide_f = min(float(args.swa_wide_start), float(args.swa_start))

    peak_lr = float(args.lr) * float(args.lr_mult)
    peak_alr = float(args.adam_lr) * float(args.lr_mult)
    toks_per_step = args.micro_batch * args.grad_accum * world * args.seq_len

    step = 0
    last_eval_t = clock.total()
    est_step_s = 0.85
    curve_log = []
    gW_accum = torch.zeros_like(model.lm_head.weight, dtype=torch.float32)
    clock_exhausted = False
    is_last_member = (m_idx == n_members - 1)
    t_loop0 = time.perf_counter()
    member_wall_budget_s = max(10.0, wall_end - t_loop0)
    if rank == 0:
        print(
            f"[M{m_idx}:{preset}] wall_start={t_loop0 - t_wall0:.1f}s "
            f"member_wall_budget={member_wall_budget_s:.1f}s",
            flush=True,
        )

    model.train()
    while True:
        if args.max_steps > 0:
            t_frac = float(step) / float(max(1, args.max_steps))
        else:
            wall_frac = (time.perf_counter() - t_loop0) / member_wall_budget_s
            clk_frac = (float(clock.total()) - clk_start) / member_budget_s
            t_frac = min(1.0, max(0.0, max(wall_frac, clk_frac)))
        tf_box = torch.tensor([t_frac, 1.0 if sig_stop["flag"] else 0.0], dtype=torch.float64, device=device)
        if use_ddp:
            dist.broadcast(tf_box, src=0)
        t_frac = float(tf_box[0].item())
        if tf_box[1].item() > 0.5:
            break

        phase2 = t_frac >= float(args.qual_anneal_frac)
        allow_slug = (t_frac < swa_wide_f)

        if t_frac >= 0.70:
            b2_alpha = min(1.0, (t_frac - 0.70) / 0.25)
            opt.set_beta2(args.beta2_init + b2_alpha * (args.beta2_final - args.beta2_init))

        est_total_steps = args.max_steps if args.max_steps > 0 else max(50, int(member_wall_budget_s / max(0.05, est_step_s)))
        warmup_steps = min(50, max(4, int(0.02 * est_total_steps))) if args.max_steps != 1 else 0
        lrm = _lr_mult_1_minus_sqrt(t_frac, step, warmup_steps, args.cooldown_start, args.min_lr_frac)
        cur_lr = peak_lr * lrm
        cur_alr = peak_alr * lrm

        if mtp is not None and t_frac < swa_wide_f:
            if t_frac <= 0.50:
                mtp_w = float(args.mtp_weight)
            else:
                mtp_w = float(args.mtp_weight) * max(0.0, 1.0 - (t_frac - 0.50) / max(1e-6, swa_wide_f - 0.50))
        else:
            mtp_w = 0.0

        cat_w_lut = _cat_weights(t_frac, device, mode=args.cat_loss_mode)
        drop_off = min(float(args.drop_off_frac), swa_wide_f)
        if t_frac < drop_off and drop_off > 1e-6:
            d_scale = max(0.0, 1.0 - t_frac / drop_off)
            cur_emb_drop = float(args.emb_drop) * d_scale
            cur_head_drop = float(args.head_drop) * d_scale
        else:
            cur_emb_drop = 0.0
            cur_head_drop = 0.0
        if extra_stream is not None and t_frac >= extra_stage_f:
            extra_batches_total = int(extra_stream.batches_served)
            if rank == 0:
                print(
                    f"[M{m_idx}:{preset}] Stage 1->2 handoff at t_frac={t_frac:.3f}: "
                    f"100% /data/train cooldown (extra_batches_r0={extra_batches_total})",
                    flush=True,
                )
            extra_stream.close()
            extra_stream = None

        micros = []
        for _ in range(args.grad_accum):
            mb = None
            if extra_stream is not None and float(extra_rng.random()) < extra_mix_p:
                mb = extra_stream.try_next_batch(device)
            if mb is None:
                mb = loader.next_batch(phase2, device, allow_slug_equiv=allow_slug)
            micros.append(mb)

        clock.start()
        t_st0 = time.perf_counter()
        model.zero_grad(set_to_none=True)
        if mtp is not None:
            mtp.zero_grad(set_to_none=True)
        gW_accum.zero_()

        loss_ce_sum = 0.0
        loss_mtp_sum = 0.0
        moe_counts_step = None
        grad_scale = 1.0 / float(args.grad_accum)
        with torch.no_grad():
            W_eff = (
                LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
                if model.head_surface_rows is not None
                else model.lm_head.weight
            )
            W_det = W_eff.to(torch.bfloat16) if (mtp is not None and mtp_w > 0.0) else None

        for ga in range(args.grad_accum):
            ids_2d, cats_2d, warm_2d, cu, mx = micros[ga]
            h = model.hidden(ids_2d.flatten(), cu, mx, emb_drop_p=cur_emb_drop, head_drop_p=cur_head_drop)
            tgt = torch.roll(ids_2d, -1, dims=1)
            w_tok = cat_w_lut[torch.roll(cats_2d, -1, dims=1).long()]
            w_tok[:, -1] = 0.0
            w_tok = w_tok.masked_fill((ids_2d == c["eos_id"]) | torch.roll(warm_2d, -1, dims=1), 0.0)

            loss_ce = ChunkedCE.apply(
                h, W_eff, tgt.flatten(), w_tok.flatten(), 4096, gW_accum, grad_scale, softcap_mode
            )
            loss_ce_sum += float(loss_ce.detach().item())

            if W_det is not None:
                loss_m = mtp.loss(h, W_det, ids_2d, cats_2d, c["eos_id"], softcap_mode=softcap_mode)
                loss_mtp_sum += float(loss_m.detach().item())
                loss_tot = (loss_ce + mtp_w * loss_m) * grad_scale
            else:
                loss_tot = loss_ce * grad_scale

            loss_tot.backward()

            mc = model.collect_moe_counts()
            if mc is not None:
                moe_counts_step = mc if moe_counts_step is None else (moe_counts_step + mc)

        if model.head_surface_rows is not None:
            LEX.scatter_surface_grad_(gW_accum, model.head_surface_rows)
        model.lm_head.weight.grad = gW_accum

        h_head = _allreduce_grads_bucketed([model.lm_head.weight], world)
        h_muon = _allreduce_grads_bucketed(opt.muon_params, world)
        h_adam = _allreduce_grads_bucketed(opt.adam_params, world)
        buckets = {"head": h_head, "muon": h_muon, "adam": h_adam}

        stats = opt.step(cur_lr, cur_alr, wait=lambda grp: _finish_bucket(buckets[grp]))

        moe_imbal = 1.0
        if moe_counts_step is not None:
            if use_ddp:
                dist.all_reduce(moe_counts_step, op=dist.ReduceOp.SUM)
            mean_c = moe_counts_step.mean(dim=-1, keepdim=True).clamp(min=1.0)
            moe_imbal = float((moe_counts_step / mean_c).max().item())
            if t_frac < swa_wide_f:
                bias_lr = float(args.moe_bias_lr) * (0.25 + 0.75 * max(0.0, 1.0 - t_frac / max(1e-6, swa_wide_f)))
                b_max = float(args.moe_bias_max)
                with torch.no_grad():
                    for li, mb in enumerate(model.moe_blocks()):
                        for p_idx in range(mb.num_passes):
                            c_p = moe_counts_step[li, p_idx]
                            err = mean_c[li, p_idx] - c_p
                            mb.load_bias[p_idx].add_(bias_lr * torch.sign(err)).clamp_(-b_max, b_max)

        more = clock.stop()
        dt_step = time.perf_counter() - t_st0
        step += 1
        est_step_s = dt_step if step == 1 else (0.9 * est_step_s + 0.1 * dt_step)

        # Synchronize member termination decision from rank 0 so all ranks exit cleanly together
        stop_now = (not more)
        if not more:
            clock_exhausted = True
        if args.max_steps > 0 and step >= args.max_steps:
            stop_now = True
        if args.max_steps <= 0:
            margin = (2.0 * est_step_s) if not is_last_member else (2.0 * est_step_s)
            if clock.total() + margin >= clk_end:
                stop_now = True
            if time.perf_counter() + margin >= wall_end:
                stop_now = True
        stop_t = torch.tensor([1 if stop_now else 0], dtype=torch.int32, device=device)
        if use_ddp:
            dist.broadcast(stop_t, src=0)
        stop_now = bool(stop_t.item())

        loss_avg = loss_ce_sum / float(args.grad_accum)
        if rank == 0:
            curve_log.append((m_idx, step, round(clock.total(), 3), round(loss_avg, 5)))
            if step == 1 or step % 10 == 0 or stop_now:
                ex_cnt = extra_stream.batches_served if extra_stream is not None else 0
                print(
                    f"[M{m_idx}] step={step:5d} clk={clock.total():7.1f}s wall={time.perf_counter()-t_wall0:7.1f}s ({t_frac*100:5.1f}%) "
                    f"dt={dt_step:.3f}s tok={step*toks_per_step/1e9:.3f}B "
                    f"loss={loss_avg:.4f} mtp={loss_mtp_sum/args.grad_accum:.4f} "
                    f"lr={cur_lr:.5f} moe_max={moe_imbal:.2f} slugs={loader.slug_replacements} ex_b={ex_cnt} "
                    f"gn=({stats['gnorm_muon']:.2f},{stats['gnorm_head']:.2f},{stats['gnorm_adam']:.2f})",
                    flush=True,
                )

        if rank == 0 and t_frac >= swa_wide_f and (step % max(1, args.swa_every) == 0 or stop_now):
            swa_32.update(model)
            bema_99.update(model)
            if t_frac >= args.swa_start:
                swa_22.update(model)
            if t_frac >= 0.90:
                swa_10.update(model)

        do_val = int(
            bool(val_windows)
            and args.max_steps <= 0
            and not stop_now
            and (clock.total() - last_eval_t >= args.eval_every_s)
            and (wall_end - time.perf_counter() >= 120.0)
        )
        dv_t = torch.tensor([do_val], dtype=torch.int32, device=device)
        if use_ddp:
            dist.broadcast(dv_t, src=0)
        if dv_t.item() != 0:
            last_eval_t = clock.total()
            ev_val = evaluate_windows(model, val_windows, pb_lens_t, c["eos_id"], device, rank, world, use_ddp)
            ev_tr = evaluate_windows(model, probe_windows, pb_lens_t, c["eos_id"], device, rank, world, use_ddp) if probe_windows else {"bpb_args": 0.0}
            if rank == 0:
                gap = ev_val["bpb_args"] - ev_tr["bpb_args"]
                print(
                    f"[val:M{m_idx}] step={step} tok={step*toks_per_step/1e9:.3f}B clk={clock.total():.1f}s "
                    f"train_res1_bpb={ev_tr['bpb_args']:.5f} val_res1_bpb={ev_val['bpb_args']:.5f} "
                    f"gap={gap:+.5f} val_all_bpb={ev_val['bpb_all']:.5f} moe_max={moe_imbal:.2f}",
                    flush=True,
                )

        if stop_now:
            break

    if extra_stream is not None:
        extra_batches_total = int(extra_stream.batches_served)
        extra_stream.close()
        extra_stream = None

    # Multi-Horizon Frobenius-Sphere SWA / BEMA selection on unseen-repo resolved=1 holdout
    best_name = "final"
    best_val = float("inf")
    eval_summary = {}

    if val_windows:
        ev_final = evaluate_windows(model, val_windows, pb_lens_t, c["eos_id"], device, rank, world, use_ddp)
        best_val = ev_final["bpb_args"]
        eval_summary["final"] = ev_final["bpb_args"]
        if rank == 0:
            print(f"[select:M{m_idx}] final val_res1_bpb={best_val:.5f} (all={ev_final['bpb_all']:.5f})", flush=True)

        final_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if rank == 0 else None
        best_sd_cpu = final_sd_cpu
        best_avg_name = None
        best_avg_val = float("inf")
        best_avg_sd = None
        best_avg_tracker = None

        for cname, tracker in (("swa_32", swa_32), ("swa_22", swa_22), ("swa_10", swa_10), ("bema_99", bema_99)):
            cand_sd = None
            has_cand = 0
            if rank == 0 and tracker is not None and tracker.n >= 2:
                try:
                    cand_sd = tracker.export_state_dict(project_sphere=True)
                    model.load_state_dict(cand_sd)
                    has_cand = 1
                except Exception:
                    traceback.print_exc()
                    cand_sd = None
                    has_cand = 0
            hc_t = torch.tensor([has_cand], dtype=torch.int32, device=device)
            if use_ddp:
                dist.broadcast(hc_t, src=0)
            if hc_t.item() == 0:
                continue
            if use_ddp:
                for p in model.parameters():
                    dist.broadcast(p.data, src=0)
                for b in model.buffers():
                    dist.broadcast(b.data, src=0)
            ev_c = evaluate_windows(model, val_windows, pb_lens_t, c["eos_id"], device, rank, world, use_ddp)
            eval_summary[cname] = ev_c["bpb_args"]
            if rank == 0:
                print(f"[select:M{m_idx}] {cname} (n={tracker.n}) val_res1_bpb={ev_c['bpb_args']:.5f}", flush=True)
                if ev_c["bpb_args"] < best_avg_val:
                    best_avg_val = ev_c["bpb_args"]
                    best_avg_name = cname
                    best_avg_sd = cand_sd
                    best_avg_tracker = tracker
                if ev_c["bpb_args"] < best_val:
                    best_val = ev_c["bpb_args"]
                    best_name = cname
                    best_sd_cpu = cand_sd

        # Partial Frobenius-sphere chord blends (alpha in {0.5, 0.7}) between live final weights and best SWA/BEMA.
        # Proven across 0.5x..8x epochs (nanotb/213, 193, 224) to avoid alpha=1.0 SWA lag at <2 passes while
        # preserving full variance reduction in multi-epoch regimes.
        for alpha in (0.5, 0.7):
            blend_sd = None
            has_blend = 0
            bname = ""
            if rank == 0 and final_sd_cpu is not None and best_avg_sd is not None and best_avg_tracker is not None:
                try:
                    bname = f"{best_avg_name}_a{int(round(alpha * 10)):02d}"
                    sn = best_avg_tracker.sphere_norms
                    out_sd: dict[str, torch.Tensor] = {}
                    for k, vf in final_sd_cpu.items():
                        va = best_avg_sd[k]
                        if vf.is_floating_point():
                            t = (1.0 - alpha) * vf.float() + alpha * va.float()
                            if k in sn:
                                target_norm, is_3d = sn[k]
                                cur = torch.linalg.matrix_norm(t).clamp(min=1e-10)
                                if is_3d:
                                    t.mul_((target_norm / cur)[:, None, None])
                                else:
                                    t.mul_(target_norm / cur)
                            out_sd[k] = t.to(vf.dtype)
                        else:
                            out_sd[k] = vf.clone()
                    model.load_state_dict(out_sd)
                    blend_sd = out_sd
                    has_blend = 1
                except Exception:
                    traceback.print_exc()
                    blend_sd = None
                    has_blend = 0
            hb_t = torch.tensor([has_blend], dtype=torch.int32, device=device)
            if use_ddp:
                dist.broadcast(hb_t, src=0)
            if hb_t.item() == 0:
                continue
            if use_ddp:
                for p in model.parameters():
                    dist.broadcast(p.data, src=0)
                for b in model.buffers():
                    dist.broadcast(b.data, src=0)
            ev_b = evaluate_windows(model, val_windows, pb_lens_t, c["eos_id"], device, rank, world, use_ddp)
            if rank == 0:
                eval_summary[bname] = ev_b["bpb_args"]
                print(f"[select:M{m_idx}] {bname} val_res1_bpb={ev_b['bpb_args']:.5f}", flush=True)
                if ev_b["bpb_args"] < best_val:
                    best_val = ev_b["bpb_args"]
                    best_name = bname
                    best_sd_cpu = blend_sd

        if rank == 0 and best_sd_cpu is not None:
            model.load_state_dict(best_sd_cpu)
            print(f"[select:M{m_idx}] WINNER: {best_name} val_res1_bpb={best_val:.5f}", flush=True)

    weights_file = f"member_{m_idx}.pt"
    if rank == 0:
        _save_folded_checkpoint(model, os.path.join(args.out, weights_file))

    member_rec = {
        "member_idx": m_idx,
        "preset": preset,
        "seed": member_seed,
        "weights_file": weights_file,
        "model_config": c,
        "steps": step,
        "tokens": step * toks_per_step,
        "train_seconds": round(clock.total() - clk_start, 2),
        "compile_s": round(compile_s, 2),
        "slug_replacements_r0": int(loader.slug_replacements),
        "extra_batches_r0": int(extra_batches_total),
        "best_candidate": best_name,
        "best_val_res1_bpb": round(best_val, 6) if math.isfinite(best_val) else None,
        "candidates": eval_summary,
        "weight": 1.0,
        "temp": 1.0,
        **pc,
    }

    del model, opt, mtp, gW_accum, swa_32, swa_22, swa_10, bema_99, loader
    M.reset_compiled_blocks()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if use_ddp:
        dist.barrier()
    return member_rec, curve_log, clock_exhausted


# --------------------------------------------------------------------------------------------- Main
def main():
    t_wall0 = time.perf_counter()
    args = parse_args()

    use_ddp = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if use_ddp:
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=1800))
        else:
            dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=1800))
            device = torch.device("cpu")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rank, world = 0, 1

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
    if use_ddp:
        dist.barrier()

    tmp_dir = None
    try:
        # 1. Start async metadata scanner on rank 0 BEFORE BPE fit/retok (100% overlapped)
        meta_scanner = AsyncMetadataScanner(args.data, timeout_s=300.0, max_docs=args.max_docs) if rank == 0 else None

        # 2. Load source corpus + fit IsoHomoCopyTikTok (V=32,768) on rank 0, broadcast to all ranks
        src_toks, src_offs, src_dir = load_source_corpus(args.data)
        src_tok_path = M.resolve_tokenizer_path(
            os.path.join(src_dir, "tokenizer.json"),
            os.path.join(args.data, "tokenizer.json"),
        )
        src_dec = SourceDecoder(src_tok_path)
        ctok_path = os.path.join(args.out, "copy_tokenizer.json")
        ctok_err = [None]
        if rank == 0:
            try:
                t_bpe0 = time.perf_counter()
                ctok = fit_copy_tokenizer(
                    src_toks, src_offs, src_dec,
                    target_vocab=args.vocab, fit_docs=args.fit_docs, seed=args.seed, max_mb=args.fit_max_mb,
                )
                ctok.save(ctok_path)
                print(f"[setup] CopyTikTok V={ctok.vocab_size} fitted in {time.perf_counter() - t_bpe0:.1f}s", flush=True)
            except Exception as e:
                traceback.print_exc()
                ctok_err[0] = repr(e)
        if use_ddp:
            dist.broadcast_object_list(ctok_err, src=0)
        if ctok_err[0] is not None:
            raise RuntimeError(f"CopyTikTok setup failed on rank 0: {ctok_err[0]}")
        if rank != 0:
            ctok = M.CopyTikTok.load(ctok_path)

        # 3. Fused 1-pass parallel retokenization + 9-class tagging across all ranks
        tagger = FastToolArgsTagger(ctok)
        toks, cats, offs, doc_indices, tmp_dir, retok_s = retok_and_tag_parallel(
            src_toks, src_offs, src_dec, ctok, tagger, args, rank, world, use_ddp
        )
        n_docs = len(offs)
        if rank == 0:
            print(f"[setup] retok+tag {n_docs} docs ({len(toks)/1e6:.1f}M toks) in {retok_s:.1f}s", flush=True)

        # 4. Collect async metadata and build strict unseen-repo resolved=1 validation split
        if rank == 0:
            try:
                res_all, rep_all, ins_all, st_all, meta_info = meta_scanner.collect(len(src_offs), max_wait_s=240.0)
                resolved = res_all[doc_indices]
                repo_ids = rep_all[doc_indices]
                inst_ids = ins_all[doc_indices]
                stratum_ids = st_all[doc_indices]
                # Deterministic unseen-repo split
                uniq_repos = np.unique(repo_ids)
                rng_sp = np.random.default_rng(args.seed + 2026)
                perm_r = rng_sp.permutation(uniq_repos)
                n_val_r = max(1, int(round(len(uniq_repos) * float(args.val_repo_frac)))) if len(uniq_repos) >= 8 else 0
                val_repo_set = set(perm_r[:n_val_r].tolist())
                is_val_doc = np.array([int(r) in val_repo_set for r in repo_ids], dtype=bool)
                train_docs = np.flatnonzero(~is_val_doc)
                val_docs_res1 = np.flatnonzero(is_val_doc & (resolved == 1))
                if len(val_docs_res1) < 8:
                    val_docs_res1 = np.flatnonzero(is_val_doc)
                # Matched seen-train resolved=1 probe docs for memorization-gap monitoring
                seen_res1 = train_docs[resolved[train_docs] == 1]
                if len(seen_res1) < 8:
                    seen_res1 = train_docs
                probe_docs = rng_sp.choice(seen_res1, size=min(len(seen_res1), max(16, args.probe_windows * 2)), replace=False)
                split_obj = (resolved, repo_ids, inst_ids, stratum_ids, train_docs, val_docs_res1, probe_docs, meta_info)
            except Exception as e:
                traceback.print_exc()
                # Safe fallback split so ranks 1-7 never hang at broadcast_object_list
                resolved = np.full(n_docs, -1, dtype=np.int8)
                repo_ids = np.arange(n_docs, dtype=np.int32)
                inst_ids = np.arange(n_docs, dtype=np.int32)
                stratum_ids = np.zeros(n_docs, dtype=np.int32)
                n_val_fb = max(1, min(n_docs // 20, 64)) if n_docs >= 16 else 0
                val_docs_res1 = np.arange(n_docs - n_val_fb, n_docs, dtype=np.int64)
                train_docs = np.arange(0, n_docs - n_val_fb, dtype=np.int64)
                probe_docs = train_docs[:min(len(train_docs), max(16, args.probe_windows * 2))]
                meta_info = {"status": f"fallback_err:{repr(e)}"}
                split_obj = (resolved, repo_ids, inst_ids, stratum_ids, train_docs, val_docs_res1, probe_docs, meta_info)
        else:
            split_obj = None

        if use_ddp:
            box = [split_obj]
            dist.broadcast_object_list(box, src=0)
            split_obj = box[0]
        resolved, repo_ids, inst_ids, stratum_ids, train_docs, val_docs_res1, probe_docs, meta_info = split_obj

        val_windows = build_holdout_windows(toks, cats, offs, val_docs_res1, args.seq_len, args.val_windows)
        probe_windows = build_holdout_windows(toks, cats, offs, probe_docs, args.seq_len, args.probe_windows)

        if rank == 0:
            print(
                f"[data] meta={meta_info} train_docs={len(train_docs)} val_res1_docs={len(val_docs_res1)} "
                f"val_win={len(val_windows)} probe_win={len(probe_windows)}",
                flush=True,
            )

        # 5. Build RepoSlug-Equiv donor bank strictly from `/data/train` training docs (~1s CPU)
        slug_equiv = None
        slug_info = {}
        if args.slug_equiv_prob > 0.0:
            t_se0 = time.perf_counter()
            if rank == 0:
                try:
                    slug_equiv = SE.RepoSlugEquiv(ctok, toks, offs, train_docs)
                    slug_info = slug_equiv.summary()
                    print(
                        f"[setup] RepoSlug-Equiv built in {time.perf_counter() - t_se0:.2f}s: {slug_info}",
                        flush=True,
                    )
                except Exception:
                    traceback.print_exc()
                    slug_equiv = None
                    slug_info = {"status": "fallback_disabled"}
            if use_ddp:
                se_box = [slug_equiv]
                dist.broadcast_object_list(se_box, src=0)
                slug_equiv = se_box[0]

        pb_lens_t = torch.from_numpy(ctok.pb_lens).to(device)

        # Parse ensemble member schedule & budget shares
        member_presets = [x.strip() for x in args.members.split(",") if x.strip()]
        raw_shares = [float(x.strip()) for x in args.member_shares.split(",") if x.strip()]
        if len(raw_shares) != len(member_presets):
            raw_shares = [1.0 / float(len(member_presets))] * len(member_presets)
        share_sum = sum(max(1e-6, s) for s in raw_shares)
        shares = [max(1e-6, s) / share_sum for s in raw_shares]

        # Each member compiles & resets TorchDynamo cleanly inside train_single_member()
        # Wall-clock anchored budget planning so train_wall + score_seconds <= budget_s!
        budget_s = _resolve_budget_seconds(args)
        reserve_post_s = min(660.0, max(180.0, 0.05 * budget_s)) if args.max_steps <= 0 else 0.0
        target_clock_s = max(30.0, budget_s - 8.0)
        wall_deadline = t_wall0 + max(60.0, budget_s - reserve_post_s)

        sig_stop = {"flag": False}
        def _on_sig(signum, frame):
            sig_stop["flag"] = True
        signal.signal(signal.SIGTERM, _on_sig)
        signal.signal(signal.SIGINT, _on_sig)

        # 6. Train each heterogeneous CoreMoE member sequentially under the shared nanotb.clock + wall_deadline
        clock.init(args.out)
        t_members_start = time.perf_counter()
        avail_wall_s = max(30.0, wall_deadline - t_members_start)
        if rank == 0:
            print(
                f"[budget] budget={budget_s:.0f}s setup_wall={t_members_start - t_wall0:.1f}s "
                f"members_wall_budget={avail_wall_s:.1f}s reserve_post={reserve_post_s:.1f}s",
                flush=True,
            )
        members_meta: list[dict] = []
        all_curve_log: list[tuple] = []
        cum_share = 0.0

        def _write_ensemble_manifest(m_list: list[dict], cal_info: dict | None = None):
            emeta = {
                "seq_len": int(args.seq_len),
                "vocab": int(ctok.vocab_size),
                "eos_id": int(ctok.eos_id),
                "members": [
                    {
                        "preset": m["preset"],
                        "weights_file": m["weights_file"],
                        "weight": float(m["weight"]),
                        "temp": float(m["temp"]),
                        "model_config": m["model_config"],
                    }
                    for m in m_list
                ],
                "calibration": cal_info or {},
            }
            tmp_e = os.path.join(args.out, "ensemble.json.tmp")
            with open(tmp_e, "w") as f:
                json.dump(emeta, f, indent=1)
            os.replace(tmp_e, os.path.join(args.out, "ensemble.json"))

        for m_idx, (preset, share) in enumerate(zip(member_presets, shares)):
            clk_start = float(clock.total())
            cum_share += share
            clk_end = target_clock_s if (m_idx == len(member_presets) - 1) else (cum_share * target_clock_s)
            mem_wall_end = (
                wall_deadline
                if (m_idx == len(member_presets) - 1)
                else (t_members_start + cum_share * avail_wall_s - 50.0)
            )
            skip_m = int(
                args.max_steps <= 0
                and ((clk_end <= clk_start + 5.0) or (mem_wall_end <= time.perf_counter() + 20.0))
            )
            sk_t = torch.tensor([skip_m], dtype=torch.int32, device=device)
            if use_ddp:
                dist.broadcast(sk_t, src=0)
            if sk_t.item() != 0:
                if rank == 0:
                    print(f"[M{m_idx}:{preset}] skipped (remaining budget too small)", flush=True)
                break

            member_seed = int(args.seed) + 1009 * m_idx
            m_rec, m_curve, clk_exhausted = train_single_member(
                m_idx=m_idx,
                n_members=len(member_presets),
                preset=preset,
                member_seed=member_seed,
                clk_start=clk_start,
                clk_end=clk_end,
                t_wall0=t_wall0,
                wall_end=mem_wall_end,
                args=args,
                ctok=ctok,
                tagger=tagger,
                toks=toks,
                cats=cats,
                offs=offs,
                train_docs=train_docs,
                resolved=resolved,
                repo_ids=repo_ids,
                inst_ids=inst_ids,
                stratum_ids=stratum_ids,
                val_windows=val_windows,
                probe_windows=probe_windows,
                slug_equiv=slug_equiv,
                pb_lens_t=pb_lens_t,
                sig_stop=sig_stop,
                device=device,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
            )
            members_meta.append(m_rec)
            all_curve_log.extend(m_curve)

            # Immediately persist a valid scoreable ensemble.json after each completed member
            if rank == 0:
                eq_w = 1.0 / float(len(members_meta))
                for mm in members_meta:
                    mm["weight"] = eq_w
                    mm["temp"] = 1.0
                _write_ensemble_manifest(members_meta, {"mode": "intermediate_equal"})
                with open(os.path.join(args.out, "config.json"), "w") as f:
                    json.dump({"model": members_meta[0]["model_config"], "args": vars(args)}, f, indent=1)

            stop_outer = bool(sig_stop["flag"] or clk_exhausted)
            so_t = torch.tensor([1 if stop_outer else 0], dtype=torch.int32, device=device)
            if use_ddp:
                dist.broadcast(so_t, src=0)
            if so_t.item() != 0:
                break

        # 7. Single-pass 3-scalar unseen-repo probability-mixture calibration on exact saved checkpoints
        cal_info: dict = {}
        can_cal = int(
            len(members_meta) >= 1
            and (args.max_steps > 0 or (time.perf_counter() < t_wall0 + budget_s - 420.0))
        )
        cc_t = torch.tensor([can_cal], dtype=torch.int32, device=device)
        if use_ddp:
            dist.broadcast(cc_t, src=0)
        if cc_t.item() != 0:
            weights, temps, cal_info = calibrate_ensemble(
                members_meta=members_meta,
                out_dir=args.out,
                val_windows=val_windows,
                pb_lens_t=pb_lens_t,
                eos_id=int(ctok.eos_id),
                device=device,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
            )
            for mm, wi, ti in zip(members_meta, weights, temps):
                mm["weight"] = float(wi)
                mm["temp"] = float(ti)
        elif rank == 0 and len(members_meta) >= 1:
            cal_info = {"mode": "skipped_wall_guard"}
            print("[cal] skipped (wall-time reserve guard); keeping equal-weight ensemble.json", flush=True)

        # 8. Write final ensemble.json, train_curve.jsonl, and summary.json
        if rank == 0:
            _write_ensemble_manifest(members_meta, cal_info)
            with open(os.path.join(args.out, "train_curve.jsonl"), "w") as f:
                for mi_, st_, ts_, ls_ in all_curve_log:
                    f.write(json.dumps({"member": mi_, "step": st_, "train_seconds": ts_, "train_loss": ls_}) + "\n")
            tot_phys = sum(m["total_params"] for m in members_meta)
            tot_act = sum(m["active_total_params"] for m in members_meta)
            tot_log = sum(m["logical_total_params"] for m in members_meta)
            summ = {
                "n_members": len(members_meta),
                "total_steps": sum(m["steps"] for m in members_meta),
                "total_tokens": sum(m["tokens"] for m in members_meta),
                "train_seconds": round(clock.total(), 2),
                "wall_seconds": round(time.perf_counter() - t_wall0, 2),
                "retok_s": retok_s,
                "slug_equiv": slug_info,
                "calibration": cal_info,
                "ensemble_phys_params": tot_phys,
                "ensemble_active_params": tot_act,
                "ensemble_logical_params": tot_log,
                "members": [
                    {k: v for k, v in m.items() if k != "model_config"}
                    for m in members_meta
                ],
            }
            with open(os.path.join(args.out, "summary.json"), "w") as f:
                json.dump(summ, f, indent=1)
            print("CALIBRATION", json.dumps(cal_info), flush=True)
            print("SUMMARY", json.dumps(summ), flush=True)

        if use_ddp:
            dist.barrier()
    finally:
        if tmp_dir and rank == 0:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
