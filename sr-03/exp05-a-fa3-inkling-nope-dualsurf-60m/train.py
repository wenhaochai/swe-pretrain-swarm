"""Group A (`sr-03`): 60m Pure-Static FA3 Inkling 2 Mini + 100%-NoPE Full-32K + AtomBridge + DualSurface + 2D-Triton SConv.

Key components (`sr-03/exp05-a-fa3-inkling-nope-dualsurf-60m`):
  1. Fused 2-D Triton `inkling_sconv` (`custom_op` opaque to TorchInductor) + Selective Loop Checkpointing (`15/24` visits).
  2. 100% `NoPE` Full-32K (`rope_dim_full=0`) + Partial-RoPE `SWA-1024` (`rope_dim_sliding=32`) + `<eos>`-isolated
     `{t-1, t-2, t}` `AtomBridge` token-identity anchors in `[32:64]` (`causal_check=0.0`, `stateless_check=0.0`).
  3. Compile-away 4-channel subword `DualSurface` (`InSurface` + `SurfHead` + Composed MTP, `0.000 s` eval cost) +
     `RowEq-AdamH` (`0.15`) + `AdamC` (`0.04`, `arXiv 2506.02285`) + `3.0x` Fast Gate Subgroup + Unbiased-MTP (`arXiv 2404.19737`).
  4. Zero-recompile 3-stage schedule (`16384x16x1 -> 32768x8x1 -> 32768x8x2` critical-batch cooldown), `--lr_sched`
     (`clock_wsd` vs `air`, `arXiv 2610.40362`), 4-Way SWA Tournament, and full `try/except` rank-0 collective safety.
"""
import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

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
import cuda_kernels as CK
import inkling_sconv as IS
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
    # Dense Inkling 2 Mini + FA3 Dual-RoPE + 4-Pass Gated VE + Softcap options
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--attn_mode", type=str, default="fa3_rope", choices=["fa3_rope", "rel_bias"])
    ap.add_argument("--rope_theta_sliding", type=float, default=10000.0)
    ap.add_argument("--rope_theta_full", type=float, default=500000.0)
    ap.add_argument("--rope_dim_sliding", type=int, default=32)
    ap.add_argument("--rope_dim_full", type=int, default=0)
    ap.add_argument("--use_atom_bridge", type=int, default=1)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sconv_kernel_size", type=int, default=4)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=3)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=9)
    ap.add_argument("--loop_num_passes", type=int, default=3)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=1)
    ap.add_argument("--ckpt_loop_passes", type=int, default=2)
    ap.add_argument("--ckpt_coda_layers", type=int, default=0)
    ap.add_argument("--use_ve", type=int, default=1)
    ap.add_argument("--ve_num_slots", type=int, default=4)
    ap.add_argument("--ve_gate_dim", type=int, default=32)
    ap.add_argument("--ve_gate_bias_init", type=float, default=-2.0)
    ap.add_argument("--ve_init_std", type=float, default=0.25)
    ap.add_argument("--use_softcap", type=int, default=1)
    ap.add_argument("--moe_scope", type=str, default="none", choices=["core", "all", "none"])
    ap.add_argument("--moe_num_experts", type=int, default=8)
    ap.add_argument("--moe_top_k", type=int, default=2)
    ap.add_argument("--moe_shared_inter", type=int, default=1024)
    ap.add_argument("--moe_routed_inter", type=int, default=1024)
    ap.add_argument("--moe_routed_scale", type=float, default=2.0)
    ap.add_argument("--moe_pass_router", type=int, default=1)
    ap.add_argument("--moe_sconv_router", type=int, default=1)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_surface_head", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--emb_wd", type=float, default=0.04)
    ap.add_argument("--fast_lr_scale", type=float, default=3.0)
    ap.add_argument("--moe_gamma_sign", type=float, default=0.003)
    ap.add_argument("--moe_gamma_prop", type=float, default=0.036)
    ap.add_argument("--moe_bias_freeze_frac", type=float, default=0.85)
    ap.add_argument("--routed_lr_mult", type=float, default=0.85)
    ap.add_argument("--router_lr_scale", type=float, default=0.05)
    ap.add_argument("--router_wd", type=float, default=0.01)
    # Zero-recompile 3-stage progressive context + critical-batch cooldown + Clock-WSD / AIR
    ap.add_argument("--prog_2stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.18)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--stage3_grad_accum", type=int, default=2)
    ap.add_argument("--crit_batch_exp", type=float, default=0.0)
    ap.add_argument("--lr_sched", type=str, default="clock_wsd", choices=["clock_wsd", "air"])
    ap.add_argument("--air_alpha_frac", type=float, default=0.125)
    ap.add_argument("--mtp_end_frac", type=float, default=0.65)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--mom_warm_steps", type=int, default=120)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD + Orphan Damping
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.80)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    # CopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=180.0)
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
    # Pure-BF16 SMEM CE + 4-Way Cooldown SWA + Multi-Point Curve + Equal-Step (`3,349` steps)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.75)
    ap.add_argument("--swa_every", type=int, default=20)
    ap.add_argument("--val_docs", type=int, default=24)
    ap.add_argument("--mid_eval_frac", type=float, default=-1.0)
    ap.add_argument("--eval_curve_fracs", type=str, default="0.26,0.50,0.75")
    ap.add_argument("--target_train_wall", type=float, default=3455.0)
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
        self._init_pid = os.getpid()
        self._packed_fn = None

    def enable_worker_packed_decode(self, min_docs: int = 64, n_docs: int = 0):
        """Initialize Arrow PackedBytes strictly inside forked leaf workers (never before fork)."""
        if self._packed_fn is not None or n_docs < min_docs or os.getpid() == self._init_pid:
            return
        try:
            from itertools import accumulate
            import pyarrow as pa
            import pyarrow.compute as pc

            pa.set_cpu_count(1)
            pa.set_io_thread_count(1)
            pieces = self.pb
            offs = np.fromiter(accumulate(map(len, pieces), initial=0), dtype=np.int64)
            table = pa.Array.from_buffers(
                pa.large_binary(),
                len(pieces),
                [None, pa.py_buffer(offs), pa.py_buffer(b"".join(pieces))],
            )

            def _decode_slice(ids_slice) -> str:
                idx = np.ascontiguousarray(ids_slice, dtype=np.uint32)
                keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
                vals = pc.take(table, keys, boundscheck=True)
                _, v_offs, v_data = vals.buffers()
                end = int(np.frombuffer(v_offs, dtype=np.int64, count=len(idx) + 1)[-1])
                return str(memoryview(v_data)[:end], "utf-8", "replace")

            self._packed_fn = _decode_slice
        except Exception:
            self._packed_fn = False

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        pfn = self._packed_fn
        if pfn:
            return pfn(toks[lo:hi]), has_bos, has_eos
        pb = self.pb
        raw_b = b"".join(map(pb.__getitem__, toks[lo:hi].tolist()))
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_name_str(s: str) -> str:
    eot_pos = s.find("<|eot_id|>")
    u0 = (eot_pos + 10) if (0 <= eot_pos < 16384) else 0
    scan = s[u0:u0 + 32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return ""
    return f"path:{c.most_common(1)[0][0]}"


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    if user_start <= 0:
        eot_pos = s.find("<|eot_id|>")
        if 0 <= eot_pos < 16384:
            user_start = eot_pos + 10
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
    max_mb: float = 48.0,
    tc_frac: float = 0.10,
) -> M.CopyTikTok:
    """Fits lossless IsoHomoCopy-Aligned byte-level BPE across full repo breadth strictly on `--data/train`."""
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
    need = int(est_bytes * 2.6) + (4 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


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
        self.lf_id = tok.token_to_id("\n")
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.think_fast_ok = (
            self.lf_id is not None and self.pb[self.lf_id] == b"\n"
            and self.think_open is not None and self.pb[self.think_open] == b"<think>"
            and self.think_close is not None and self.pb[self.think_close] == b"</think>"
        )
        self.think_slow_tok = np.array([not p or (b"<" in p) for p in self.pb], dtype=bool)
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

    def _think_prefix(self, body_ids: np.ndarray) -> int:
        if not self.think_fast_ok or len(body_ids) == 0:
            return 0
        i = int(body_ids[0] == self.lf_id)
        if len(body_ids) <= i or body_ids[i] != self.think_open:
            return 0
        close = np.flatnonzero(body_ids[i + 1:] == self.think_close)
        end = (i + 1 + int(close[0])) if len(close) > 0 else len(body_ids)
        if self.think_slow_tok[body_ids[i + 1:end]].any():
            return 0
        return end + int(end < len(body_ids))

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
                    skip = self._think_prefix(body_ids)
                    if skip:
                        loc_cat[:skip] = 3
                        body_ids = body_ids[skip:]
                    if len(body_ids) > 0:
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
                                i_s, j_s = ends.searchsorted((a, b), side="right")
                                body_cat[i_s:j_s] = cat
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


def pick_unseen_holdout_docs(offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int):
    """Picks up to `k_holdout` singleton-repo (or singleton-prompt) sessions strictly from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < max(64, k_holdout * 4):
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
        seen_s = set(singletons)
        extra = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in seen_s]
        singletons.extend(extra)
    if len(singletons) < k_holdout:
        seen_s = set(singletons)
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in seen_s]
        singletons.extend(extra2)
    if not singletons:
        return []

    rng = np.random.default_rng((seed, 271828))
    rng.shuffle(singletons)
    return sorted(int(x) for x in singletons[:k_holdout])


def split_and_guard_holdout_docs(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    k_val: int,
    seed: int,
    seq_len: int,
    prev_val=None,
):
    """Selects (or refines on metadata hot-swap) strictly repo-disjoint `val_eval_docs` and `train_excl`."""
    n = len(offs)
    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)

    if prev_val is None:
        raw_hold = pick_unseen_holdout_docs(offs, meta, prompt_hashes, max(0, int(k_val)), seed, seq_len)
        val_docs = sorted(int(x) for x in raw_hold[:int(k_val)])
    else:
        cand_val = [int(d) for d in prev_val if not repos[int(d)] or rc[repos[int(d)]] <= 6]
        val_docs = cand_val if len(cand_val) >= max(4, (len(prev_val) * 3) // 4) else list(prev_val)

    core_hold = set(val_docs)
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
    return val_docs, train_excl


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
    ctx_warmup: int = 128,
    epoch: int = 0,
):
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
    """Exact unrolled logical-visit attention-area cost (accounting for 5:1 sliding-1024 vs full-32K visits)."""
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
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` (`ids, cu, tgt, cat, val`, zero CUDA calls in bg thread)."""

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
            self._thr.join(timeout=3.0)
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
            sl["ids"].clone(),
            sl["cu"][:cu_len].clone(),
            mx,
            sl["tgt"].clone(),
            sl["cat"].clone(),
            sl["val"].clone(),
        )
        self.free_q.put(slot_idx)
        return out


# --------------------- Detached `<tool_call>` TF-MTP-{2,3} + Clock-WSD + Window-Sharded Holdout AgenticBPB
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
    sched: str = "clock_wsd",
    air_alpha_frac: float = 0.125,
):
    warm = min(1.0, float(step) / max(1, warmup_steps))
    if sched == "air":
        # Affine Inverse-square-Root (`AIR`, arXiv 2610.40362):
        # q(k) = (1 + k/alpha)^(-1/2), f(k) = (q(k) - q(K)) / (1 - q(K)), alpha = K/8
        alpha = max(1e-6, float(air_alpha_frac))
        tf_clamp = min(1.0, max(0.0, float(t_frac)))
        q_k = (1.0 + tf_clamp / alpha) ** (-0.5)
        q_K = (1.0 + 1.0 / alpha) ** (-0.5)
        f_k = min(1.0, max(0.0, (q_k - q_K) / max(1e-8, 1.0 - q_K)))
        wsd_f = min_lr_frac + (1.0 - min_lr_frac) * f_k
        cd_prog = 1.0 - f_k
    else:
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

    mom_cd_frac = cd_prog if mom_cooldown else 0.0
    return lr, af, mom_cd_frac


def prepare_holdout_eval_windows(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    doc_indices: np.ndarray,
    ctok: M.CopyTikTok,
    val_docs: list,
    seq_len: int,
    smoke_mode: bool = False,
):
    """Builds exact official-scorer-formula (`assistant_spans -> tool_call_spans -> tool_args_spans`) windows
    strictly on unseen `--data/train` singleton-repo sessions, sorted longest-first for balanced 8-GPU sharding.
    """
    windows = []
    total_arg_bytes = 0
    n_valid_docs = 0
    S = max(1, int(seq_len) // 2)
    for d_idx in val_docs:
        src_i = int(doc_indices[int(d_idx)])
        slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
        text, _, _ = src_dec.decode_body(src_toks, slo, shi)
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 16:
            text = text[:seq_len * 16]
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0:
            continue
        ids_list = ctok.encode(text)
        if len(ids_list) < 2:
            continue
        offs_list = ctok.token_offsets(text)
        if not offs_list or len(offs_list) != len(ids_list):
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        if not bool(a_mask[1:].any()):
            continue
        total_arg_bytes += int(a_bytes)
        n_valid_docs += 1
        n_tok = len(ids_list)
        lo, prev = 0, 0
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            w_ids = ids_list[lo:hi]
            w_mask = a_mask[lo:hi]
            if len(w_ids) > sf and bool(w_mask[sf:].any()):
                windows.append((
                    -len(w_ids),
                    int(d_idx),
                    int(lo),
                    np.asarray(w_ids, dtype=np.int64),
                    int(sf),
                    np.asarray(w_mask[sf:], dtype=bool),
                ))
            if hi == n_tok:
                break
            prev = hi
            lo += S
    windows.sort(key=lambda x: (x[0], x[1], x[2]))
    return windows, total_arg_bytes, n_valid_docs


@torch.no_grad()
def eval_holdout_agentic_bpb(
    model: M.Inkling2Mini,
    windows: list,
    total_arg_bytes: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Window-sharded longest-first exact `bpb_tool_args` evaluation inside `M.eager_sublayers()` (0 recompiles)."""
    t0 = time.perf_counter()
    if total_arg_bytes <= 0 or not windows:
        return 0.0, 0, 0.0
    was_training = model.training
    model.eval()
    eos_id = int(model.c.get("eos_id", M.EOS_ID))
    use_sc = bool(model.c.get("use_softcap", False))
    ln2 = math.log(2.0)
    bits_acc = torch.zeros((), dtype=torch.float64, device=device)
    W_bf16 = model.lm_head.weight.detach().to(torch.bfloat16)

    with M.eager_sublayers():
        for w_item in windows[rank::world]:
            _, _, _, w_ids_np, sf, sel_mask_np = w_item
            ids_2d = torch.from_numpy(w_ids_np).to(device=device, dtype=torch.long).unsqueeze(0)
            cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
            h = model.hidden(ids_2d.reshape(-1), cu, mx)
            sel_rel = torch.from_numpy(np.flatnonzero(sel_mask_np)).to(device=device, dtype=torch.long)
            if sel_rel.numel() > 0:
                pred_pos = sel_rel + (sf - 1)
                tgt_ids = ids_2d[0].index_select(0, sel_rel + sf)
                h_sel = h.index_select(0, pred_pos).to(torch.bfloat16)
                logits_sel = F.linear(h_sel, W_bf16)
                logits_sel = M.softcap_logits(logits_sel) if use_sc else logits_sel.float()
                nll_bits = F.cross_entropy(logits_sel, tgt_ids, reduction="none").to(torch.float64).sum() / ln2
                bits_acc = bits_acc + nll_bits

    if use_ddp and world > 1:
        dist.all_reduce(bits_acc, op=dist.ReduceOp.SUM)
    if was_training:
        model.train()
    bpb = float(bits_acc.item()) / float(total_arg_bytes)
    return bpb, int(total_arg_bytes), round(time.perf_counter() - t0, 3)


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
    src_dec.enable_worker_packed_decode(min_docs=64, n_docs=n_slice)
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
            ids_body = ctok.encode_native(s) if s else ()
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


def run_pre_cuda_fused_setup(args, rank: int, world: int, t_start_epoch: float):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU."""
    global _FUSED_SETUP_CTX
    if os.path.isfile(os.path.join(args.data, "tokens.bin")):
        train_dir = args.data
        data_root = os.path.dirname(os.path.abspath(args.data))
    else:
        train_dir = os.path.join(args.data, "train")
        data_root = args.data
    tok_src_path = M.resolve_tokenizer_path(os.path.join(data_root, "tokenizer.json"), data_root)
    src_toks, src_offs = load_source_tokens(train_dir)
    src_dec = SourceDecoder(tok_src_path)
    ready_flag = os.path.join(args.out, "_setup_ready.json")
    smoke_small = (0 < args.max_steps <= 16)

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        if os.path.exists(ready_flag):
            try:
                os.unlink(ready_flag)
            except OSError:
                pass

        meta_scanner = (
            AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)
            if not smoke_small
            else None
        )

        t_tok0 = time.perf_counter()
        pre_hold_src = set()
        if args.val_docs > 0 and len(src_offs) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(len(src_offs), size=min(128, len(src_offs) // 8), replace=False)
            pre_hold_src = set(int(x) for x in cand_pool)
        eff_fit_docs = min(args.tok_fit_docs, 192) if smoke_small else args.tok_fit_docs
        eff_max_mb = min(args.tok_fit_max_mb, 6.0) if smoke_small else args.tok_fit_max_mb
        ctok = fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=eff_fit_docs,
            seed=args.seed,
            exclude_src_set=pre_hold_src,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=eff_max_mb,
            tc_frac=args.tok_fit_tc_frac,
        )
        ctok.save(os.path.join(args.out, "copy_tiktok.json"))
        ctok.save(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        t_retok0 = time.perf_counter()
        tagger = ToolArgsTokenTagger(ctok)
        n_total = len(src_offs)
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers = min(64, max(1, n_cpu - 2))

        if smoke_small:
            n_use = min(n_total, max(128, args.max_steps * max(8, args.batch) * 8))
            cal_mb_s = 0.0
        else:
            cal_n = min(n_total, 24)
            cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
            cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
            cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
            tc0 = time.perf_counter()
            for s_cal in cal_texts:
                ctok.encode_native(s_cal)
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
        ctok = M.CopyTikTok.load(os.path.join(args.out, "copy_tiktok.json"))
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


def _summarize_moe_biases(model: M.Inkling2Mini) -> dict:
    moes = model.moe_modules()
    if not moes:
        return {"enabled": False}
    b_stack = torch.stack([m.expert_bias.detach().float().cpu() for m in moes], dim=0)  # [L_moe, P, E]
    rw_norms = [round(float(m.router_weight.detach().float().norm().item()), 4) for m in moes]
    out = {
        "enabled": True,
        "n_moe_layers": len(moes),
        "bias_abs_max": round(float(b_stack.abs().max().item()), 5),
        "bias_std_by_pass": [round(float(b_stack[:, p].std().item()), 5) for p in range(b_stack.shape[1])],
        "router_wnorms": rw_norms,
    }
    rl_list = [m.router_lag.detach().float().cpu() for m in moes if m.router_lag is not None]
    if rl_list:
        rl_stack = torch.stack(rl_list, dim=0)
        out["router_lag_abs_max"] = round(float(rl_stack.abs().max().item()), 5)
        out["router_lag_l2"] = round(float(rl_stack.norm().item()), 5)
    return out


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
        # 1. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
        ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        t_tok_fit = float(retok_stats["tok_fit_s"])

        # 2. Initialize CUDA + NCCL (300s collective timeout for Stage-2 compile safety) AFTER forked CPU workers exit
        if use_ddp:
            if torch.cuda.is_available():
                local_rank = int(os.environ["LOCAL_RANK"])
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                dist.init_process_group(
                    "nccl", device_id=device, timeout=datetime.timedelta(seconds=300)
                )
            else:
                dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=300))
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
            torch._dynamo.config.recompile_limit = max(64, int(torch._dynamo.config.recompile_limit))

        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 3. Unseen-Repo Holdout Split (`val_eval_docs`) + Selection Plan
        smoke_small = (0 < args.max_steps <= 16) or (len(offs) < 1024)
        k_val_eval = (min(4, max(2, len(offs) // 32)) if smoke_small else int(args.val_docs)) if args.val_docs > 0 else 0

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != len(src_offs):
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        if rank == 0:
            try:
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                if meta_scanner is not None:
                    raw_meta, meta_s, meta_err = meta_scanner.try_join(max_wait_s=0.05, force_kill=False)
                    meta_pending = (meta_err == "running")
                else:
                    raw_meta, meta_s, meta_err, meta_pending = None, 0.0, "skipped_smoke", False
                if raw_meta is not None:
                    active_meta = _slice_raw_meta(raw_meta)
                else:
                    active_meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))

                val_eval_docs, train_excl_set = split_and_guard_holdout_docs(
                    offs, active_meta, prompt_hashes, k_val_eval, args.seed, args.seq_len
                )
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, active_meta, prompt_hashes, train_excl_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                )
                sel_stats["meta_pending_s1"] = bool(meta_pending)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                plan_pkg = (
                    "ok",
                    shard_of, n_prompts, eff_shards, val_eval_docs, sorted(train_excl_set),
                    p_inc, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending),
                )
            except Exception as exc_s1:
                traceback.print_exc()
                n_d_fb = len(offs)
                val_fb = list(range(min(k_val_eval, max(0, n_d_fb // 8))))
                excl_fb = set(val_fb)
                p_fb = np.ones(n_d_fb, dtype=np.float32)
                for vi in val_fb:
                    p_fb[vi] = 0.0
                plan_pkg = (
                    "ok",
                    np.zeros(n_d_fb, dtype=np.int32), n_d_fb, 1, val_fb, sorted(excl_fb),
                    p_fb, np.zeros(n_d_fb, dtype=np.int32),
                    {"fallback_s1": True, "err": repr(exc_s1), "n_val_eval": len(val_fb)},
                    0.0, f"exc:{exc_s1!r}", False,
                )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            _,
            shard_of, n_prompts, eff_shards, val_eval_docs, train_excl_list,
            p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)

        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)]

        T_final = int(args.seq_len)
        eval_windows, eval_arg_bytes, eval_n_docs = prepare_holdout_eval_windows(
            src_toks, src_offs, src_dec, doc_indices, ctok, val_eval_docs, T_final, smoke_mode=smoke_small
        )

        # 4. Constant-N_loc 3-stage progressive context + critical-batch cooldown (`16384x16x1 -> 32768x8x1 -> 32768x8x2`, 0 recompiles)
        B_final = max(world, (int(args.batch) // world) * world)
        G_base = max(1, int(args.grad_accum))
        G_s3 = max(1, int(args.stage3_grad_accum))
        if args.prog_2stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            if G_s3 > G_base and float(args.stage2_end) < 0.999 and (args.max_steps == 0 or args.max_steps >= 9):
                stages = [
                    (T1, B1, G_base, float(args.stage1_end)),
                    (T_final, B_final, G_base, float(args.stage2_end)),
                    (T_final, B_final, G_s3, 2.0),
                ]
            else:
                stages = [
                    (T1, B1, G_base, float(args.stage1_end)),
                    (T_final, B_final, G_base, 2.0),
                ]
        else:
            stages = [(T_final, B_final, G_base, 2.0)]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _, _) in stages)

        # Exact 24-visit unrolled FA3 attention window profile for serpentine work-matching
        def _phys_win(l_i: int) -> int:
            return -1 if ((l_i + 1) % 6 == 0) else int(args.sliding_window_size)

        logical_layer_windows = (
            [_phys_win(i) for i in range(args.loop_start)]
            + [_phys_win(i) for _ in range(args.loop_num_passes) for i in range(args.loop_start, args.loop_end)]
            + [_phys_win(i) for i in range(args.loop_end, args.layers)]
        )

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=logical_layer_windows,
            )

        epoch_cache = {}
        for (T_s, _, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        # 5. Build Dense / Optional-MoE Inkling 2 Mini + DualSurface + 8x ZeRO-1 ShardedSplitMuonH
        mcfg = dict(
            M.CONFIG,
            vocab=ctok.vocab_size,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            hidden=args.hidden,
            inter=args.inter,
            layers=args.layers,
            heads=args.heads,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            sliding_window_size=args.sliding_window_size,
            attn_mode=args.attn_mode,
            rope_theta_sliding=float(args.rope_theta_sliding),
            rope_theta_full=float(args.rope_theta_full),
            rope_dim_sliding=int(args.rope_dim_sliding),
            rope_dim_full=int(args.rope_dim_full),
            use_atom_bridge=bool(args.use_atom_bridge),
            d_rel=args.d_rel,
            rel_extent=args.rel_extent,
            sconv_kernel_size=args.sconv_kernel_size,
            n_layers_per_attn_res_block=args.n_layers_per_attn_res_block,
            loop_start=args.loop_start,
            loop_end=args.loop_end,
            loop_num_passes=args.loop_num_passes,
            loop_gate_rank=args.loop_gate_rank,
            use_ve=bool(args.use_ve),
            ve_num_slots=int(args.ve_num_slots),
            ve_gate_dim=int(args.ve_gate_dim),
            ve_gate_bias_init=float(args.ve_gate_bias_init),
            ve_init_std=float(args.ve_init_std),
            use_softcap=bool(args.use_softcap),
            moe_scope=args.moe_scope,
            moe_num_experts=args.moe_num_experts,
            moe_top_k=args.moe_top_k,
            moe_shared_inter=args.moe_shared_inter,
            moe_routed_inter=args.moe_routed_inter,
            moe_routed_scale=args.moe_routed_scale,
            moe_pass_router=bool(args.moe_pass_router),
            moe_sconv_router=bool(args.moe_sconv_router),
            use_surface_emb=bool(args.use_surface_emb),
            use_surface_head=bool(args.use_surface_head),
            checkpoint_loop=bool(args.checkpoint_loop),
            ckpt_loop_passes=int(args.ckpt_loop_passes),
            ckpt_coda_layers=int(args.ckpt_coda_layers),
            seq_len=T_final,
        )
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)
        if args.use_surface_emb or args.use_surface_head:
            surf_rows, surf_stats = M.build_surface_rows(ctok)
            surf_stats["use_surface_emb"] = bool(args.use_surface_emb)
            surf_stats["use_surface_head"] = bool(args.use_surface_head)
            if args.use_surface_emb:
                model.set_surface_rows(surf_rows)
            if args.use_surface_head:
                model.set_head_surface_rows(surf_rows)
            model.zero_surface_non_owners_()
        else:
            surf_stats = {"enabled": False}
        model.train()
        p_counts = model.param_counts()
        has_moe = len(model.moe_modules()) > 0

        use_softcap_ce = bool(args.use_softcap)
        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size, int(use_softcap_ce))] = None
        smem_ok = (
            CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device, softcap_on=use_softcap_ce)
            if args.smem_ce
            else False
        )
        sconv_chk = IS.verify_sconv(device) if device.type == "cuda" else {"triton": False}
        attn_tune = M.autotune_inkling_attn(device, mcfg, rank=rank, use_ddp=use_ddp)

        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        opt = OZ.ShardedSplitMuonH(
            model,
            rank=rank,
            world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=int(args.mom_warm_steps),
            routed_lr_mult=float(args.routed_lr_mult),
            router_lr_scale=float(args.router_lr_scale),
            router_wd=float(args.router_wd),
            head_row_eq=float(args.head_row_eq),
            emb_wd=float(args.emb_wd),
            fast_lr_scale=float(args.fast_lr_scale),
        )
        if args.compile and device.type == "cuda":
            opt.warmup_compiled_helpers()

        # Detached `<tool_call>` TF-MTP-{2,3} with isolated zero-copy flat grad buffer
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
                    fused=(device.type == "cuda"),
                )

            mtp_opt = _make_mtp_opt()
            mtp_ws = CK.DenseBF16CEWorkspace(
                chunk=mtp_cap, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
        else:
            mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
            mtp_params = []

        # 10-Category LUTs (`0..8` + `9:args_copy_orphan` in rotated window prefixes `sf > 0`)
        orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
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
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, orphan_w],
            dtype=torch.float32, device=device,
        )
        # CtxHomoConj (`nanotb/213`): disable homoglyph smoothing on scored `<tool_args>` `{6, 7, 9}`
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, False, False, True, False],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=world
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

        def compute_aux_schedules(t_frac: float):
            if t_frac <= args.anneal_start:
                af_dead = 1.0
                af_src = 1.0
            else:
                a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
                af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

            p_cal = min(1.0, max(0.0, (t_frac - args.mtp_end_frac) / max(1e-6, 1.0 - args.mtp_end_frac)))
            w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
            w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args

            if t_frac >= args.mtp_end_frac:
                aux_scale = 0.0
            elif t_frac <= args.stage1_end:
                aux_scale = 1.0
            else:
                aux_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.mtp_end_frac - args.stage1_end)

            beta_conj_cur = (args.beta_conj_max * aux_scale) if has_conj_vocab else 0.0
            lam2_cur = (args.mtp2_weight * aux_scale) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * aux_scale) if use_mtp else 0.0
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

        def run_step(
            batch_or_list, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, lr_ratio_cur: float = 1.0, update_bias: bool = True,
            unbiased_mtp: bool = True, prof_tag=None,
        ):
            microbatches = batch_or_list if isinstance(batch_or_list, list) else [batch_or_list]
            G_acc = len(microbatches)
            do_prof = (prof_tag is not None) and (rank == 0) and (device.type == "cuda")
            if do_prof:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev2 = torch.cuda.Event(enable_timing=True)
                ev3 = torch.cuda.Event(enable_timing=True)
                ev4 = torch.cuda.Event(enable_timing=True)
                ev0.record()

            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur)
            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )
            mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)

            mb_preps = []
            w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            for (ids, cu, mx, tgt, cat_tgt, valid) in microbatches:
                vf = valid.to(torch.float32)
                cat_idx = cat_tgt.long()
                w_tot = w_lut_cur.index_select(0, cat_idx) * vf
                a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf

                if beta_conj_cur > 0.0:
                    raw_phi = phi_lut_gpu.index_select(0, tgt)
                    use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                    conj_tgt = torch.where(use_conj, raw_phi, -1)
                else:
                    conj_tgt = None

                idx2 = idx3 = w2_sel = w3_sel = None
                w2_sum = torch.zeros((), dtype=torch.float32, device=device)
                w3_sum = torch.zeros((), dtype=torch.float32, device=device)
                if mtp_active:
                    N_loc = valid.shape[0]
                    if lam2_cur > 0.0 and N_loc >= 2:
                        valid2 = valid[:-1] & valid[1:]
                        w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                        k2 = min(mtp_cap, N_loc - 1)
                        if unbiased_mtp and (N_loc - 1 > k2):
                            # Uniform random tie-breaking across positive-weight `<tool_args>` positions (`arXiv 2404.19737`)
                            w2_prio = torch.where(w2_cand > 0.0, w2_cand + 1e-4 * torch.rand_like(w2_cand), w2_cand)
                            _, idx2 = torch.topk(w2_prio, k=k2, largest=True, sorted=False)
                            w2_sel = w2_cand.index_select(0, idx2)
                        else:
                            w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                        w2_sum = w2_sel.sum()
                    if lam3_cur > 0.0 and N_loc >= 3:
                        valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                        w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                        k3 = min(mtp_cap, N_loc - 2)
                        if unbiased_mtp and (N_loc - 2 > k3):
                            w3_prio = torch.where(w3_cand > 0.0, w3_cand + 1e-4 * torch.rand_like(w3_cand), w3_cand)
                            _, idx3 = torch.topk(w3_prio, k=k3, largest=True, sorted=False)
                            w3_sel = w3_cand.index_select(0, idx3)
                        else:
                            w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                        w3_sum = w3_sel.sum()

                w_tot_sum = w_tot_sum + w_tot.sum()
                w2_tot_sum = w2_tot_sum + w2_sum
                w3_tot_sum = w3_tot_sum + w3_sum
                mb_preps.append((ids, cu, mx, tgt, w_tot, a_mask, conj_tgt, idx2, w2_sel, idx3, w3_sel))

            w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])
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
            if has_moe:
                model.reset_moe_counts()

            loss_main_tot = None
            moe_accum = None
            for mb_i, (ids, cu, mx, tgt, w_tot, a_mask, conj_tgt, idx2, w2_sel, idx3, w3_sel) in enumerate(mb_preps):
                is_first = (mb_i == 0)
                is_last = (mb_i == G_acc - 1)
                if has_moe and not is_first:
                    model.reset_moe_counts()

                h = model.hidden(ids, cu, mx)
                if do_prof and is_first:
                    ev1.record()

                loss_mb = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work if is_first else None, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True, use_softcap_ce, opt.head_surf_rows,
                    not is_first, is_last, 1.0,
                )

                total_loss_mb = loss_mb
                if mtp_active:
                    W_det = opt.head_act.detach()
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        with torch.no_grad():
                            e1_2 = model.embed_lookup(tgt.index_select(0, idx2)).detach().to(h.dtype)
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt.index_select(0, idx2 + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, use_softcap_ce, None,
                            False, False, 1.0,
                        )
                        total_loss_mb = total_loss_mb + lam2_cur * loss2
                    if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                        m3 = idx3.numel()
                        h3_in = h.index_select(0, idx3)
                        with torch.no_grad():
                            e1_3 = model.embed_lookup(tgt.index_select(0, idx3)).detach().to(h.dtype)
                            e2_3 = model.embed_lookup(tgt.index_select(0, idx3 + 1)).detach().to(h.dtype)
                        z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                        tgt3 = tgt.index_select(0, idx3 + 2)
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                            w_stats[2], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, use_softcap_ce, None,
                            False, False, 1.0,
                        )
                        total_loss_mb = total_loss_mb + lam3_cur * loss3
                if do_prof and is_first:
                    ev2.record()

                total_loss_mb.backward()
                loss_d = loss_mb.detach()
                loss_main_tot = loss_d if loss_main_tot is None else (loss_main_tot + loss_d)

                if has_moe and G_acc > 1:
                    cur_cnts = [[c.clone() if c is not None else None for c in m._last_counts] for m in model.moe_modules()]
                    if moe_accum is None:
                        moe_accum = cur_cnts
                    else:
                        for m_idx, row in enumerate(cur_cnts):
                            for p_i, c_v in enumerate(row):
                                if c_v is not None:
                                    moe_accum[m_idx][p_i] = c_v if moe_accum[m_idx][p_i] is None else (moe_accum[m_idx][p_i] + c_v)

            if has_moe and moe_accum is not None:
                for m_mod, row in zip(model.moe_modules(), moe_accum):
                    for p_i, c_v in enumerate(row):
                        m_mod._last_counts[p_i] = c_v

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
                mom_cd_frac=mom_cd_cur, batch_mult=float(G_acc), lr_ratio=float(lr_ratio_cur),
            )

            moe_stat = None
            if has_moe and update_bias and lr_cur > 0.0 and t_frac_cur < float(args.moe_bias_freeze_frac):
                moe_stat = OZ.update_moe_expert_biases(
                    model,
                    gamma_sign=float(args.moe_gamma_sign),
                    gamma_prop=float(args.moe_gamma_prop),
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
                if G_acc == 1:
                    print(
                        f"[prof_cuda_events {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                        f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                        f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                        flush=True,
                    )
                else:
                    print(
                        f"[prof_cuda_events {prof_tag}] mb1_fwd={ev0.elapsed_time(ev1):.2f}ms "
                        f"G={G_acc}_fwd_bwd={ev0.elapsed_time(ev3):.2f}ms "
                        f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                        flush=True,
                    )
            return loss_main_tot, st, moe_stat

        # 6. Unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes (including peak `T=32768`)
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        seen_warm_shapes = set()
        for s_i, (T_s, B_s, _, _) in enumerate(stages):
            if device.type != "cuda" and s_i > 0:
                break
            if (T_s, B_s) in seen_warm_shapes:
                continue
            seen_warm_shapes.add((T_s, B_s))
            n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
            warm_tf = 0.05 if s_i == 0 else 0.70
            warm_loader = StageLoader(
                toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            )
            for _ in range(n_warm):
                b_warm = warm_loader.next(device)
                run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf, lr_ratio_cur=0.0, update_bias=False)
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
        model.reset_moe_counts()
        model.train()

        cur_stage_idx = 0
        cur_T, cur_B, cur_G, cur_end_frac = stages[0]
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
        )
        first_batch = loader.next(device)

        if rank == 0:
            try:
                n_mtp_p = sum(p.numel() for p in mtp_params)
                print(
                    f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                    f"retok={retok_stats['retok_s']:.1f}s ({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, "
                    f"{retok_stats['total_toks']/1e9:.3f}B toks) meta={meta_s:.1f}s(err={meta_err}) "
                    f"V={ctok.vocab_size} conj={conj_stats} attn={args.attn_mode}"
                    f"(rope={args.rope_dim_sliding}/{args.rope_dim_full},atom={bool(args.use_atom_bridge)}) "
                    f"ve={bool(args.use_ve)} surf=({bool(args.use_surface_emb)},{bool(args.use_surface_head)}) "
                    f"softcap={use_softcap_ce} sconv={sconv_chk.get('triton', False)} lr_sched={args.lr_sched} "
                    f"params_phys={p_counts['total_params']/1e6:.2f}M(ve={p_counts.get('ve_embed_params', 0)/1e6:.2f}M) "
                    f"params_act={p_counts['active_total_params']/1e6:.2f}M "
                    f"params_logical={p_counts['logical_total_params']/1e6:.2f}M(+mtp={n_mtp_p/1e6:.2f}M) "
                    f"attn_backend={attn_tune.get('selected', attn_tune.get('mode', args.attn_mode))} smem_ce={smem_ok}(chunk={ce_chunk_eff}) "
                    f"holdout=(docs={eval_n_docs},wins={len(eval_windows)},arg_bytes={eval_arg_bytes}) "
                    f"stages={stages} sel={sel_stats}",
                    flush=True,
                )
            except Exception:
                traceback.print_exc()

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
            budget_s = min(raw_budget_s - 600.0 if math.isfinite(raw_budget_s) and raw_budget_s > 1200.0 else raw_budget_s,
                           max(25.0, float(args.target_train_wall) - wall_so_far - 14.0))
        else:
            budget_s = max(30.0, raw_budget_s - 620.0) if math.isfinite(raw_budget_s) else raw_budget_s
        post_cal_reserve_s = 10.0 if (args.swa_enable and len(eval_windows) > 0) else 0.5
        step_budget_s = max(10.0, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"train_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s",
                flush=True,
            )

        # 7. Clocked Speedrun Training Loop + Aux-Loss-Free MoE Balancing + 4-Way Cooldown SWA Tournament
        step = 0
        stage_steps = 0
        stage_batches = 0
        loader_batches = 0
        stage_start_s = 0.0
        total_tokens = 0
        stage_log = []
        curve_log = []
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
        elapsed_s = 0.0
        avg_dt = 0.25
        last_sync_step = 0
        last_sync_tot = 0.0
        finalized_in_clock = False
        eval_fracs = []
        if float(args.mid_eval_frac) > 0.0:
            eval_fracs.append(float(args.mid_eval_frac))
        elif str(args.eval_curve_fracs).strip():
            for tok_f in str(args.eval_curve_fracs).split(","):
                tok_f = tok_f.strip()
                if tok_f:
                    vf_c = float(tok_f)
                    if 0.0 < vf_c < 1.0:
                        eval_fracs.append(vf_c)
        eval_fracs = sorted(set(eval_fracs))
        next_eval_idx = 0
        last_moe_stat = None
        swa_info = {"enabled": bool(args.swa_enable), "chosen": "final", "swa_count": 0}

        while True:
            step += 1
            stage_steps += 1
            stage_batches += cur_G
            loader_batches += cur_G
            total_tokens += cur_G * cur_B * cur_T
            if cur_G == 1:
                batch_cur = first_batch if step == 1 else loader.next(device)
                if step == 1:
                    first_batch = None
            else:
                batch_cur = []
                for mb_k in range(cur_G):
                    if step == 1 and mb_k == 0:
                        batch_cur.append(first_batch)
                        first_batch = None
                    else:
                        batch_cur.append(loader.next(device))

            clock.start()

            if args.max_steps > 0:
                t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
                est_tot = elapsed_s + avg_dt
            else:
                est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / max(1.0, step_budget_s))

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
                sched=args.lr_sched,
                air_alpha_frac=float(args.air_alpha_frac),
            )
            if cur_G > 1 and float(args.crit_batch_exp) > 0.0:
                lr_cur = lr_cur * (float(cur_G) ** float(args.crit_batch_exp))
            ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * ratio

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B} G={cur_G}" if stage_steps == 15 else None
            loss, st, moe_stat = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, lr_ratio_cur=ratio, update_bias=True, prof_tag=prof_tag,
            )
            if moe_stat is not None:
                last_moe_stat = moe_stat

            should_finalize_now = (not finalized_in_clock) and (
                (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )

            # Zero-NCCL sharded FP32 cooldown SWA accumulation (also forced in <=16-step smoke runs to test all 3 paths)
            if args.swa_enable and lr_cur > 0.0:
                if (0 < args.max_steps <= 16) or (
                    t_frac_sched >= float(args.swa_start)
                    and (step % max(1, int(args.swa_every)) == 0 or should_finalize_now)
                ):
                    opt.accumulate_swa()

            # Multi-point unseen-repo holdout AgenticBPB curve checkpoints (`~0.25s` each on 8xH100)
            if (
                next_eval_idx < len(eval_fracs)
                and not should_finalize_now
                and not smoke_small
                and t_frac_sched >= eval_fracs[next_eval_idx]
                and len(eval_windows) > 0
                and (args.max_steps > 0 or (step_budget_s - est_tot) > 20.0)
            ):
                cur_ef = eval_fracs[next_eval_idx]
                while next_eval_idx < len(eval_fracs) and t_frac_sched >= eval_fracs[next_eval_idx]:
                    next_eval_idx += 1
                opt.sync_candidate_to_model("final")
                mid_bpb, _, mid_ev_s = eval_holdout_agentic_bpb(
                    model, eval_windows, eval_arg_bytes, device, rank, world, use_ddp
                )
                opt.restore_training_weights()
                model.train()
                if rank == 0:
                    t_mid = float(clock.total())
                    curve_log.append({
                        "tag": "mid_eval",
                        "frac": round(cur_ef, 4),
                        "step": step,
                        "tokens": int(total_tokens),
                        "clock_s": round(t_mid, 2),
                        "holdout_bpb": round(mid_bpb, 6),
                        "eval_s": mid_ev_s,
                    })
                    print(
                        f"[curve] tag=mid_eval frac={cur_ef:.2f} step={step} toks={total_tokens/1e9:.3f}B "
                        f"t={t_mid:.1f}s holdout_bpb={mid_bpb:.6f} eval_s={mid_ev_s:.2f}s",
                        flush=True,
                    )

            # Strictly in-clock 4-way SWA tournament (`final` vs `plain_swa` vs `sphere_swa` vs `half_sphere_swa`)
            if should_finalize_now:
                t_tour0 = time.perf_counter()
                model.eval()
                if args.swa_enable and opt.swa_count >= 2 and len(eval_windows) > 0 and eval_arg_bytes > 0:
                    cand_modes = ["final", "plain_swa", "sphere_swa", "half_sphere_swa"]
                    cand_scores = {}
                    for c_mode in cand_modes:
                        # Synchronized deadline check so all 8 ranks enter/skip together (`0` NCCL mismatch risk)
                        ok_flag = torch.tensor(
                            [1 if (c_mode == "final" or (time.perf_counter() - t_tour0) < 16.0) else 0],
                            dtype=torch.int32, device=device,
                        )
                        if use_ddp:
                            dist.broadcast(ok_flag, src=0)
                        if int(ok_flag.item()) == 0:
                            break
                        opt.sync_candidate_to_model(c_mode)
                        c_bpb, _, _ = eval_holdout_agentic_bpb(
                            model, eval_windows, eval_arg_bytes, device, rank, world, use_ddp
                        )
                        cand_scores[c_mode] = c_bpb

                    best_mode = min(cand_scores.keys(), key=lambda m_k: cand_scores[m_k])
                    if best_mode != "final" and cand_scores[best_mode] >= cand_scores["final"] - 1e-6:
                        best_mode = "final"
                    opt.sync_candidate_to_model(best_mode)
                    swa_info = {
                        "enabled": True,
                        "swa_count": int(opt.swa_count),
                        "chosen": best_mode,
                        "scores": {k: round(v, 6) for k, v in cand_scores.items()},
                        "delta_vs_final": round(cand_scores[best_mode] - cand_scores["final"], 6),
                        "val_arg_bytes": int(eval_arg_bytes),
                        "eval_s": round(time.perf_counter() - t_tour0, 3),
                    }
                    if rank == 0:
                        curve_log.append({
                            "tag": "final_eval",
                            "step": step,
                            "tokens": int(total_tokens),
                            "clock_s": round(float(clock.total()), 2),
                            "holdout_bpb": round(cand_scores[best_mode], 6),
                            "cand_scores": {k: round(v, 6) for k, v in cand_scores.items()},
                        })
                        print(f"[swa_tournament] {swa_info}", flush=True)
                else:
                    opt.sync_candidate_to_model("final")
                    swa_info = {
                        "enabled": bool(args.swa_enable),
                        "swa_count": int(opt.swa_count),
                        "chosen": "final",
                    }
                finalized_in_clock = True

            go = clock.stop()

            near_boundary = (
                step <= 4
                or stage_steps <= 2
                or (step % 8 == 0)
                or (not go)
                or should_finalize_now
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (args.max_steps == 0 and est_tot >= max(0.0, step_budget_s - 25.0))
            )
            if near_boundary:
                if rank == 0:
                    try:
                        ctrl_t[0] = float(clock.total())
                    except Exception:
                        traceback.print_exc()
                        ctrl_t[0] = float(elapsed_s + avg_dt)
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t.item())
                if step > last_sync_step and not should_finalize_now:
                    avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                elapsed_s = new_tot
            else:
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

            if rank == 0 and (step == 1 or step % args.log_every == 0 or finalized_in_clock or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = float(clock.total())
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_batches * cur_B * cur_T) / stg_dt
                loss_val = float(loss.item())
                moe_str = ""
                if last_moe_stat is not None:
                    m_max = float(last_moe_stat["moe_max_load"].item())
                    m_min = float(last_moe_stat["moe_min_load"].item())
                    moe_str = f" moe_load=({m_min:.2f},{m_max:.2f})"
                gn_ve = float(st["gnorm_ve"]) if "gnorm_ve" in st else 0.0
                curve_log.append({
                    "tag": "train",
                    "step": step,
                    "tokens": int(total_tokens),
                    "clock_s": round(tot_r0, 2),
                    "loss": round(loss_val, 5),
                    "args_nll": round(args_nll, 5),
                    "lr": round(lr_cur, 6),
                })
                g_tag = f"x{cur_G}" if cur_G > 1 else ""
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}{g_tag}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={loss_val:.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} swa={opt.swa_count} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f},ve={gn_ve:.2f}){moe_str}",
                    flush=True,
                )

            stop_wall = (args.max_steps == 0 and elapsed_s >= budget_s)
            if finalized_in_clock or not go or stop_wall or (args.max_steps > 0 and step >= args.max_steps):
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stage_log.append({
                    "stage": cur_stage_idx + 1,
                    "T": cur_T,
                    "B": cur_B,
                    "G": cur_G,
                    "steps": stage_steps,
                    "end_s": round(elapsed_s, 2),
                    "step_s": round(stg_dt / max(1, stage_steps), 5),
                    "tokens_per_s": int(round((stage_batches * cur_B * cur_T) / stg_dt)),
                })
                break

            t_frac_next = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, step_budget_s))
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if args.max_steps == 0 and not near_boundary:
                    if rank == 0:
                        try:
                            ctrl_t[0] = float(clock.total())
                        except Exception:
                            traceback.print_exc()
                            ctrl_t[0] = float(elapsed_s + avg_dt)
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t.item())
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = elapsed_s / max(1.0, step_budget_s)
                if t_frac_next >= cur_end_frac:
                    ep_next, frac_next = loader.cursor_state(loader_batches)
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1,
                        "T": cur_T,
                        "B": cur_B,
                        "G": cur_G,
                        "steps": stage_steps,
                        "end_s": round(elapsed_s, 2),
                        "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_batches * cur_B * cur_T) / stg_dt)),
                        "handoff": (int(ep_next), round(float(frac_next), 4)),
                    })

                    next_T, next_B, next_G, next_end_frac = stages[cur_stage_idx + 1]
                    did_hotswap = False

                    # Hot-swap completed background `AsyncMetadataScanner` plan at stage boundary (`00:45 UTC` rank-0 collective safety)
                    if meta_pending:
                        if rank == 0:
                            try:
                                if meta_scanner is not None:
                                    raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=0.25, force_kill=False)
                                else:
                                    raw_m2, meta_s2, meta_err2 = None, 0.0, "no_scanner"
                                still_running = (meta_err2 == "running")
                                if raw_m2 is not None:
                                    act_m2 = _slice_raw_meta(raw_m2)
                                    val2, excl2 = split_and_guard_holdout_docs(
                                        offs, act_m2, prompt_hashes, k_val_eval,
                                        args.seed, args.seq_len, prev_val=val_eval_docs,
                                    )
                                    p_inc2, repo_ids2, sel_stats2 = compute_selection_plan(
                                        offs, act_m2, prompt_hashes, excl2,
                                        T=args.seq_len,
                                        one_win_per_sess=bool(args.one_win_per_sess),
                                        tier_a_frac=args.tier_a_frac,
                                        repo_alpha=args.repo_alpha,
                                        res0_rel=args.res0_rel,
                                        dup_rel=args.dup_rel,
                                    )
                                    sel_stats2["meta_hotswapped"] = True
                                    sel_stats2["n_val_eval"] = len(val2)
                                    hs_pkg = ("swapped", val2, sorted(excl2), p_inc2, repo_ids2, sel_stats2, round(meta_s2, 2), meta_err2)
                                elif still_running:
                                    hs_pkg = ("running", None, None, None, None, None, round(meta_s2, 2), meta_err2)
                                else:
                                    hs_pkg = ("failed", None, None, None, None, None, round(meta_s2, 2), meta_err2)
                            except Exception as exc_hs:
                                traceback.print_exc()
                                hs_pkg = ("failed", None, None, None, None, None, 0.0, f"exc:{exc_hs!r}")
                        else:
                            hs_pkg = None
                        if use_ddp:
                            hs_list = [hs_pkg]
                            dist.broadcast_object_list(hs_list, src=0)
                            hs_pkg = hs_list[0]
                        if hs_pkg[0] == "swapped":
                            did_hotswap = True
                            meta_pending = False
                            _, val_eval_docs, excl2_l, p_inc, repo_ids, sel_stats, meta_s, meta_err = hs_pkg
                            train_excl_set = set(excl2_l)
                            resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                            epoch_cache.clear()
                            eval_windows, eval_arg_bytes, eval_n_docs = prepare_holdout_eval_windows(
                                src_toks, src_offs, src_dec, doc_indices, ctok, val_eval_docs, T_final, smoke_mode=smoke_small
                            )
                            if rank == 0:
                                print(
                                    f"[meta_hotswap] meta_s={meta_s:.1f}s err={meta_err} sel={sel_stats}",
                                    flush=True,
                                )
                        elif hs_pkg[0] == "failed":
                            meta_pending = False
                            meta_s, meta_err = hs_pkg[6], hs_pkg[7]
                            if rank == 0:
                                print(f"[meta_hotswap] kept_intrinsic meta_s={meta_s:.1f}s err={meta_err}", flush=True)

                    need_new_loader = did_hotswap or (next_T != cur_T) or (next_B != cur_B)
                    avg_dt = max(1e-4, avg_dt * (float(next_G) / float(max(1, cur_G))))
                    cur_stage_idx += 1
                    cur_T, cur_B, cur_G, cur_end_frac = next_T, next_B, next_G, next_end_frac
                    stage_steps = 0
                    stage_batches = 0
                    stage_start_s = elapsed_s
                    if need_new_loader:
                        loader.stop()
                        loader_batches = 0
                        loader = StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next,
                            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                        )
                    if rank == 0:
                        print(
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} G={cur_G} "
                            f"(cursor ep={ep_next}, frac={frac_next:.3f}, new_loader={need_new_loader})",
                            flush=True,
                        )

        loader.stop()
        loader = None
        if meta_scanner is not None:
            meta_scanner.close()
            meta_scanner = None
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
            opt.sync_candidate_to_model("final")

        moe_summary = _summarize_moe_biases(model)
        if last_moe_stat is not None:
            moe_summary["last_step_stat"] = {
                "moe_max_load": round(float(last_moe_stat["moe_max_load"].item()), 4),
                "moe_min_load": round(float(last_moe_stat["moe_min_load"].item()), 4),
            }

        # Synchronize and tear down DDP BEFORE rank-0-only checkpoint serialization (`KNOWN_FAILURES` #2 & #6)
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "copy_tiktok.json"))
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            fold_max_diff = model.fold_surface_embedding_()
            head_fold_max_diff = model.fold_head_surface_()
            surf_stats["fold_max_diff"] = round(float(fold_max_diff), 9)
            surf_stats["head_fold_max_diff"] = round(float(head_fold_max_diff), 9)
            mcfg_save = dict(mcfg)
            mcfg_save["use_surface_emb"] = False
            mcfg_save["use_surface_head"] = False
            # Save BF16-consumed trunk/VE/MoE/head matrices in bfloat16 while preserving FP32 for embed, gates, rel, router & norms
            _fp32_keep_suffixes = (
                "router_weight", "router_lag", "expert_bias", "sconv", "sconv_static",
                "res_query", "message_queries", "rel_proj.weight", "up_proj_s.weight", "up_proj_m.weight",
                "ve_gate_w", "ve_gate_b", "atom_q", "atom_k",
            )
            sd_save = {
                k: (
                    v.detach().to(torch.bfloat16).cpu()
                    if (
                        v.is_floating_point()
                        and v.ndim >= 2
                        and k != "embed.weight"
                        and not k.endswith(_fp32_keep_suffixes)
                    )
                    else v.detach().cpu()
                )
                for k, v in model.state_dict().items()
            }
            torch.save(sd_save, os.path.join(args.out, "model.pt"))
            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            cfg_out = {
                "model": mcfg_save,
                "tokenizer_path": tok_src_path,
                "train_summary": {
                    "steps": step,
                    "total_tokens": int(total_tokens),
                    "clock_s": round(t_train_done, 3),
                    "mean_step_s": round(mean_step_s, 5),
                    "tokens_per_s": int(round(overall_tok_s)),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "lr_sched": args.lr_sched,
                    "param_counts": p_counts,
                    "stages": stage_log,
                    "swa_tournament": swa_info,
                    "moe_summary": moe_summary,
                    "surface_emb": surf_stats,
                    "sconv_chk": sconv_chk,
                    "curve": curve_log,
                    "smem_ce": bool(smem_ok),
                    "ce_chunk": int(ce_chunk_eff),
                    "triton_attn": bool(M._HAS_TRITON),
                    "attn_tune": attn_tune,
                    "conj_stats": conj_stats,
                    "selection": sel_stats,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                f"stages={stage_log} swa={swa_info} moe={moe_summary}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if meta_scanner is not None:
            meta_scanner.close()
        if device_ok := (torch.cuda.is_available() and torch.cuda.is_initialized()):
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
