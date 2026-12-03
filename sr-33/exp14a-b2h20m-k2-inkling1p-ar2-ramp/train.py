"""Group B (`sr-33`): Unlooped 12L Inkling 2 Mini (`D=1024`, 12L x 1-pass = 12 untied visits, paired vs `nanotb/364`) + Portable Group B Data Engine.

Builds on `sr-69/exp08-inkling-noloop-60m` (`nanotb/364`, `0.14900`) + `sr-33` Group B Data Toolkit (`groupb_data.py`):
  - Dynamic `IsoHomoCopyTikTok` (`V=32,768`) fitted from scratch on `--data/train` ONLY
  - `R1Safe-Quality` selection (fixes `mean_q[repo]` inflation while preserving `Tier R1` unsolved-only repos)
  - `GoldenPartTile` + `<eos>`-isolated `assemble_and_tag_bin_safe` + `ctx_warmup <= T // 4` (verified via 4-seed OOS `#8720482`)
  - Zero-stall runtime-discovered two-tier `/data/train/extra/` streaming (`extra_worker.py`, §1.2 compliant),
    annealed cleanly to `0.0` strictly before WSD cooldown
  - Post-extra `Power-EMA` + `Sphere-SWA` + disjoint unseen-repo `1/tau*` output-head folding (`0.000s` eval overhead)
  - Group D H100-verified kernels (`inkling_attn_fused`, `inkling_attnres`, `inkling_sconv`, `try_no_ckpt=1`)
  - Pure-static causal LM (zero external lookup add-ons or test-time adaptation).
"""
import os
import tempfile
import time

_T0_IMPORT = time.perf_counter()

# RECENT_FAILURES N3 (nanotb/394): force `=` (NOT setdefault) BEFORE `import torch`/`triton` so
# container overlay TMPDIR/TORCHINDUCTOR_CACHE_DIR cannot trigger fuse-overlayfs EPERM in cpp_builder.
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getpid()}_r{_local_rank_env}"
for _jit_sub in ("tmp", "triton", "inductor", "torch_ext"):
    os.makedirs(f"{_jit_root}/{_jit_sub}", mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = f"{_jit_root}/tmp"
tempfile.tempdir = f"{_jit_root}/tmp"
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import collections
import copy
from datetime import timedelta
import gc
import hashlib
import heapq
import json
import math
import queue
import re
import shutil
import subprocess
import sys
import threading
import traceback
import warnings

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
import groupb_data as GB
import model as M
import optim_zero1 as OZ
try:
    import inkling_static_sconv as _STATIC_SCONV
except Exception:
    _STATIC_SCONV = None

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
    ap.add_argument("--lr_mult", type=float, default=1.00)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    # Scaled Full-Width Unlooped Inkling 2 Mini (`D=1024`, 18 physical layers x 1 pass = 18 untied visits)
    ap.add_argument("--layers", type=int, default=18)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--fourier_rel_near", type=int, default=64)    # Orthonormal DCT-II Split-Band FA3 (sr-03 nanotb/399 552ms 0.14028)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--sconv_kernel", type=int, default=4)
    ap.add_argument("--loop_passes", type=int, default=1)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=15)
    ap.add_argument("--attn_res_block", type=int, default=3)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=1)
    ap.add_argument("--split_checkpoint_loop", type=int, default=1)
    ap.add_argument("--try_no_ckpt", type=int, default=1)   # on 1-pass 18L @32K (~50 GiB), auto-disables ckpt under 62 GiB
    ap.add_argument("--full_attn_every", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=3)   # [L3, L9, L15] boundary-aligned full-32K (nanotb/381)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_out_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_out_scale_init", type=float, default=0.5)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--use_blexmixv", type=int, default=1)       # BoundaryLexMixV (nanotb/351 -0.00565, 52/52 wins, nanotb/386)
    ap.add_argument("--blex_every", type=int, default=3)
    ap.add_argument("--blex_gate_dim", type=int, default=32)
    ap.add_argument("--blex_gate_bias", type=float, default=-4.0)  # DEAD_ENDS nanotb/401 stability guard (boundary-only, quiet init)
    ap.add_argument("--emb_sqrtD", type=int, default=0)          # fix #33e57c7 RMS^2 < eps embed init
    ap.add_argument("--indep_head", type=int, default=1)         # independent lm_head init (nanotb/381, #33e57c7)
    ap.add_argument(
        "--head_bias_mode",
        type=str,
        default="sqrt_repo_frozen",
        choices=["off", "raw_frozen", "sqrt_repo_frozen", "sqrt_repo_learnable"],
    )
    ap.add_argument("--head_bias_mpt", type=float, default=8.0)
    # Constant-32K Schedule (`prog_3stage=0` matches nanotb/381 & nanotb/399 0.14028) + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=0)
    ap.add_argument("--stage3_double_batch", type=int, default=0)   # 0 keeps N_loc=32K so 18Lx1p stays ckpt=0 (~50 GiB)
    ap.add_argument("--stage1_end", type=float, default=0.20)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)  # long 78% linear LR+mom cooldown on sphere-retracted NorMuonH (stable_end=0.22; matches nanotb/399 0.14028, 415 0.14274, 395 0.10257; avoids nanotb/423 +0.01081 regression)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD (Group B portable data engine)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=128)        # 3/3 CRN unseen-repo win (-0.01567 BPB vs hard 8192 mask)
    ap.add_argument("--orphan_ramp_end", type=int, default=4096)   # smooth linear ramp [128, 4096): 0.25 -> 1.00 on mid-doc windows
    ap.add_argument("--orphan_ramp_lo", type=float, default=0.25)
    ap.add_argument("--golden_part_tile", type=int, default=1)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.78)
    ap.add_argument("--repo_alpha", type=float, default=0.35)
    ap.add_argument("--quality_mode", type=str, default="r1safe", choices=["r1safe", "blind_res0", "uniform"])
    ap.add_argument("--q_r1_unsolved", type=float, default=0.65)
    ap.add_argument("--q_r2_res0", type=float, default=0.20)
    ap.add_argument("--res0_rel", type=float, default=0.12)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=90.0)
    # SystemBodyMacro + IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`)
    ap.add_argument("--sys_macro_k", type=int, default=8)  # dynamic §1.2-compliant discovery: compresses recurring 8,049-char system body -> 1 tok (-1,975 tok/doc, -4.13% tokens, +9.1% encode speed, 100% lossless)
    ap.add_argument("--sys_macro_min_chars", type=int, default=256)
    ap.add_argument("--sys_macro_min_frac", type=float, default=0.015)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # Two-tier runtime-discovered `/data/train/extra/` streaming (§1.2 compliant, zero hardcoded subset names)
    ap.add_argument("--extra_mode", type=str, default="curated_anneal", choices=["off", "naive", "tier0_only", "curated_anneal"])
    ap.add_argument("--extra_root", type=str, default="")
    ap.add_argument("--extra_tier0_subsets", type=str, default="auto")
    ap.add_argument("--extra_tier1_subsets", type=str, default="auto")
    ap.add_argument("--extra_body_p", type=float, default=0.45)
    ap.add_argument("--extra_t0_share", type=float, default=0.55)
    ap.add_argument("--extra_anneal_start", type=float, default=0.72)
    ap.add_argument("--extra_zero_frac", type=float, default=0.78)
    ap.add_argument("--extra_pass_gate", type=float, default=1.20)        # Projected effective-primary passes for full extra (0 disables; gates <0.80-pass smoke runs, active from step ~20 on 1h/2.4h/6h)
    ap.add_argument("--extra_pass_gate_width", type=float, default=0.40)
    ap.add_argument("--extra_shard_toks_m", type=float, default=16.0)
    ap.add_argument("--extra_max_toks_t0_b", type=float, default=1.2)
    ap.add_argument("--extra_max_toks_t1_b", type=float, default=1.2)
    ap.add_argument("--extra_max_gb", type=float, default=8.0)
    ap.add_argument("--extra_threads", type=int, default=4)
    ap.add_argument("--extra_norm_v3", type=int, default=1)
    ap.add_argument("--extra_mask_empty_args", type=int, default=1)
    ap.add_argument("--extra_r2_keep", type=float, default=0.45)
    ap.add_argument("--extra_lang_match", type=int, default=0)
    ap.add_argument("--extra_domain_match", type=int, default=2)  # 4-seed #8720482: D2_kept_uniform=2.85890 (best mean, 4/4 lower gap, fixes 3.1x r1 bias); D3=2.87201 null
    ap.add_argument("--extra_trunc_post_submit", type=int, default=0)
    ap.add_argument("--extra_argdense_k", type=int, default=3)
    ap.add_argument("--window_prop_alpha", type=float, default=0.15)  # exact micro-averaged proportional window sampling p(w) ~ n_args(w) + alpha*mean on primary + extra (-0.045..-0.052 BPB vs k=3/unif; <0 disables)
    ap.add_argument("--uniform_loss", type=int, default=0)
    ap.add_argument("--use_static_sconv", type=int, default=0)   # off until sr-54 #1c2c5de N-row dw fix is H100-verified
    ap.add_argument("--split_far", type=int, default=1)          # sr-72@a3f0ccec SplitBand-FA3 (doubly H100-verified on nanotb/381 & 377)
    ap.add_argument("--pema_gamma", type=float, default=4.5)
    ap.add_argument("--temp_cal", type=int, default=1)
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
    ap.add_argument("--swa_k", type=int, default=16)
    ap.add_argument("--swa_start", type=float, default=0.80)
    ap.add_argument("--holdout_docs", type=int, default=64)
    ap.add_argument("--post_reserve_s", type=float, default=60.0)
    ap.add_argument("--target_train_wall", type=float, default=8400.0)   # 2.4h fast-lane multi-epoch (~14.5K st, ~2.5 prim ep, <=9000s hard cap)
    ap.add_argument("--ensemble_spec", type=str, default="k2_fast")             # "" = single model; "k2_fast" | "k3_6h" | JSON list of member override dicts
    ap.add_argument("--ens_beta_grid", type=str, default="0.0,0.25,0.5,0.75,1.0")
    ap.add_argument("--ens_cal_chunk", type=int, default=512)
    ap.add_argument("--max_steps", type=int, default=0)   # 0 = clock-governed 1-hour run (total wall + score <= 3600 s)
    ap.add_argument("--step_wall_cap", type=float, default=8400.0)   # sr-69: step mode stops here (judge kills at 9000 s)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--preflight", type=int, default=1)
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
re_lang = re.compile(rb'"language"\s*:\s*"([^"\\]{1,32})"')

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
    ml = re_lang.search(hdr)
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    lg = ml.group(1).decode("utf-8", "ignore").strip().lower().replace("\t", " ").replace("\n", " ") if ml else ""
    rows.append(f"{rv}\t{rk}\t{ik}\t{lg}\n")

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
                lg = str(d.get("language") or "").strip().lower().replace("\t", " ").replace("\n", " ")
                rows.append(f"{rvi}\t{rk}\t{ik}\t{lg}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        lg = str(d.get("language") or "").strip().lower().replace("\t", " ").replace("\n", " ")
        rows.append(f"{rvi}\t{rk}\t{ik}\t{lg}\n")

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""


class AsyncMetadataScanner:
    """Rank-0 child-process streaming metadata scanner overlapped with BPE fit & parallel retokenization."""

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 90.0):
        self.split_dir = split_dir
        self.expected_n = int(expected_n)
        self.timeout_s = float(timeout_s)
        self.result = None
        self.langs = []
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
            langs = [""] * self.expected_n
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
                        if len(parts) >= 4:
                            langs[n_read] = parts[3]
                    n_read += 1
            if n_read != self.expected_n:
                self.error = f"count_mismatch:{n_read}!={self.expected_n}"
                return None, time.perf_counter() - self._t0, self.error
            self.langs = langs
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
        from source_bytes import PackedBytes
        self._packed = PackedBytes(pb)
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
        return self._packed.text(toks[lo:hi]), has_bos, has_eos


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
    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,
    slice_toks: int = 4096,
    max_mb: float = 48.0,
    tc_frac: float = 0.10,
    sys_macro_k: int = 4,
    sys_macro_min_chars: int = 256,
    sys_macro_min_frac: float = 0.015,
) -> M.CopyTikTok:
    """Fits a lossless SystemBodyMacro + IsoHomoCopy-Aligned byte-level BPE tokenizer strictly on `--data/train`."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    macro_bodies = (
        GB.discover_system_body_macros(
            src_toks, src_offs, src_dec,
            sample_docs=min(len(src_offs), max(256, int(fit_docs))),
            min_chars=int(sys_macro_min_chars),
            min_frac=float(sys_macro_min_frac),
            max_macros=int(sys_macro_k),
            seed=seed,
        )
        if int(sys_macro_k) > 0
        else []
    )
    if macro_bodies:
        print(
            f"[tok] SystemBodyMacro discovered {len(macro_bodies)} recurring system bodies "
            f"(char_lens={[len(m) for m in macro_bodies]})",
            flush=True,
        )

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
    for mb in macro_bodies:
        if mb not in special_set:
            specials.append(mb)
            special_set.add(mb)

    chunks = []
    for s in texts:
        sc = GB.strip_known_macros_text(s, macro_bodies) if macro_bodies else s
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
    shm_dir = os.path.join(os.sep, "dev", "shm")
    for base in (shm_dir, tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


def _cleanup_retok_dir(tmp_dir, rank: int):
    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)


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

    meta = [None, 0, 0.0, None]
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
            meta = [tmp_dir, int(n_use), float(cal_mb_s), None]
        except Exception as exc:
            traceback.print_exc()
            meta = [None, 0, 0.0, repr(exc)]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[3] is not None:
        raise RuntimeError(f"rank-0 retok calibration failed: {meta[3]}")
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

    merge_err = None
    if rank == 0:
        try:
            with open(merged_path, "wb") as f_m:
                f_m.truncate(total_toks * 2)
        except Exception as exc:
            traceback.print_exc()
            merge_err = repr(exc)
    if use_ddp:
        err_box = [merge_err]
        dist.broadcast_object_list(err_box, src=0)
        merge_err = err_box[0]
    if merge_err is not None:
        raise RuntimeError(f"rank-0 merged.u16 init failed: {merge_err}")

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
from atomic_tagger import AtomicThinkMixin


class _BaseToolArgsTokenTagger:
    """Exact byte-level + escape-aware 2-gram 9-category classifier operating on CopyTikTok uint16 slices."""

    def __init__(self, tok: M.CopyTikTok, mask_empty_args: bool = False):
        self.mask_empty_args = bool(mask_empty_args)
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
            canon_ids = np.asarray(self.canon_lut[ids64], dtype=np.int64)
            bg_canon = (canon_ids[:-1] << 24) | canon_ids[1:]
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


class ToolArgsTokenTagger(AtomicThinkMixin, _BaseToolArgsTokenTagger):
    pass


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
    trunc_err = None
    if rank == 0:
        try:
            with open(cats_path, "wb") as f_c:
                f_c.truncate(total_toks)
        except Exception as exc:
            traceback.print_exc()
            trunc_err = repr(exc)
    if use_ddp:
        err_box = [trunc_err]
        dist.broadcast_object_list(err_box, src=0)
        trunc_err = err_box[0]
    if trunc_err is not None:
        raise RuntimeError(f"rank-0 pretag file init failed: {trunc_err}")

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
    n = len(offs)
    if k_holdout <= 0 or n < 8:
        return []
    if n < max(96, k_holdout * 8):
        k_holdout = min(k_holdout, max(2, n // 5))
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(64 if n < 96 else 512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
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
    resampler,
    sess_hashes: np.ndarray,
    one_win_per_sess: bool,
    ctx_warmup: int,
    epoch: int,
    layer_windows=None,
    golden_part_tile: bool = True,
    arg_blk_cs: np.ndarray = None,
    arg_blk: int = 256,
    prop_alpha: float = -1.0,
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins = []
    shard_bounds = [0]
    if eff_shards <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = GB.build_eval_aligned_bins_golden(
                offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                golden_part_tile=golden_part_tile,
                arg_blk_cs=arg_blk_cs, arg_blk=arg_blk, prop_alpha=prop_alpha,
            )
        shard_bounds = [0, len(all_bins)]
    else:
        for sh in range(eff_shards):
            s_idx = np.flatnonzero((shard_of == sh) & keep_mask)
            if len(s_idx) > 0:
                all_bins.extend(
                    GB.build_eval_aligned_bins_golden(
                        offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                        sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                        golden_part_tile=golden_part_tile,
                        arg_blk_cs=arg_blk_cs, arg_blk=arg_blk, prop_alpha=prop_alpha,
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
    canon_lut: np.ndarray = None,
    orphan_ramp_end: int = 0,
    orphan_ramp_lo: float = 0.25,
):
    return GB.assemble_and_tag_bin_safe(
        toks, cats_mmap, segs, T, bos_id, eos_id,
        canon_lut=canon_lut,
        orphan_ramp_end=orphan_ramp_end,
        orphan_ramp_lo=orphan_ramp_lo,
    )


def build_dense_targets(ids_2d: np.ndarray, cats_2d: np.ndarray, elig_tgt_2d: np.ndarray, eos_id: int):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    elig_pred = np.roll(elig_tgt_2d, -1, axis=1)
    elig_u8 = elig_pred if elig_pred.dtype == np.uint8 else (elig_pred.astype(np.uint8) * np.uint8(255))
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (elig_u8 == 0)
    boundary[:, -1] = True
    valid_u8 = np.where(boundary, np.uint8(0), elig_u8)
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid_u8.reshape(-1)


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
        extra_pool=None,
        canon_lut: np.ndarray = None,
        orphan_ramp_end: int = 0,
        orphan_ramp_lo: float = 0.25,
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
        self.canon_lut = canon_lut
        self.orphan_ramp_end = max(0, int(orphan_ramp_end))
        self.orphan_ramp_lo = max(0.0, min(1.0, float(orphan_ramp_lo)))
        self._extra_rng = np.random.default_rng((int(data_seed), int(rank), 271828))

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_ep_steps = max(1, len(self._perm) // self.B)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(start_frac) * n_ep_steps))))
        self._init_ep = self._cur_ep
        self._init_ep_step = self.ep_step
        self._prim_bins_consumed = 0
        self._extra_bins_consumed = 0

        self._pin = torch.cuda.is_available()
        self._slots = []
        for _ in range(self.RING_DEPTH):
            self._slots.append({
                "ids": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cu": torch.empty(self.N_loc + 1, dtype=torch.int32, pin_memory=self._pin),
                "tgt": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cat": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
                "val": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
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

    def _run(self):
        ep = self._cur_ep
        pos = self.ep_step
        prim_j = 0
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=np.uint8)
        ramp_end_eff = min(self.orphan_ramp_end, max(1, T // 4)) if self.orphan_ramp_end > 0 else 0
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

                # Group B StageLoader primary cursor-skip fix (#fba50d8, #45d917c):
                # Advance (ep, pos, prim_j) ONLY when a primary bin is actually drawn so extra/ never skips primary bins.
                p_t0, p_t1 = self.extra_pool.current_probs() if self.extra_pool is not None else (0.0, 0.0)
                for j in range(self.bl):
                    u_ex = float(self._extra_rng.random()) if (p_t0 > 0.0 or p_t1 > 0.0) else 1.0
                    if u_ex < p_t0:
                        ids_1d, cats_1d, elig_1d = self.extra_pool.sample_bin(0, T, self.bos_id, self.eos_id)
                        self._extra_bins_consumed += 1
                    elif u_ex < p_t0 + p_t1:
                        ids_1d, cats_1d, elig_1d = self.extra_pool.sample_bin(1, T, self.bos_id, self.eos_id)
                        self._extra_bins_consumed += 1
                    else:
                        self._load_epoch(ep)
                        if pos >= self.n_ep_steps:
                            ep += 1
                            pos = 0
                            prim_j = 0
                            self._load_epoch(ep)
                        b_idx = int(self._perm[pos * self.B + self.lo + prim_j])
                        prim_j += 1
                        if prim_j >= self.bl:
                            prim_j = 0
                            pos += 1
                        self._prim_bins_consumed += 1
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                            canon_lut=self.canon_lut,
                            orphan_ramp_end=ramp_end_eff,
                            orphan_ramp_lo=self.orphan_ramp_lo,
                        )
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d if elig_1d.dtype == np.uint8 else (elig_1d.astype(np.uint8) * np.uint8(255))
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


def _stratified_doc_window_starts(L: int, T_w: int, stride: int, max_windows: int):
    """Stratified early+late window starts covering BOTH initial exploration and final edit/patch turns."""
    if L <= T_w or max_windows <= 1:
        return [0]
    last_pos = max(stride, L - T_w)
    if max_windows == 2 or last_pos <= stride:
        return [0, last_pos]
    starts = []
    for wi in range(max_windows):
        p = int(round(last_pos * (wi / float(max_windows - 1))))
        if not starts or p > starts[-1]:
            starts.append(p)
    return starts


def _stratified_eval_windows(doc_ids, cats_mmap: np.ndarray, offs: np.ndarray, T_w: int, stride: int, max_windows: int = 2):
    """Build flat `(w_len, a_lo, a_hi, arg_rel)` list covering early+late windows with judge-matched `sf`."""
    all_windows = []
    for d in doc_ids:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        L = hi - lo
        if L < 4:
            continue
        prev_end = 0
        for pos in _stratified_doc_window_starts(L, T_w, stride, max_windows):
            end = min(L, pos + T_w)
            w_len = end - pos
            if pos == 0:
                sf = 1
            elif pos < prev_end:
                sf = max(1, prev_end - pos)
            else:
                sf = max(1, min(w_len - 1, stride))
            if sf < w_len:
                w_cats = cats_mmap[lo + pos:lo + end]
                arg_rel = np.flatnonzero(((w_cats == 6) | (w_cats == 7)) & (np.arange(w_len) >= sf))
                if len(arg_rel) > 0:
                    all_windows.append((w_len, int(lo + pos), int(lo + end), arg_rel))
            prev_end = max(prev_end, end)
            if end >= L:
                break
    return all_windows


def _filter_docs_with_args(doc_ids, cats_mmap: np.ndarray, offs: np.ndarray, T_w: int, stride: int, max_windows: int = 2):
    kept = []
    for d in doc_ids:
        lo, hi = int(offs[d, 0]), int(offs[d, 1])
        L = hi - lo
        if L < 8:
            continue
        n_arg = 0
        for pos in _stratified_doc_window_starts(L, T_w, stride, max_windows):
            end = min(L, pos + T_w)
            c = cats_mmap[lo + pos:lo + end]
            n_arg += int(np.sum((c == 6) | (c == 7)))
            if n_arg >= 8:
                break
        if n_arg >= 8:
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

    # KNOWN_FAILURES.md #2: build flat stratified window list sorted longest-first and shard by WINDOW across DDP ranks
    all_windows = _stratified_eval_windows(doc_ids_eval, cats_mmap, offs, T_w, stride, max_windows=max_windows)
    all_windows.sort(key=lambda x: -x[0])
    local_windows = all_windows[rank::world]

    pad_np = np.empty(eval_len, dtype=np.int64)
    tot_nll = 0.0
    tot_bytes = 0
    W_bf16 = mdl.lm_head.weight.to(torch.bfloat16 if device.type == "cuda" else torch.float32)
    b_bf16 = mdl.lm_head.bias.to(W_bf16.dtype) if mdl.lm_head.bias is not None else None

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
        logits_arg = F.linear(h_arg, W_bf16, b_bf16).float()
        tot_nll += float(F.cross_entropy(logits_arg, tgt_t, reduction="sum").item())
        tot_bytes += int(pb_lens[tgt_np].sum())

    t_vec = torch.tensor([tot_nll, float(tot_bytes)], dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(t_vec, op=dist.ReduceOp.SUM)
    b_all = float(t_vec[1].item())
    return float(t_vec[0].item()) / (b_all * math.log(2.0)) if b_all > 0 else 99.0


@torch.no_grad()
def fit_static_temperature_oos(
    mdl: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    doc_ids_tau,
    fixed_N_loc: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    max_windows: int = 2,
):
    """Fit pure-static scalar temperature `tau*` on disjoint unseen-repo `doc_ids_tau` for zero-cost `lm_head` folding."""
    if not doc_ids_tau:
        return 1.0, 0.0, 0.0
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
    T_w = int(mdl.c["seq_len"])
    eval_len = max(T_w, int(fixed_N_loc))
    stride = max(1, T_w // 2)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)

    all_windows = _stratified_eval_windows(doc_ids_tau, cats_mmap, offs, T_w, stride, max_windows=max_windows)
    all_windows.sort(key=lambda x: -x[0])
    local_windows = all_windows[rank::world]

    taus = np.linspace(0.80, 1.28, 25, dtype=np.float64)
    nll_grid = np.zeros(len(taus), dtype=np.float64)
    tot_bytes = 0
    pad_np = np.empty(eval_len, dtype=np.int64)
    W_bf16 = mdl.lm_head.weight.to(torch.bfloat16 if device.type == "cuda" else torch.float32)
    b_bf16 = mdl.lm_head.bias.to(W_bf16.dtype) if mdl.lm_head.bias is not None else None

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
        logits_arg = F.linear(h.index_select(0, pred_idx), W_bf16, b_bf16).float()
        tot_bytes += int(pb_lens[tgt_np].sum())
        for ti, tau in enumerate(taus):
            nll_grid[ti] += float(F.cross_entropy(logits_arg / float(tau), tgt_t, reduction="sum").item())

    red = torch.tensor(np.append(nll_grid, float(tot_bytes)), dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(red, op=dist.ReduceOp.SUM)
    red_np = red.cpu().numpy()
    b_all = float(red_np[-1])
    if b_all <= 0.0:
        return 1.0, 0.0, 0.0
    bpbs = red_np[:-1] / (b_all * math.log(2.0))
    idx_one = int(np.argmin(np.abs(taus - 1.0)))
    bpb_one = float(bpbs[idx_one])
    best_i = int(np.argmin(bpbs))
    bpb_best = float(bpbs[best_i])
    tau_best = float(taus[best_i])
    if bpb_one - bpb_best < 5e-5:
        return 1.0, bpb_one, bpb_one
    return tau_best, bpb_one, bpb_best


_ENSEMBLE_PRESETS = {
    # 2.4h fast-lane (<=9,000s): K=2 heterogeneous 1-pass AttnRes-v2 + DCT-II FA3 Inkling 2 Mini
    #   m0: Wide-12L x 1280D, 5:1-macro-aligned block=6 (sr-10/exp07 #1 1h geometry 0.13787 + DCT-FA3 speed!)
    #   m1: Deep-18L x 1024D, block=3 (nanotb/399 0.14028 + nanotb/429 ARv2 446 ms/step!)
    "k2_fast": [
        {
            "name": "m0_wide12Lx1280_b6",
            "layers": 12, "hidden": 1280, "mlp_dim": 3840,
            "heads": 20, "kv_heads": 5, "head_dim": 64,
            "attn_res_block": 6,
            "loop_start": 0, "loop_end": 12,
            "full_attn_every": 6, "full_attn_offset": 5,
            "seed_offset": 0,
            "extra_anneal_start": 0.62, "extra_zero_frac": 0.78, "swa_start": 0.80,
            "wall_frac": 0.48,
        },
        {
            "name": "m1_deep18Lx1024_b3",
            "layers": 18, "hidden": 1024, "mlp_dim": 3072,
            "heads": 16, "kv_heads": 4, "head_dim": 64,
            "attn_res_block": 3,
            "loop_start": 3, "loop_end": 15,
            "full_attn_every": 6, "full_attn_offset": 3,
            "seed_offset": 1009,
            "extra_anneal_start": 0.70, "extra_zero_frac": 0.86, "swa_start": 0.84,
            "wall_frac": 0.52,
        },
    ],
    # 6h long-lane (<=21,600s): K=3 heterogeneous 1-pass AttnRes-v2 + DCT-II FA3 Inkling 2 Mini
    #   (Wide-12Lx1280 b6 + Deep-24Lx1024 b6 + Med-18Lx1152 GQA=3 b3: max depth/width/GQA/block/cooldown diversity)
    "k3_6h": [
        {
            "name": "m0_wide12Lx1280_b6",
            "layers": 12, "hidden": 1280, "mlp_dim": 3840,
            "heads": 20, "kv_heads": 5, "head_dim": 64,
            "attn_res_block": 6,
            "loop_start": 0, "loop_end": 12,
            "full_attn_every": 6, "full_attn_offset": 5,
            "seed_offset": 0,
            "extra_anneal_start": 0.60, "extra_zero_frac": 0.76, "swa_start": 0.78,
            "wall_frac": 0.30,
        },
        {
            "name": "m1_deep24Lx1024_b6",
            "layers": 24, "hidden": 1024, "mlp_dim": 3072,
            "heads": 16, "kv_heads": 4, "head_dim": 64,
            "attn_res_block": 6,
            "loop_start": 0, "loop_end": 24,
            "full_attn_every": 6, "full_attn_offset": 5,
            "seed_offset": 1009,
            "extra_anneal_start": 0.66, "extra_zero_frac": 0.82, "swa_start": 0.82,
            "wall_frac": 0.36,
        },
        {
            "name": "m2_med18Lx1152_gqa3",
            "layers": 18, "hidden": 1152, "mlp_dim": 3456,
            "heads": 18, "kv_heads": 6, "head_dim": 64,
            "attn_res_block": 3,
            "loop_start": 3, "loop_end": 15,
            "full_attn_every": 6, "full_attn_offset": 3,
            "seed_offset": 2027,
            "extra_anneal_start": 0.70, "extra_zero_frac": 0.86, "swa_start": 0.84,
            "wall_frac": 0.34,
        },
    ],
}


def _resolve_ensemble_specs(args):
    """Resolve `--ensemble_spec` into `[(name, m_args, wall_frac), ...]`. Empty spec -> exact single-model `K=1`."""
    raw = str(getattr(args, "ensemble_spec", "") or "").strip()
    if not raw:
        return [("m0", args, 1.0)]
    if raw in _ENSEMBLE_PRESETS:
        spec_list = _ENSEMBLE_PRESETS[raw]
    else:
        spec_list = json.loads(raw)
        if not isinstance(spec_list, list) or len(spec_list) == 0:
            raise ValueError(f"--ensemble_spec must be a preset or non-empty JSON list, got: {raw[:80]}")

    raw_fracs = [max(1e-3, float(s.get("wall_frac", 1.0 / len(spec_list)))) for s in spec_list]
    f_sum = sum(raw_fracs)
    norm_fracs = [f / f_sum for f in raw_fracs]
    K = len(spec_list)

    resolved = []
    tot_steps = int(args.max_steps)
    assigned_steps = 0
    for mi, (sp, wf) in enumerate(zip(spec_list, norm_fracs)):
        m_args = copy.deepcopy(args)
        name = str(sp.get("name", f"m{mi}"))
        for k, v in sp.items():
            if k in ("name", "wall_frac"):
                continue
            if hasattr(m_args, k):
                setattr(m_args, k, v)
        so = int(sp.get("seed_offset", mi * 1009))
        m_args.seed_offset = so
        m_args.seed = int(args.seed) + so
        if tot_steps > 0 and "max_steps" not in sp:
            if mi == K - 1:
                m_args.max_steps = max(1, tot_steps - assigned_steps)
            else:
                ms = max(1, int(round(tot_steps * wf)))
                ms = min(ms, max(1, tot_steps - assigned_steps - (K - 1 - mi)))
                m_args.max_steps = ms
                assigned_steps += ms
        resolved.append((name, m_args, wf))
    return resolved


def _build_simplex_weight_grid(K: int):
    """Deterministic simplex candidates with uniform `[1/K]*K` at index 0, plus singletons and lattice points."""
    unif = tuple(round(1.0 / K, 6) for _ in range(K))
    grid = [unif]
    seen = {tuple(round(x, 4) for x in unif)}

    def _add(w):
        s = sum(w)
        wn = tuple(float(x) / s for x in w)
        key = tuple(round(x, 4) for x in wn)
        if key not in seen:
            seen.add(key)
            grid.append(wn)

    for k in range(K):
        oh = [0.0] * K
        oh[k] = 1.0
        _add(oh)

    if K == 2:
        for w0 in (0.15, 0.25, 0.30, 0.35, 0.40, 0.45, 0.55, 0.60, 0.65, 0.70, 0.75, 0.85):
            _add((w0, 1.0 - w0))
    elif K == 3:
        for i in range(1, 9):
            for j in range(1, 10 - i):
                k_i = 10 - i - j
                if k_i >= 1:
                    _add((i / 10.0, j / 10.0, k_i / 10.0))
    else:
        for k in range(K):
            w = [0.5 / (K - 1)] * K
            w[k] = 0.5
            _add(w)
            w2 = [0.7 / (K - 1)] * K
            w2[k] = 0.3
            _add(w2)
    return grid


@torch.no_grad()
def calibrate_ensemble_oos(
    models,
    member_taus,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    doc_ids_tau,
    fixed_N_loc: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    beta_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
    max_windows: int = 2,
    cal_chunk: int = 512,
):
    """2-fold document-disjoint OOS calibration of hybrid linear/PoE blend `(weights*, beta_geo*)` on `val_tau_docs`."""
    K = len(models)
    unif_w = [1.0 / K] * K
    if K < 2 or len(doc_ids_tau) < 2:
        return unif_w, 0.0, {"enabled": False, "reason": "insufficient_docs_or_members", "n_docs": int(len(doc_ids_tau))}

    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
    T_w = min(int(m.c["seq_len"]) for m in models)
    eval_len = max(T_w, int(fixed_N_loc))
    stride = max(1, T_w // 2)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)

    # Document-disjoint 2-fold assignment: all windows from the same document belong to the SAME fold
    all_windows = []
    for doc_idx, d in enumerate(doc_ids_tau):
        fold = int(doc_idx % 2)
        for w_len, a_lo, a_hi, arg_rel in _stratified_eval_windows([d], cats_mmap, offs, T_w, stride, max_windows=max_windows):
            all_windows.append((w_len, a_lo, a_hi, arg_rel, fold))
    all_windows.sort(key=lambda x: -x[0])
    local_windows = all_windows[rank::world]

    w_grid = _build_simplex_weight_grid(K)
    betas = sorted(set(float(min(1.0, max(0.0, b))) for b in beta_grid))
    if 0.0 not in betas:
        betas = [0.0] + betas

    cands = []
    cand_by_w = []
    for wi, w in enumerate(w_grid):
        is_singleton = sum(1 for x in w if x > 1e-6) == 1
        w_betas = [0.0] if is_singleton else betas
        c_indices = []
        for bg in w_betas:
            c_indices.append((len(cands), bg))
            cands.append((w, bg))
        cand_by_w.append((w, c_indices))

    n_cands = len(cands)
    nll_fold = np.zeros((2, n_cands), dtype=np.float64)
    bytes_fold = np.zeros(2, dtype=np.float64)
    member_nll = np.zeros(K, dtype=np.float64)

    W_list = [m.lm_head.weight.to(torch.bfloat16 if device.type == "cuda" else torch.float32) for m in models]
    b_list = [
        (m.lm_head.bias.to(W_list[mi].dtype) if m.lm_head.bias is not None else None)
        for mi, m in enumerate(models)
    ]
    inv_taus = [1.0 / max(1e-4, float(t)) for t in member_taus]
    pad_np = np.empty(eval_len, dtype=np.int64)
    chunk_sz = max(32, int(cal_chunk))

    for w_len, a_lo, a_hi, arg_rel, fold in local_windows:
        pad_np.fill(bos_id)
        pad_np[:w_len] = toks[a_lo:a_hi]
        _pad_tail_2048(pad_np, w_len, eval_len, eos_id)
        ids_1d = torch.from_numpy(pad_np).to(device=device, dtype=torch.long)
        cu, mx = M.doc_boundaries(ids_1d.view(1, eval_len), eos_id=eos_id)
        h_list = [m.hidden(ids_1d, cu, mx) for m in models]

        pred_idx_all = torch.from_numpy(arg_rel - 1).to(device=device, dtype=torch.long)
        tgt_np_all = np.asarray(toks[a_lo + arg_rel], dtype=np.int64)
        tgt_t_all = torch.from_numpy(tgt_np_all).to(device=device, dtype=torch.long)
        bytes_fold[fold] += float(pb_lens[tgt_np_all].sum())

        n_arg = int(pred_idx_all.shape[0])
        for s in range(0, n_arg, chunk_sz):
            e = min(n_arg, s + chunk_sz)
            p_c = pred_idx_all[s:e]
            t_c = tgt_t_all[s:e]
            ar_c = torch.arange(e - s, device=device, dtype=torch.long)

            lp_list = []
            for mi in range(K):
                z_c = F.linear(h_list[mi].index_select(0, p_c).to(W_list[mi].dtype), W_list[mi], b_list[mi]).float()
                if inv_taus[mi] != 1.0:
                    z_c.mul_(inv_taus[mi])
                lp_k = F.log_softmax(z_c, dim=-1)
                member_nll[mi] += float((-lp_k[ar_c, t_c]).sum().item())
                lp_list.append(lp_k)

            for w, c_indices in cand_by_w:
                need_poe = any(bg > 0.0 for _, bg in c_indices)
                log_lin = None
                log_poe = None
                for mi in range(K):
                    wm = float(w[mi])
                    if wm <= 1e-8:
                        continue
                    lp_k = lp_list[mi]
                    lw = math.log(wm)
                    if log_lin is None:
                        log_lin = lp_k + lw
                        if need_poe:
                            log_poe = lp_k * wm
                    else:
                        log_lin = torch.logaddexp(log_lin, lp_k + lw)
                        if need_poe:
                            log_poe.add_(lp_k, alpha=wm)
                for ci, bg in c_indices:
                    if bg <= 0.0:
                        nll_fold[fold, ci] += float((-log_lin[ar_c, t_c]).sum().item())
                    elif bg >= 1.0:
                        nll_fold[fold, ci] += float(F.cross_entropy(log_poe, t_c, reduction="sum").item())
                    else:
                        hyb = log_lin * (1.0 - bg) + log_poe * bg
                        nll_fold[fold, ci] += float(F.cross_entropy(hyb, t_c, reduction="sum").item())

    red = torch.tensor(
        np.concatenate([nll_fold.reshape(-1), bytes_fold, member_nll]),
        dtype=torch.float64,
        device=device,
    )
    if use_ddp and world > 1:
        dist.all_reduce(red, op=dist.ReduceOp.SUM)
    red_np = red.cpu().numpy()
    nll_fold = red_np[: 2 * n_cands].reshape(2, n_cands)
    bytes_fold = red_np[2 * n_cands : 2 * n_cands + 2]
    member_nll = red_np[2 * n_cands + 2 :]

    tot_bytes = float(bytes_fold[0] + bytes_fold[1])
    if tot_bytes <= 0.0:
        return unif_w, 0.0, {"enabled": False, "reason": "zero_bytes", "n_docs": int(len(doc_ids_tau))}

    member_bpbs = [round(float(member_nll[mi]) / (tot_bytes * math.log(2.0)), 6) for mi in range(K)]
    tot_nll = nll_fold[0] + nll_fold[1]
    unif_bpb = float(tot_nll[0]) / (tot_bytes * math.log(2.0))

    if bytes_fold[0] > 0.0 and bytes_fold[1] > 0.0:
        c0 = int(np.argmin(nll_fold[0]))
        c1 = int(np.argmin(nll_fold[1]))
        oos_tuned_bpb = float(nll_fold[1, c0] + nll_fold[0, c1]) / (tot_bytes * math.log(2.0))
        oos_gain = unif_bpb - oos_tuned_bpb
        adopt_tuned = bool(oos_gain >= 2e-4)
    else:
        oos_tuned_bpb = unif_bpb
        oos_gain = 0.0
        adopt_tuned = False

    if adopt_tuned:
        best_c = int(np.argmin(tot_nll))
        chosen_w = [round(float(x), 6) for x in cands[best_c][0]]
        chosen_bg = float(cands[best_c][1])
        chosen_bpb = float(tot_nll[best_c]) / (tot_bytes * math.log(2.0))
    else:
        chosen_w = [round(float(x), 6) for x in unif_w]
        chosen_bg = 0.0
        chosen_bpb = unif_bpb

    info = {
        "enabled": adopt_tuned,
        "n_docs": int(len(doc_ids_tau)),
        "member_bpbs": member_bpbs,
        "unif_linear_bpb": round(unif_bpb, 6),
        "oos_tuned_bpb": round(oos_tuned_bpb, 6),
        "oos_gain_vs_unif": round(oos_gain, 6),
        "chosen_bpb_in_sample": round(chosen_bpb, 6),
        "weights": chosen_w,
        "beta_geo": round(chosen_bg, 4),
    }
    return chosen_w, chosen_bg, info


def _build_inkling_cfg(args, vocab_size: int, bos_id: int, eos_id: int, seq_len: int) -> dict:
    hd = int(args.head_dim)
    d_rel = int(args.d_rel)
    n_layers = int(args.layers)
    ls_i = min(int(args.loop_start), n_layers)
    le_i = min(int(args.loop_end), n_layers)
    return dict(
        M.CONFIG,
        vocab=int(vocab_size),
        bos_id=int(bos_id),
        eos_id=int(eos_id),
        hidden=int(args.hidden),
        inter=int(args.mlp_dim),
        layers=n_layers,
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=hd,
        seq_len=int(seq_len),
        sliding_window_size=int(args.sliding_window),
        d_rel=d_rel,
        rel_extent=int(args.rel_extent),
        fourier_rel_near=int(args.fourier_rel_near),
        fourier_rel_freqs=int(args.fourier_rel_freqs),
        qk_l2_clip_threshold=round(2.0 * math.sqrt(hd), 6),
        rel_l2_clip_threshold=round(2.0 * math.sqrt(d_rel), 6),
        sconv_kernel_size=int(args.sconv_kernel),
        loop_num_passes=int(args.loop_passes),
        loop_start=ls_i,
        loop_end=le_i,
        n_layers_per_attn_res_block=int(args.attn_res_block),
        loop_gate_rank=int(args.loop_gate_rank),
        checkpoint_loop=bool(args.checkpoint_loop),
        split_checkpoint_loop=bool(args.split_checkpoint_loop),
        full_attn_every=int(args.full_attn_every),
        full_attn_offset=int(args.full_attn_offset),
        sublayer_scale=bool(args.sublayer_scale),
        attn_out_scale_init=float(args.attn_out_scale_init),
        mlp_out_scale_init=float(args.mlp_out_scale_init),
        use_smear=bool(args.use_smear),
        use_blexmixv=bool(args.use_blexmixv),
        blex_every=int(args.blex_every),
        blex_gate_dim=int(args.blex_gate_dim),
        blex_gate_bias=float(args.blex_gate_bias),
        emb_sqrtD=bool(args.emb_sqrtD),
        indep_head=bool(args.indep_head),
        use_head_bias=(str(args.head_bias_mode) != "off"),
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
    b_pf = pf_model.lm_head.bias
    if b_pf is not None and str(args.head_bias_mode) != "sqrt_repo_learnable":
        b_pf.requires_grad_(False)
    loss_pf = CK.FusedDenseBF16CE.apply(
        h_pf, W_pf, tgt_pf, w_pf, am_pf, w_sum_pf, None, 1.0, ce_ws_pf, None, None, None, None, 0.0, True, b_pf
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


def _probe_member_no_ckpt(m_args, max_local_toks: int, min_local_toks: int, T_final: int, device: torch.device, rank: int, world: int, use_ddp: bool) -> int:
    """Safe collective-aligned CUDA memory probe for heterogeneous ensemble members (`mi > 0`)."""
    no_ckpt_max = max_local_toks if not bool(m_args.checkpoint_loop) else 0
    if device.type != "cuda" or not m_args.preflight:
        return no_ckpt_max
    try_no_ckpt = int(m_args.loop_passes) == 1 and int(m_args.checkpoint_loop) > 0 and int(m_args.try_no_ckpt) > 0
    if try_no_ckpt:
        m_args.checkpoint_loop = 0
    pf_oom, pf_peak = 0, 0.0
    while True:
        pf_oom, pf_peak = 0, 0.0
        try:
            pf_peak, _ = run_peak_gpu_preflight(m_args, max_local_toks, T_final, device, rank, world, use_ddp)
        except torch.cuda.OutOfMemoryError:
            traceback.print_exc()
            pf_oom = 1
        if use_ddp:
            oom_t = torch.tensor([float(pf_oom), float(pf_peak)], device=device, dtype=torch.float32)
            dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
            pf_oom = int(oom_t[0].item() > 0.5)
            pf_peak = float(oom_t[1].item())
        if try_no_ckpt and (pf_oom or pf_peak > 62.0):
            try_no_ckpt = False
            m_args.checkpoint_loop = 1
            torch.cuda.empty_cache()
            if rank == 0:
                print(
                    f"[warn] member no-ckpt does not fit at N_loc={max_local_toks} "
                    f"(oom={pf_oom}, peak_alloc={pf_peak:.2f}GiB); checkpoint_loop -> 1",
                    flush=True,
                )
            continue
        break
    if int(m_args.checkpoint_loop) == 0:
        no_ckpt_max = max_local_toks
    elif int(m_args.loop_passes) == 1 and int(m_args.try_no_ckpt) > 0 and min_local_toks < max_local_toks:
        m_args.checkpoint_loop = 0
        pf_oom_lo, pf_peak_lo = 0, 0.0
        try:
            pf_peak_lo, _ = run_peak_gpu_preflight(m_args, min_local_toks, T_final, device, rank, world, use_ddp)
        except torch.cuda.OutOfMemoryError:
            traceback.print_exc()
            pf_oom_lo = 1
        if use_ddp:
            oom_t = torch.tensor([float(pf_oom_lo), float(pf_peak_lo)], device=device, dtype=torch.float32)
            dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
            pf_oom_lo = int(oom_t[0].item() > 0.5)
            pf_peak_lo = float(oom_t[1].item())
        m_args.checkpoint_loop = 1
        torch.cuda.empty_cache()
        if (not pf_oom_lo) and pf_peak_lo <= 62.0:
            no_ckpt_max = min_local_toks
    if (pf_oom or pf_peak > 68.0) and int(m_args.split_checkpoint_loop) > 0:
        m_args.split_checkpoint_loop = 0
        torch.cuda.empty_cache()
    return no_ckpt_max


def _train_single_member(
    mi: int,
    K_ens: int,
    m_name: str,
    m_args,
    m_budget_s: float,
    is_last_member: bool,
    fold_tau_into_head: bool,
    no_ckpt_max_n_loc: int,
    stages,
    max_local_toks: int,
    T_final: int,
    smoke_mode: bool,
    t_wall0: float,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    tagger: ToolArgsTokenTagger,
    p_inc: np.ndarray,
    repo_ids: np.ndarray,
    holdout_set: set,
    shard_of: np.ndarray,
    eff_shards: int,
    sess_hashes: np.ndarray,
    prim_unique_toks: int,
    prim_arg_blk: int,
    prim_arg_blk_cs,
    shared_head_bias,
    shared_luts: dict,
    val_sel_docs,
    val_tau_docs,
    val_curve_docs,
    extra_enabled: bool,
    extra_dir,
    extra_stop_file,
):
    """Train one 1-pass Inkling 2 Mini member with shared tokenized corpus & `extra/` directory."""
    loader = None
    extra_pool = None
    extra_seen_files = set()
    extra_stopped_early = False
    tag_pfx = f"[{m_name}] " if K_ens > 1 else ""
    try:
        torch.manual_seed(int(m_args.seed))
        mcfg = _build_inkling_cfg(m_args, ctok.vocab_size, ctok.bos_id, ctok.eos_id, T_final)
        logical_windows = []
        sw = int(mcfg["sliding_window_size"])
        fe_i = max(1, int(mcfg.get("full_attn_every", 6)))
        fo_i = int(mcfg.get("full_attn_offset", 5)) % fe_i
        ls_i, le_i, n_lp = int(mcfg["loop_start"]), int(mcfg["loop_end"]), int(mcfg["loop_num_passes"])
        for l_i in range(ls_i):
            logical_windows.append(-1 if ((l_i % fe_i) == fo_i) else sw)
        for _ in range(n_lp):
            for l_i in range(ls_i, le_i):
                logical_windows.append(-1 if ((l_i % fe_i) == fo_i) else sw)
        for l_i in range(le_i, int(mcfg["layers"])):
            logical_windows.append(-1 if ((l_i % fe_i) == fo_i) else sw)

        if extra_enabled and extra_dir is not None:
            extra_pool = GB.ExtraShardPool(
                mode=m_args.extra_mode,
                rank=rank,
                world=world,
                seed=int(m_args.seed) + 5555,
                body_p=m_args.extra_body_p,
                t0_share=m_args.extra_t0_share,
                anneal_start=m_args.extra_anneal_start,
                zero_frac=m_args.extra_zero_frac,
                ctx_warmup=m_args.ctx_warmup,
                canon_lut=tagger.canon_lut,
                argdense_k=int(m_args.extra_argdense_k),
                prop_alpha=float(m_args.window_prop_alpha),
                pass_gate_full=float(m_args.extra_pass_gate),
                pass_gate_width=float(m_args.extra_pass_gate_width),
                orphan_ramp_end=int(m_args.orphan_ramp_end),
                orphan_ramp_lo=float(m_args.orphan_ramp_lo),
            )
            GB.poll_extra_shards_ddp(extra_dir, extra_seen_files, extra_pool, rank=rank, use_ddp=use_ddp)

        resampler = GB.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=int(m_args.seed) + 777)

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(m_args.ctx_warmup), max(1, T_stage // 4))
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(m_args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=logical_windows,
                golden_part_tile=bool(m_args.golden_part_tile),
                arg_blk_cs=prim_arg_blk_cs,
                arg_blk=prim_arg_blk,
                prop_alpha=float(m_args.window_prop_alpha),
            )

        epoch_cache = {}
        for (T_s, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        w_dead_lut = shared_luts["w_dead_lut"]
        w_ctx_lut = shared_luts["w_ctx_lut"]
        w_src_lut = shared_luts["w_src_lut"]
        w_synth_lut = shared_luts["w_synth_lut"]
        w_copy_lut = shared_luts["w_copy_lut"]
        mtp_cat_lut = shared_luts["mtp_cat_lut"]
        conj_cat_lut = shared_luts["conj_cat_lut"]
        phi_lut_gpu = shared_luts["phi_lut_gpu"]
        has_conj_vocab = shared_luts["has_conj_vocab"]
        anneal_min_dead = shared_luts["anneal_min_dead"]
        anneal_min_src = shared_luts["anneal_min_src"]

        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(int(m_args.seed))
        if model.lm_head.bias is not None and shared_head_bias is not None:
            with torch.no_grad():
                model.lm_head.bias.copy_(shared_head_bias)
            model.lm_head.bias.requires_grad_(str(m_args.head_bias_mode) == "sqrt_repo_learnable")
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, int(m_args.hidden), device) if m_args.smem_ce else False

        opt = OZ.ShardedInklingMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(m_args.horizon_b2),
            mom_warm_steps=200,
            emb_wd=float(m_args.emb_wd),
        )
        if m_args.compile and device.type == "cuda":
            opt.warmup_compiled_helpers()

        use_mtp = (m_args.mtp2_weight > 0.0 or m_args.mtp3_weight > 0.0) and int(m_args.mtp_cap) > 0
        mtp_cap = min(int(m_args.mtp_cap), max_local_toks)
        if use_mtp:
            mtp_mod = ToolCallMTPAdapter(int(m_args.hidden), eps=mcfg["eps"]).to(device)
            mtp_mod.init_weights(int(m_args.seed))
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
                chunk=mtp_cap, vocab=ctok.vocab_size, hidden=int(m_args.hidden), device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
        else:
            mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
            mtp_params = []

        ce_chunk_eff = min(int(m_args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=int(m_args.hidden), device=device, world=world
        )
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]

        base_scale = (512.0 / float(m_args.hidden)) ** 0.5 * float(m_args.lr_mult)
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        head_works = []

        def compute_aux_schedules(t_frac: float, af_cur: float):
            if t_frac <= m_args.anneal_start:
                af_dead = 1.0
                af_src = 1.0
            else:
                a_prog = min(1.0, max(0.0, (t_frac - m_args.anneal_start) / max(1e-6, 1.0 - m_args.anneal_start)))
                af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

            if bool(m_args.uniform_loss):
                w6_cur = 1.0
                w7_cur = 1.0
            else:
                p_cal = min(1.0, max(0.0, (t_frac - m_args.stage2_end) / 0.20))
                w6_cur = (1.0 - p_cal) * m_args.w_args_synth + p_cal * m_args.w_args
                w7_cur = (1.0 - p_cal) * m_args.w_args_copy + p_cal * m_args.w_args

            if t_frac >= m_args.stage2_end:
                stg12_scale = 0.0
            elif t_frac <= m_args.stage1_end:
                stg12_scale = 1.0
            else:
                stg12_scale = 1.0 - (t_frac - m_args.stage1_end) / max(1e-6, m_args.stage2_end - m_args.stage1_end)

            beta_conj_cur = (m_args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
            lam2_cur = (m_args.mtp2_weight * stg12_scale) if use_mtp else 0.0
            lam3_cur = (m_args.mtp3_weight * stg12_scale) if use_mtp else 0.0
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

            valid_bool = valid > 0
            vf = valid.to(torch.float32) * (1.0 / 255.0)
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
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid_bool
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
                    valid2 = valid_bool[:-1] & valid_bool[1:]
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * vf[1:] * valid2.to(torch.float32)
                    k2 = min(mtp_cap, N_loc - 1)
                    w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid_bool[:-2] & valid_bool[1:-1] & valid_bool[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * vf[2:] * valid3.to(torch.float32)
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
            if m_args.head_drop > 0.0 and model.training:
                h = F.dropout(h, p=float(m_args.head_drop), training=True)
            if do_prof:
                ev1.record()

            head_bias = model.lm_head.bias
            loss_main = CK.FusedDenseBF16CE.apply(
                h, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True, head_bias,
            )

            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                b_det = head_bias.detach() if head_bias is not None else None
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
                        None, 0.0, False, b_det,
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
                        None, 0.0, False, b_det,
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
                mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                if mtp_lr > 0.0:
                    torch.nn.utils.clip_grad_norm_(mtp_params, 1.0)
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                    mtp_opt.step()

            if do_prof:
                ev4.record()
                ev4.synchronize()
                print(
                    f"[prof_cuda_events {tag_pfx}{prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                    f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                    f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                    flush=True,
                )
            return loss_main, st

        # Unclocked warmup across distinct `N_loc` shapes BEFORE member timed loop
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
            model.c["checkpoint_loop"] = bool(m_args.checkpoint_loop) and (nloc_s > no_ckpt_max_n_loc)
            warm_loader = StageLoader(
                toks, cats_mmap, T_s, B_s, rank, world, int(m_args.seed) + 1000,
                ctok.bos_id, ctok.eos_id, m_args.work_match_block, epoch_cache, pack_fn,
                orphan_ramp_end=int(m_args.orphan_ramp_end), orphan_ramp_lo=float(m_args.orphan_ramp_lo),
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

        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac = stages[0]
        model.c["checkpoint_loop"] = bool(m_args.checkpoint_loop) and (((cur_B // world) * cur_T) > no_ckpt_max_n_loc)
        base_bt = float(max(1, cur_T * cur_B))
        cur_batch_mult = 1.0
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, int(m_args.seed) + 1000,
            ctok.bos_id, ctok.eos_id, m_args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0, extra_pool=extra_pool, canon_lut=tagger.canon_lut,
            orphan_ramp_end=int(m_args.orphan_ramp_end), orphan_ramp_lo=float(m_args.orphan_ramp_lo),
        )
        first_batch = loader.next(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        if rank == 0:
            n_params = sum(p.numel() for p in model.parameters())
            n_non_emb = sum(
                p.numel() for p in model.parameters()
                if p is not model.embed.weight and p is not model.lm_head.weight
            )
            n_mtp_p = sum(p.numel() for p in mtp_params)
            n_visits = int(mcfg["loop_start"]) + int(mcfg["loop_num_passes"]) * (int(mcfg["loop_end"]) - int(mcfg["loop_start"])) + (int(mcfg["layers"]) - int(mcfg["loop_end"]))
            print(
                f"[setup] {tag_pfx}wall={time.perf_counter()-t_wall0:.1f}s Inkling2Mini "
                f"L={mcfg['layers']}->{n_visits}v(p={mcfg['loop_num_passes']},fa={mcfg['full_attn_offset']}%{mcfg['full_attn_every']}) "
                f"D={m_args.hidden} I={m_args.mlp_dim} H={m_args.heads}/{m_args.kv_heads}x{m_args.head_dim} "
                f"params={n_params/1e6:.2f}M(non_emb={n_non_emb/1e6:.2f}M,+mtp={n_mtp_p/1e6:.2f}M) "
                f"mods=(ss={int(m_args.sublayer_scale)},sm={int(m_args.use_smear)},blx={int(m_args.use_blexmixv)},"
                f"sqD={int(m_args.emb_sqrtD)},ih={int(m_args.indep_head)},hb={m_args.head_bias_mode},ckpt={int(mcfg['checkpoint_loop'])}) "
                f"ex_cd=[{m_args.extra_anneal_start:.2f},{m_args.extra_zero_frac:.2f}] "
                f"muon_buckets={[(k, len(v)) for k, v in opt.groups.items()]} "
                f"swa_k={m_args.swa_k} train_budget={m_budget_s:.1f}s smem_ce={smem_ok} stages={stages}",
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
        prim_toks_seen = 0
        stage_log = []
        step_curve = []
        elapsed_s = 0.0
        avg_dt = 0.18
        last_sync_step = 0
        last_sync_tot = 0.0

        swa_k = max(0, int(m_args.swa_k))
        swa_start_eff = (
            max(float(m_args.swa_start), min(0.95, float(m_args.extra_zero_frac) + 0.02))
            if extra_pool is not None
            else float(m_args.swa_start)
        )
        swa_milestones = (
            [swa_start_eff + (0.985 - swa_start_eff) * (i / max(1, swa_k - 1)) for i in range(swa_k)]
            if swa_k >= 2
            else ([swa_start_eff] if swa_k == 1 else [])
        )
        swa_next_i = 0
        swa_acc = None
        swa_n = 0
        pema_acc = GB.PowerEMAAccumulator(gamma=float(m_args.pema_gamma)) if (swa_k >= 1 and float(m_args.pema_gamma) > 0.0) else None
        curve_milestones = [0.25, 0.50, 0.75] if (not smoke_mode and bool(val_curve_docs)) else []
        curve_next_i = 0
        val_curve = []

        # Timed training loop for member `mi`
        while True:
            step += 1
            stage_steps += 1
            step_toks = cur_B * cur_T
            total_tokens += step_toks
            p_ex_est = sum(extra_pool.current_probs()) if extra_pool is not None else 0.0
            prim_toks_seen += int(round((1.0 - p_ex_est) * step_toks))
            if extra_pool is not None:
                if m_args.max_steps > 0:
                    proj_passes = (float(m_args.max_steps) * float(step_toks)) / float(prim_unique_toks)
                elif last_sync_step >= 10 and avg_dt > 0.0:
                    est_tot_steps = float(m_budget_s) / max(0.05, float(avg_dt))
                    proj_passes = (est_tot_steps * float(step_toks)) / float(prim_unique_toks)
                else:
                    proj_passes = 0.0
                extra_pool.set_prim_pass_frac(proj_passes)
            batch_cur = first_batch if step == 1 else loader.next(device)
            if step == 1:
                first_batch = None

            clock.start()

            if m_args.max_steps > 0:
                t_frac_sched = step_clock_frac((step - 0.5) / float(max(1, m_args.max_steps)))
            else:
                est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / max(1.0, m_budget_s))
            if extra_pool is not None:
                extra_pool.set_t_frac(t_frac_sched)

            lr_cur, af_cur, mom_cd_cur = clock_wsd_schedule(
                step=step,
                t_frac=t_frac_sched,
                peak_lr=peak_lr,
                warmup_steps=m_args.warmup_steps,
                wsd_decay=m_args.wsd_decay,
                min_lr_frac=m_args.min_lr_frac,
                anneal_start=m_args.anneal_start,
                anneal_min=shared_luts["anneal_min"],
                mom_cooldown=bool(m_args.mom_cooldown),
                batch_mult=cur_batch_mult,
                stage_steps=stage_steps,
                crit_batch_exp=m_args.crit_batch_exp,
                sde_ramp_steps=m_args.sde_ramp_steps,
            )
            ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * ratio

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 20 else None
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
            )

            go = clock.stop()

            next_swa_frac = swa_milestones[swa_next_i] if swa_next_i < len(swa_milestones) else 2.0
            next_curve_frac = curve_milestones[curve_next_i] if curve_next_i < len(curve_milestones) else 2.0
            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (not go)
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (swa_next_i < len(swa_milestones) and t_frac_sched >= next_swa_frac - 0.015)
                or (curve_next_i < len(curve_milestones) and t_frac_sched >= next_curve_frac - 0.015)
                or (m_args.max_steps == 0 and elapsed_s >= max(0.0, m_budget_s - 20.0))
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

                if m_args.max_steps > 0 and m_args.step_wall_cap > 0 and not cap_hit:
                    if rank == 0:
                        wall_t[0] = time.perf_counter() - t_wall0
                    if use_ddp:
                        dist.broadcast(wall_t, src=0)
                    cap_hit = float(wall_t.item()) >= m_args.step_wall_cap
                    if cap_hit and rank == 0:
                        print(f"[warn] {tag_pfx}step_wall_cap {m_args.step_wall_cap:.0f}s hit at step {step}/{m_args.max_steps}", flush=True)

                t_sync_frac = step_clock_frac(step / float(max(1, m_args.max_steps))) if m_args.max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
                if extra_pool is not None:
                    extra_pool.set_t_frac(t_sync_frac)
                    if extra_dir is not None and t_sync_frac < float(m_args.extra_zero_frac):
                        GB.poll_extra_shards_ddp(
                            extra_dir, extra_seen_files, extra_pool, rank=rank, use_ddp=use_ddp
                        )
                    elif is_last_member and (not extra_stopped_early) and extra_stop_file is not None and t_sync_frac >= float(m_args.extra_zero_frac):
                        extra_stopped_early = True
                        if rank == 0:
                            try:
                                with open(extra_stop_file, "w", encoding="utf-8") as _ef:
                                    _ef.write("stop\n")
                            except Exception:
                                pass
                if swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]:
                    opt.sync_fp32_to_model()
                    if rank == 0:
                        try:
                            sd_snap = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                            if swa_acc is None:
                                swa_acc = {k: v.clone() for k, v in sd_snap.items()}
                            else:
                                for k, v in sd_snap.items():
                                    swa_acc[k].add_(v)
                            if pema_acc is not None:
                                u_pema = max(1e-3, min(1.0, (t_sync_frac - swa_start_eff) / max(1e-3, 1.0 - swa_start_eff)))
                                pema_acc.update(sd_snap, progress_u=u_pema)
                        except Exception:
                            traceback.print_exc()
                    swa_n += 1
                    while swa_next_i < len(swa_milestones) and t_sync_frac >= swa_milestones[swa_next_i]:
                        swa_next_i += 1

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
                    val_curve.append({
                        "frac": round(float(curve_milestones[curve_next_i]), 2),
                        "step": int(step),
                        "tokens_b": round(total_tokens / 1e9, 4),
                        "clock_s": round(elapsed_s, 1),
                        "val_bpb": round(vbpb_c, 6),
                        "eval_s": round(time.perf_counter() - t_ev0, 2),
                    })
                    if rank == 0:
                        print(
                            f"[val_curve] {tag_pfx}frac={curve_milestones[curve_next_i]:.2f} step={step} "
                            f"toks={total_tokens/1e9:.3f}B unseen_args_bpb={vbpb_c:.5f} ({time.perf_counter()-t_ev0:.1f}s)",
                            flush=True,
                        )
                    while curve_next_i < len(curve_milestones) and t_sync_frac >= curve_milestones[curve_next_i]:
                        curve_next_i += 1

            if rank == 0 and (step <= 3 or step % m_args.log_every == 0):
                a_cnt = max(1.0, float(args_stats_out[1].item()))
                a_nll = float(args_stats_out[0].item()) / a_cnt
                tps = (cur_B * cur_T) / max(1e-6, avg_dt)
                ex_tag = ""
                if extra_pool is not None:
                    p0, p1 = extra_pool.current_probs()
                    ex_tag = (
                        f" ex=({p0:.2f}/{p1:.2f},s={len(extra_pool.t0_shards)}/{len(extra_pool.t1_shards)},"
                        f"g={extra_pool.pass_gate_mult():.2f},pp={prim_toks_seen/float(prim_unique_toks):.2f})"
                    )
                if len(step_curve) < 400:
                    step_curve.append({
                        "step": int(step),
                        "clock_s": round(elapsed_s, 2),
                        "toks_b": round(total_tokens / 1e9, 4),
                        "loss": round(float(loss.item()), 5),
                        "args_nll": round(a_nll, 5),
                        "lr": round(lr_cur, 6),
                    })
                print(
                    f"[{tag_pfx}S{cur_stage_idx+1} step {step:5d}] t={elapsed_s:7.2f}s T={cur_T} B={cur_B} "
                    f"dt={avg_dt*1e3:6.1f}ms tok/s={tps/1e3:6.1f}K{ex_tag} "
                    f"loss={float(loss.item()):.4f} args_nll={a_nll:.4f} "
                    f"lr={lr_cur:.5f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                    flush=True,
                )

            stop_wall = (m_args.max_steps == 0 and elapsed_s >= m_budget_s)
            if not go or stop_wall or cap_hit or (m_args.max_steps > 0 and step >= m_args.max_steps):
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

            t_frac_next = step_clock_frac(step / float(max(1, m_args.max_steps))) if m_args.max_steps > 0 else (elapsed_s / max(1.0, m_budget_s))
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if m_args.max_steps == 0 and not near_boundary:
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
                    model.c["checkpoint_loop"] = bool(m_args.checkpoint_loop) and (((cur_B // world) * cur_T) > no_ckpt_max_n_loc)
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, int(m_args.seed) + 1000,
                        ctok.bos_id, ctok.eos_id, m_args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next, extra_pool=extra_pool, canon_lut=tagger.canon_lut,
                        orphan_ramp_end=int(m_args.orphan_ramp_end), orphan_ramp_lo=float(m_args.orphan_ramp_lo),
                    )
                    if rank == 0:
                        print(
                            f"[stage-> {tag_pfx}{cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                            f"bm={cur_batch_mult:.2f} ckpt={int(bool(model.c['checkpoint_loop']))} (cursor ep={ep_next}, frac={frac_next:.3f})",
                            flush=True,
                        )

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

        # Auto-gated `{raw_final, plain_swa, norm_swa, power_ema, norm_pema}` on `val_sel_docs`
        swa_info = {"enabled": False, "winner": "raw_final", "n_snaps": int(swa_n), "swa_start_eff": round(swa_start_eff, 3)}
        temp_cal_info = {"enabled": False, "tau": 1.0, "n_docs": int(len(val_tau_docs))}
        member_tau = 1.0
        if val_sel_docs:
            max_w_ev = 1 if smoke_mode else 2
            bpb_final = eval_static_val_bpb(
                model, ctok, toks, cats_mmap, offs, val_sel_docs,
                fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                max_windows=max_w_ev,
            )
            best_bpb = bpb_final
            winner = "raw_final"
            cand_bpbs = {"raw_final": bpb_final}

            cand_sds = {}
            if swa_n >= 1:
                swa_ok = [True]
                cand_names = []
                if rank == 0:
                    try:
                        raw_final_cpu = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                        cand_sds["raw_final"] = raw_final_cpu
                        for k, v in raw_final_cpu.items():
                            swa_acc[k].add_(v)
                        swa_n_tot = swa_n + 1
                        plain_swa_cpu = {k: (v / float(swa_n_tot)) for k, v in swa_acc.items()}
                        norm_swa_cpu = _build_norm_swa_state_dict(plain_swa_cpu, raw_final_cpu)
                        cand_sds["plain_swa"] = plain_swa_cpu
                        cand_sds["norm_swa"] = norm_swa_cpu
                        cand_names = ["plain_swa", "norm_swa"]
                        if pema_acc is not None:
                            pema_acc.update(raw_final_cpu, progress_u=1.0)
                            pema_cpu = pema_acc.finalize()
                            if pema_cpu is not None:
                                norm_pema_cpu = _build_norm_swa_state_dict(pema_cpu, raw_final_cpu)
                                cand_sds["power_ema"] = pema_cpu
                                cand_sds["norm_pema"] = norm_pema_cpu
                                cand_names.extend(["power_ema", "norm_pema"])
                    except Exception:
                        traceback.print_exc()
                        swa_ok = [False]
                        cand_names = []
                pkg_swa = [swa_ok[0], cand_names]
                if use_ddp and world > 1:
                    dist.broadcast_object_list(pkg_swa, src=0)
                swa_ok_flag, cand_names = bool(pkg_swa[0]), list(pkg_swa[1])
                if not swa_ok_flag:
                    swa_n = 0

                if swa_n >= 1 and cand_names:
                    for cname in cand_names:
                        if rank == 0:
                            try:
                                sd_c = cand_sds[cname]
                                model.load_state_dict({k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in sd_c.items()})
                            except Exception:
                                traceback.print_exc()
                        if use_ddp and world > 1:
                            for p in model.parameters():
                                dist.broadcast(p.data, src=0)
                        cand_bpbs[cname] = eval_static_val_bpb(
                            model, ctok, toks, cats_mmap, offs, val_sel_docs,
                            fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                            max_windows=max_w_ev,
                        )

                    if rank == 0:
                        best_c = min(cand_names, key=lambda c: cand_bpbs[c])
                        if cand_bpbs[best_c] < bpb_final - 1e-4:
                            winner, best_bpb = best_c, cand_bpbs[best_c]
                        else:
                            winner, best_bpb = "raw_final", bpb_final
                        chosen_sd = cand_sds[winner]
                        try:
                            model.load_state_dict({k: v.to(device=device, dtype=model.state_dict()[k].dtype) for k, v in chosen_sd.items()})
                        except Exception:
                            traceback.print_exc()
                            winner, best_bpb = "load_failed", float("nan")
                    w_obj = [winner, float(best_bpb)]
                    if use_ddp and world > 1:
                        dist.broadcast_object_list(w_obj, src=0)
                        for p in model.parameters():
                            dist.broadcast(p.data, src=0)
                    winner, best_bpb = w_obj[0], float(w_obj[1])
                    swa_info = {
                        "enabled": winner != "raw_final",
                        "winner": winner,
                        "n_snaps": int(swa_n + 1),
                        "swa_start_eff": round(swa_start_eff, 3),
                        "n_sel_docs": int(len(val_sel_docs)),
                        "cand_bpbs": {k: round(float(v), 6) for k, v in cand_bpbs.items()},
                        "gain": round(bpb_final - best_bpb, 6),
                    }
                    if rank == 0:
                        cstr = " ".join(f"{k}={v:.5f}" for k, v in cand_bpbs.items())
                        print(
                            f"[swa/pema] {tag_pfx}{cstr} -> winner={winner} (gain={bpb_final - best_bpb:+.5f})",
                            flush=True,
                        )
                del swa_acc, cand_sds
                if pema_acc is not None:
                    del pema_acc
            else:
                swa_info = {
                    "enabled": False,
                    "winner": "raw_final",
                    "n_snaps": 0,
                    "swa_start_eff": round(swa_start_eff, 3),
                    "bpb_final": round(bpb_final, 6),
                }

            # Disjoint OOS scalar temperature `tau*` on `val_tau_docs`
            if bool(m_args.temp_cal) and len(val_tau_docs) >= 2:
                tau_star, bpb_tau_before, bpb_tau_after = fit_static_temperature_oos(
                    model, ctok, toks, cats_mmap, offs, val_tau_docs,
                    fixed_N_loc=max_local_toks, device=device, rank=rank, world=world, use_ddp=use_ddp,
                    max_windows=max_w_ev,
                )
                tau_gain = float(bpb_tau_before - bpb_tau_after)
                apply_tau = bool(bpb_tau_before > 0.0 and tau_gain >= 2e-4 and abs(tau_star - 1.0) >= 0.005)
                if apply_tau:
                    member_tau = float(tau_star)
                    if fold_tau_into_head:
                        with torch.no_grad():
                            model.lm_head.weight.mul_(1.0 / float(tau_star))
                            if model.lm_head.bias is not None:
                                model.lm_head.bias.mul_(1.0 / float(tau_star))
                        if use_ddp and world > 1:
                            dist.broadcast(model.lm_head.weight.data, src=0)
                            if model.lm_head.bias is not None:
                                dist.broadcast(model.lm_head.bias.data, src=0)
                temp_cal_info = {
                    "enabled": apply_tau,
                    "tau": round(float(tau_star), 4),
                    "folded": bool(apply_tau and fold_tau_into_head),
                    "bpb_before": round(float(bpb_tau_before), 6),
                    "bpb_after": round(float(bpb_tau_after), 6),
                    "gain": round(tau_gain, 6),
                    "n_docs": int(len(val_tau_docs)),
                }
                if rank == 0:
                    print(
                        f"[temp_cal_oos] {tag_pfx}n_docs={len(val_tau_docs)} tau={tau_star:.4f} "
                        f"before={bpb_tau_before:.5f} after={bpb_tau_after:.5f} "
                        f"gain={tau_gain:+.5f} applied={apply_tau}",
                        flush=True,
                    )

            val_curve.append({
                "frac": 1.0,
                "step": int(step),
                "tokens_b": round(total_tokens / 1e9, 4),
                "clock_s": round(t_train_done, 1),
                "val_bpb": round(best_bpb, 6),
                "winner": winner,
            })

        mean_step_s = t_train_done / max(1, step)
        overall_tok_s = total_tokens / max(1e-6, t_train_done)
        summary = {
            "name": m_name,
            "seed": int(m_args.seed),
            "clock_s": round(t_train_done, 3),
            "steps": int(step),
            "total_tokens": int(total_tokens),
            "mean_step_s": round(mean_step_s, 5),
            "tokens_per_s": int(round(overall_tok_s)),
            "smem_ce": bool(smem_ok),
            "prim_pass_frac": round(prim_toks_seen / float(prim_unique_toks), 4),
            "extra": (extra_pool.summary() if extra_pool is not None else {"mode": "off"}),
            "stages": stage_log,
            "swa": swa_info,
            "temp_cal_oos": temp_cal_info,
            "val_curve": val_curve,
            "step_curve": step_curve,
        }
        return {
            "model": model,
            "mcfg": mcfg,
            "tau": member_tau,
            "summary": summary,
        }
    finally:
        if loader is not None:
            loader.stop()


def _run_main():
    t_wall0 = _T0_IMPORT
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
    extra_stop_file = None
    extra_stopped_early = False
    extra_proc = None
    extra_pool = None
    loader = None
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        smoke_mode = 0 < args.max_steps <= 16
        member_specs = _resolve_ensemble_specs(args)
        K_ens = len(member_specs)
        m0_args = member_specs[0][1]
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
        min_local_toks = min((B_s // world) * T_s for (T_s, B_s, _) in stages)
        no_ckpt_max_n_loc = max_local_toks if not bool(m0_args.checkpoint_loop) else 0

        if device.type == "cuda":
            assert M._HAS_TRITON, "RECENT_FAILURES N1b: _HAS_TRITON must be True on CUDA!"
            if 0 < int(args.fourier_rel_near) < int(args.rel_extent) and int(args.fourier_rel_freqs) > 0:
                assert M.inkling_attn_fourier is not None, "RECENT_FAILURES N1b: inkling_attn_fourier missing on CUDA!"
        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), int(args.target_vocab))] = None
        if hasattr(M, "inkling_attn_fused") and M.inkling_attn_fused is not None:
            try:
                import inkling_attn_fused as _IAF
                _IAF.InklingAttnFused.SPLIT_FAR = bool(args.split_far)
                if rank == 0:
                    print(
                        f"[kernel] InklingAttnFused.SPLIT_FAR={_IAF.InklingAttnFused.SPLIT_FAR} "
                        f"BIAS_MODE={_IAF.InklingAttnFused.BIAS_MODE} "
                        f"fourier_near={int(args.fourier_rel_near)} fourier_freqs={int(args.fourier_rel_freqs)}",
                        flush=True,
                    )
            except Exception:
                pass
        if bool(args.use_static_sconv) and _STATIC_SCONV is not None:
            _STATIC_SCONV.patch(M)
            if rank == 0:
                print("[kernel] inkling_static_sconv.patch(M) active (0 sm_90 spills)", flush=True)
        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        # 0. Peak-shape GPU preflight + Inductor/Triton kernel pre-compilation BEFORE CPU BPE/retok setup
        if device.type == "cuda" and m0_args.preflight and not smoke_mode:
            try:
                # sr-69 + KERNELS.md: with 1-pass, try no-ckpt at peak S3 (<=62 GiB); if S3 exceeds cap,
                # gate ckpt per-stage so S1/S2 (N_loc=32K, ~35 GiB) still run uncheckpointed (exact math, ~+15% steps).
                try_no_ckpt = int(m0_args.loop_passes) == 1 and int(m0_args.checkpoint_loop) > 0 and int(m0_args.try_no_ckpt) > 0
                if try_no_ckpt:
                    m0_args.checkpoint_loop = 0
                while True:
                    pf_oom = 0
                    pf_peak = 0.0
                    try:
                        pf_peak, _ = run_peak_gpu_preflight(m0_args, max_local_toks, T_final, device, rank, world, use_ddp)
                    except torch.cuda.OutOfMemoryError:
                        traceback.print_exc()
                        pf_oom = 1
                    if use_ddp:
                        oom_t = torch.tensor([float(pf_oom), float(pf_peak)], device=device, dtype=torch.float32)
                        dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                        pf_oom = int(oom_t[0].item() > 0.5)
                        pf_peak = float(oom_t[1].item())
                    if try_no_ckpt and (pf_oom or pf_peak > 62.0):   # 18 GiB margin for optimizer/MTP/SWA state
                        try_no_ckpt = False
                        m0_args.checkpoint_loop = 1
                        torch.cuda.empty_cache()
                        if rank == 0:
                            print(f"[warn] no-ckpt does not fit at peak N_loc={max_local_toks} (oom={pf_oom}, peak_alloc={pf_peak:.2f}GiB); checkpoint_loop -> 1", flush=True)
                        continue
                    break
                if int(m0_args.checkpoint_loop) == 0:
                    no_ckpt_max_n_loc = max_local_toks
                elif int(m0_args.loop_passes) == 1 and int(m0_args.try_no_ckpt) > 0 and min_local_toks < max_local_toks:
                    # Verify whether S1/S2 N_loc (32K) fits comfortably uncheckpointed (<=62 GiB)
                    m0_args.checkpoint_loop = 0
                    pf_oom_lo, pf_peak_lo = 0, 0.0
                    try:
                        pf_peak_lo, _ = run_peak_gpu_preflight(m0_args, min_local_toks, T_final, device, rank, world, use_ddp)
                    except torch.cuda.OutOfMemoryError:
                        traceback.print_exc()
                        pf_oom_lo = 1
                    if use_ddp:
                        oom_t = torch.tensor([float(pf_oom_lo), float(pf_peak_lo)], device=device, dtype=torch.float32)
                        dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                        pf_oom_lo = int(oom_t[0].item() > 0.5)
                        pf_peak_lo = float(oom_t[1].item())
                    m0_args.checkpoint_loop = 1
                    torch.cuda.empty_cache()
                    if (not pf_oom_lo) and pf_peak_lo <= 62.0:
                        no_ckpt_max_n_loc = min_local_toks
                        if rank == 0:
                            print(f"[setup] per-stage no-ckpt active for N_loc<={no_ckpt_max_n_loc} (peak_alloc={pf_peak_lo:.2f}GiB); split_ckpt=1 only for S3", flush=True)
                if rank == 0:
                    print(f"[setup] checkpoint_loop={int(m0_args.checkpoint_loop)} split={int(m0_args.split_checkpoint_loop)} no_ckpt_max_n_loc={no_ckpt_max_n_loc}", flush=True)
                if (pf_oom or pf_peak > 68.0) and int(m0_args.split_checkpoint_loop) > 0:
                    torch.cuda.empty_cache()
                    m0_args.split_checkpoint_loop = 0
                    if rank == 0:
                        print(
                            f"[warn] split_checkpoint_loop fallback -> 0 (oom={pf_oom}, peak_alloc={pf_peak:.2f}GiB); "
                            f"preserving exact stages={stages}",
                            flush=True,
                        )
                    pf_oom = 0
                    try:
                        run_peak_gpu_preflight(m0_args, max_local_toks, T_final, device, rank, world, use_ddp)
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
                    stages = [stages[0], (T2, B2, 2.0)]
                    max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)
                    if rank == 0:
                        print(f"[warn] S3 OOM at 2x batch; stages -> {stages}", flush=True)
                    run_peak_gpu_preflight(m0_args, max_local_toks, T_final, device, rank, world, use_ddp)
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
                    for _, _ma, _ in member_specs:
                        _ma.compile = 0
                        _ma.checkpoint_loop = 1
                    run_peak_gpu_preflight(m0_args, max_local_toks, T_final, device, rank, world, use_ddp)
                else:
                    raise

        train_dir = os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(
            os.path.join(args.data, "tokenizer", "tokenizer.json"),
            os.path.join(args.data, "tokenizer.json"),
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
                    sys_macro_k=args.sys_macro_k,
                    sys_macro_min_chars=args.sys_macro_min_chars,
                    sys_macro_min_frac=args.sys_macro_min_frac,
                )
                ctok.save(tok_out_tmp)
            except Exception as exc:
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
        tagger = ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join overlapped metadata scan + Within-Repo PPS + Unseen-Repo Holdout Split
        primary_train_langs = []
        if rank == 0:
            try:
                raw_meta, meta_s, meta_err = meta_scanner.join()
                raw_langs = list(getattr(meta_scanner, "langs", []) or [])
                if raw_meta is not None and len(doc_indices) != len(src_offs):
                    res_full, repos_full, insts_full = raw_meta
                    idx_np = np.asarray(doc_indices, dtype=np.int64)
                    meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
                    doc_langs = [raw_langs[int(i)] for i in idx_np] if len(raw_langs) == len(src_offs) else []
                else:
                    meta = raw_meta
                    doc_langs = raw_langs
                prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                    toks, offs, tagger, args.stratify_shards, args.seed + 1000
                )
                k_hold = int(args.holdout_docs) if int(args.holdout_docs) > 0 else 0
                if smoke_mode and k_hold > 0:
                    k_hold = min(10, max(4, len(offs) // 12))
                holdout_docs = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len)
                holdout_set = set(holdout_docs)
                if len(doc_langs) == len(offs):
                    primary_train_langs = [doc_langs[i] for i in range(len(offs)) if i not in holdout_set]
                p_inc, repo_ids, sel_stats = GB.compute_r1safe_selection_plan(
                    offs, meta, prompt_hashes, holdout_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    quality_mode=args.quality_mode,
                    q_r1_unsolved=args.q_r1_unsolved,
                    q_r2_res0=args.q_r2_res0,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                )
                hold_repo_keys = []
                r2_repo_keys = []
                if meta is not None and len(meta[1]) == len(offs):
                    res_m, repos_m, _ = meta
                    hold_set_r = set()
                    for hi_d in holdout_docs:
                        if 0 <= hi_d < len(repos_m) and repos_m[hi_d]:
                            hold_set_r.add(str(repos_m[hi_d]))
                    hold_repo_keys = sorted(hold_set_r)
                    r2_set = set()
                    for d_i, r_name in enumerate(repos_m):
                        if r_name and d_i not in holdout_set and int(res_m[d_i]) == 1:
                            r2_set.add(str(r_name))
                    r2_repo_keys = sorted(r2_set)
                val_doc_ids = list(holdout_docs)
                plan_pkg = (
                    sess_hashes, shard_of, n_prompts, eff_shards,
                    holdout_docs, val_doc_ids, p_inc, repo_ids, sel_stats, meta_s, meta_err,
                    hold_repo_keys, r2_repo_keys,
                )
            except Exception as exc:
                traceback.print_exc()
                n_d = len(offs)
                sess_hashes = np.arange(1, n_d + 1, dtype=np.int64)
                shard_of = np.zeros(n_d, dtype=np.int32)
                holdout_docs = []
                val_doc_ids = []
                p_inc = np.ones(n_d, dtype=np.float64)
                repo_ids = np.zeros(n_d, dtype=np.int64)
                plan_pkg = (
                    sess_hashes, shard_of, 1, 1,
                    holdout_docs, val_doc_ids, p_inc, repo_ids,
                    {"fallback": True}, 0.0, f"plan_fallback:{exc!r}",
                    [], [],
                )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            sess_hashes, shard_of, n_prompts, eff_shards,
            holdout_docs, val_doc_ids, p_inc, repo_ids, sel_stats, meta_s, meta_err,
            hold_repo_keys, r2_repo_keys,
        ) = plan_pkg
        holdout_set = set(holdout_docs)

        # 4b. Spawn independent rank-0 `/data/train/extra/` background streamer (`custom_tok.json` already saved in step 2)
        extra_seen_files = set()
        if str(args.extra_mode) != "off" and not smoke_mode:
            extra_pkg = [False, ""]
            if rank == 0:
                try:
                    extra_need = int((float(args.extra_max_gb) + 4.0) * (1024 ** 3))
                    extra_base = args.out
                    for cand_base in (tempfile.gettempdir(), args.out):
                        try:
                            if os.path.isdir(cand_base) and os.access(cand_base, os.W_OK):
                                if shutil.disk_usage(cand_base).free > extra_need:
                                    extra_base = cand_base
                                    break
                        except OSError:
                            continue
                    extra_dir = tempfile.mkdtemp(prefix="nanotb_extra_", dir=extra_base)
                    extra_stop_file = os.path.join(extra_dir, "STOP")
                    hold_rf = ""
                    if hold_repo_keys:
                        hold_rf = os.path.join(extra_dir, "hold_repos.txt")
                        with open(hold_rf, "w", encoding="utf-8") as f:
                            f.write("\n".join(sorted(str(x) for x in hold_repo_keys)) + "\n")
                    r2_rf = ""
                    if r2_repo_keys and float(args.extra_r2_keep) < 1.0:
                        r2_rf = os.path.join(extra_dir, "r2_repos.txt")
                        with open(r2_rf, "w", encoding="utf-8") as f:
                            f.write("\n".join(sorted(str(x) for x in r2_repo_keys)) + "\n")
                    prim_prof_f = GB.write_primary_domain_profile(
                        primary_train_langs, os.path.join(extra_dir, "primary_profile.json")
                    )
                    extra_proc = GB.start_extra_worker(
                        args,
                        tok_json=os.path.join(args.out, "custom_tok.json"),
                        extra_dir=extra_dir,
                        stop_file=extra_stop_file,
                        train_dir=train_dir,
                        hold_repos_file=hold_rf,
                        r2_repos_file=r2_rf,
                        primary_profile_file=prim_prof_f,
                    )
                    if extra_proc is not None:
                        extra_pkg = [True, extra_dir]
                except Exception:
                    traceback.print_exc()
                    extra_pkg = [False, ""]
            if use_ddp:
                dist.broadcast_object_list(extra_pkg, src=0)
            extra_dir = str(extra_pkg[1]) if extra_pkg[1] else extra_dir
            extra_enabled = bool(extra_pkg[0])
        else:
            extra_enabled = False

        prim_unique_toks = max(
            1,
            int(round(sum(
                max(0.0, float(p_inc[i])) * int(offs[i, 1] - offs[i, 0])
                for i in range(len(offs))
                if i not in holdout_set
            ))),
        )
        prim_arg_blk = 256
        prim_arg_blk_cs = (
            GB.build_block_arg_cs(cats_mmap, block=prim_arg_blk)
            if float(args.window_prop_alpha) >= 0.0
            else None
        )

        # 5. Shared 9-Category LUTs + Shared Frozen/Learnable `SqrtRepo-ArgsLSE0` Head Bias + Disjoint Holdout Split
        if bool(args.uniform_loss):
            w_dead_lut = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
            w_ctx_lut = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
            w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float32, device=device)
            anneal_min = 1.0
        else:
            w_dead_lut = torch.tensor(
                [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0],
                dtype=torch.float32, device=device,
            )
            w_ctx_lut = torch.tensor(
                [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0],
                dtype=torch.float32, device=device,
            )
            w_src_lut = torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src],
                dtype=torch.float32, device=device,
            )
        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, True, True, True],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
        shared_luts = {
            "w_dead_lut": w_dead_lut,
            "w_ctx_lut": w_ctx_lut,
            "w_src_lut": w_src_lut,
            "w_synth_lut": w_synth_lut,
            "w_copy_lut": w_copy_lut,
            "mtp_cat_lut": mtp_cat_lut,
            "conj_cat_lut": conj_cat_lut,
            "phi_lut_gpu": phi_lut_gpu,
            "has_conj_vocab": has_conj_vocab,
            "anneal_min": anneal_min,
            "anneal_min_dead": anneal_min_dead,
            "anneal_min_src": anneal_min_src,
        }

        shared_head_bias = None
        if str(args.head_bias_mode) != "off":
            hb_mode = str(args.head_bias_mode)
            b_vec = torch.zeros(ctok.vocab_size, dtype=torch.float32, device=device)
            if rank == 0:
                try:
                    t_hb0 = time.perf_counter()
                    use_rb = hb_mode in ("sqrt_repo_frozen", "sqrt_repo_learnable")
                    hb_np = GB.compute_args_lse0_bias(
                        toks, cats_mmap, offs, holdout_set, ctok.vocab_size, ctok.eos_id,
                        mpt=float(args.head_bias_mpt),
                        repo_keys=(repo_ids.tolist() if use_rb else None),
                        repo_balance=use_rb,
                    )
                    b_vec.copy_(torch.from_numpy(hb_np).to(device=device, dtype=torch.float32))
                    lse_hb = float(torch.logsumexp(b_vec.double(), dim=0).item())
                    print(
                        f"[head_bias] mode={hb_mode} mpt={args.head_bias_mpt} "
                        f"range=[{float(b_vec.min()):.2f},{float(b_vec.max()):.2f}] lse={lse_hb:+.2e} "
                        f"({time.perf_counter()-t_hb0:.2f}s)",
                        flush=True,
                    )
                except Exception:
                    traceback.print_exc()
                    b_vec.zero_()
            if use_ddp and world > 1:
                dist.broadcast(b_vec, src=0)
            shared_head_bias = b_vec

        val_all_docs = (
            _filter_docs_with_args(
                val_doc_ids, cats_mmap, offs, T_final, max(1, T_final // 2), max_windows=1 if smoke_mode else 2
            )[: (8 if smoke_mode else max(24, int(args.holdout_docs)))]
            if val_doc_ids else []
        )
        if not val_all_docs and val_doc_ids:
            val_all_docs = list(val_doc_ids[: min(16, len(val_doc_ids))])
        if len(val_all_docs) >= 6:
            # Strided interleave across sorted doc IDs prevents corpus-ordering skew
            val_sel_docs = [d for i, d in enumerate(val_all_docs) if (i % 3) != 2]
            val_tau_docs = [d for i, d in enumerate(val_all_docs) if (i % 3) == 2]
        else:
            val_sel_docs = list(val_all_docs)
            val_tau_docs = []
        n_curve = 4 if smoke_mode else 16
        if len(val_sel_docs) > n_curve:
            c_idx = np.linspace(0, len(val_sel_docs) - 1, n_curve, dtype=int)
            val_curve_docs = [val_sel_docs[int(ci)] for ci in c_idx]
        else:
            val_curve_docs = list(val_sel_docs)

        # 6. Initialize wall-clock budget controller ONCE across all `K_ens` members
        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        reserve_s = 0.0 if smoke_mode else (float(args.post_reserve_s) + (60.0 if K_ens > 1 else 0.0))

        ens_records = []
        single_res = None
        for mi, (m_name, m_args, wall_frac) in enumerate(member_specs):
            if mi > 0:
                torch._dynamo.reset()
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                no_ckpt_m = (
                    _probe_member_no_ckpt(m_args, max_local_toks, min_local_toks, T_final, device, rank, world, use_ddp)
                    if (device.type == "cuda" and m_args.preflight and not smoke_mode)
                    else (max_local_toks if not bool(m_args.checkpoint_loop) else 0)
                )
            else:
                no_ckpt_m = no_ckpt_max_n_loc

            rem_frac = sum(wf for _, _, wf in member_specs[mi:])
            wt_pair = torch.zeros(2, dtype=torch.float32, device=device)
            if rank == 0:
                wt_pair[0] = float(time.perf_counter() - t_wall0)
                wt_pair[1] = float(clock.total())
            if use_ddp:
                dist.broadcast(wt_pair, src=0)
            wall_so_far_m = float(wt_pair[0].item())
            clock_so_far_m = float(wt_pair[1].item())
            rem_clock_s = max(20.0, raw_budget_s - reserve_s - clock_so_far_m)
            if args.target_train_wall > 0.0:
                rem_wall_s = max(20.0, float(args.target_train_wall) - wall_so_far_m - reserve_s)
                rem_total_s = min(rem_clock_s, rem_wall_s)
            else:
                rem_total_s = rem_clock_s
            m_budget_s = max(15.0, rem_total_s * (wall_frac / max(1e-6, rem_frac)))

            res_m = _train_single_member(
                mi=mi,
                K_ens=K_ens,
                m_name=m_name,
                m_args=m_args,
                m_budget_s=m_budget_s,
                is_last_member=(mi == K_ens - 1),
                fold_tau_into_head=(K_ens == 1),
                no_ckpt_max_n_loc=no_ckpt_m,
                stages=stages,
                max_local_toks=max_local_toks,
                T_final=T_final,
                smoke_mode=smoke_mode,
                t_wall0=t_wall0,
                device=device,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                ctok=ctok,
                toks=toks,
                cats_mmap=cats_mmap,
                offs=offs,
                tagger=tagger,
                p_inc=p_inc,
                repo_ids=repo_ids,
                holdout_set=holdout_set,
                shard_of=shard_of,
                eff_shards=eff_shards,
                sess_hashes=sess_hashes,
                prim_unique_toks=prim_unique_toks,
                prim_arg_blk=prim_arg_blk,
                prim_arg_blk_cs=prim_arg_blk_cs,
                shared_head_bias=shared_head_bias,
                shared_luts=shared_luts,
                val_sel_docs=val_sel_docs,
                val_tau_docs=val_tau_docs,
                val_curve_docs=val_curve_docs,
                extra_enabled=extra_enabled,
                extra_dir=extra_dir,
                extra_stop_file=extra_stop_file,
            )

            if K_ens == 1:
                single_res = res_m
            else:
                mdl_m = res_m["model"]
                # Rank 0 keeps exact FP32 master weights for final disk save; non-zero CUDA ranks keep compact BF16 for OOS cal
                sd_dtype = torch.float32 if (rank == 0 or device.type != "cuda") else torch.bfloat16
                sd_cpu = {
                    k: (
                        v.detach().float().cpu().clone()
                        if (sd_dtype == torch.float32 or k.endswith("rel_proj.weight") or k.endswith("rel_proj.bias") or v.ndim < 2)
                        else v.detach().to(sd_dtype).cpu().clone()
                    )
                    for k, v in mdl_m.state_dict().items()
                }
                ens_records.append({
                    "name": m_name,
                    "checkpoint": f"member_{mi}.pt",
                    "model": res_m["mcfg"],
                    "sd_cpu": sd_cpu,
                    "tau": float(res_m["tau"]),
                    "summary": res_m["summary"],
                })
                del mdl_m, res_m
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        # 7. Joint 2-fold document-disjoint OOS calibration of `(weights*, beta_geo*)` for `K_ens >= 2`
        ens_weights = [1.0 / K_ens] * K_ens
        ens_taus = [r["tau"] for r in ens_records] if K_ens > 1 else [1.0]
        ens_beta_geo = 0.0
        ens_cal_info = {"enabled": False}
        if K_ens > 1 and len(val_tau_docs) >= 2:
            t_ec0 = time.perf_counter()
            beta_grid = [float(x.strip()) for x in str(args.ens_beta_grid).split(",") if x.strip()]
            eval_models = []
            for rec in ens_records:
                em = M.Inkling2Mini(rec["model"]).to(device)
                em.load_state_dict({k: v.to(device=device, dtype=em.state_dict()[k].dtype) for k, v in rec["sd_cpu"].items()})
                if device.type == "cuda":
                    for nm, mod in em.named_modules():
                        if isinstance(mod, torch.nn.Linear) and not nm.endswith("rel_proj"):
                            mod.weight.data = mod.weight.data.to(torch.bfloat16)
                            if mod.bias is not None:
                                mod.bias.data = mod.bias.data.to(torch.bfloat16)
                em.eval()
                eval_models.append(em)
            ens_weights, ens_beta_geo, ens_cal_info = calibrate_ensemble_oos(
                eval_models,
                ens_taus,
                ctok,
                toks,
                cats_mmap,
                offs,
                val_tau_docs,
                fixed_N_loc=max_local_toks,
                device=device,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                beta_grid=beta_grid,
                max_windows=1 if smoke_mode else 2,
                cal_chunk=int(args.ens_cal_chunk),
            )
            ens_cal_info["cal_s"] = round(time.perf_counter() - t_ec0, 2)
            if rank == 0:
                print(
                    f"[ens_cal_oos] K={K_ens} n_docs={len(val_tau_docs)} members={ens_cal_info.get('member_bpbs')} "
                    f"unif_lin={ens_cal_info.get('unif_linear_bpb')} oos_tuned={ens_cal_info.get('oos_tuned_bpb')} "
                    f"-> weights={ens_weights} taus={[round(t, 4) for t in ens_taus]} beta_geo={ens_beta_geo:.2f} "
                    f"adopted={ens_cal_info.get('enabled')} ({ens_cal_info['cal_s']}s)",
                    flush=True,
                )
            del eval_models
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 8. KNOWN_FAILURES.md #2: Barrier + destroy_process_group BEFORE rank-0 checkpoint save & tmpfs cleanup!
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            if K_ens == 1:
                mdl_out = single_res["model"]
                msum = single_res["summary"]
                torch.save(mdl_out.state_dict(), os.path.join(args.out, "model.pt"))
                cfg_out = {
                    "model": single_res["mcfg"],
                    "tokenizer_path": tok_src_path,
                    "train_summary": {
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "clock_s": msum["clock_s"],
                        "steps": msum["steps"],
                        "total_tokens": msum["total_tokens"],
                        "mean_step_s": msum["mean_step_s"],
                        "tokens_per_s": msum["tokens_per_s"],
                        "tok_fit_s": round(t_tok_fit, 2),
                        "retok_s": round(retok_stats["retok_s"], 2),
                        "pretag_s": round(pretag_s, 2),
                        "meta_s": round(meta_s, 2),
                        "triton_attn": bool(M._HAS_TRITON),
                        "split_far": bool(args.split_far),
                        "fourier_rel_near": int(args.fourier_rel_near),
                        "fourier_rel_freqs": int(args.fourier_rel_freqs),
                        "smem_ce": msum["smem_ce"],
                        "static_sconv": bool(args.use_static_sconv and _STATIC_SCONV is not None),
                        "uniform_loss": bool(args.uniform_loss),
                        "head_bias_mode": str(args.head_bias_mode),
                        "prim_pass_frac": msum["prim_pass_frac"],
                        "conj_stats": conj_stats,
                        "selection": sel_stats,
                        "extra": msum["extra"],
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                        "stages": msum["stages"],
                        "swa": msum["swa"],
                        "temp_cal_oos": msum["temp_cal_oos"],
                        "val_curve": msum["val_curve"],
                        "step_curve": msum["step_curve"],
                    },
                }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                print(
                    f"[done] Inkling2Mini steps={msum['steps']} total_toks={msum['total_tokens']/1e9:.3f}B "
                    f"clock={msum['clock_s']:.1f}s wall={time.perf_counter()-t_wall0:.1f}s "
                    f"swa={msum['swa']} temp_cal={msum['temp_cal_oos']}",
                    flush=True,
                )
            else:
                ens_member_entries = []
                tot_steps = 0
                tot_toks = 0
                tot_clock = 0.0
                for rec in ens_records:
                    torch.save(rec["sd_cpu"], os.path.join(args.out, rec["checkpoint"]))
                    ens_member_entries.append({
                        "name": rec["name"],
                        "checkpoint": rec["checkpoint"],
                        "model": rec["model"],
                        "tau": round(float(rec["tau"]), 4),
                    })
                    tot_steps += int(rec["summary"]["steps"])
                    tot_toks += int(rec["summary"]["total_tokens"])
                    tot_clock += float(rec["summary"]["clock_s"])
                cfg_out = {
                    "model": ens_records[0]["model"],
                    "tokenizer_path": tok_src_path,
                    "ensemble": {
                        "members": ens_member_entries,
                        "weights": [round(float(w), 6) for w in ens_weights],
                        "taus": [round(float(t), 4) for t in ens_taus],
                        "beta_geo": round(float(ens_beta_geo), 4),
                        "cal_oos": ens_cal_info,
                    },
                    "train_summary": {
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "clock_s": round(tot_clock, 3),
                        "steps": int(tot_steps),
                        "total_tokens": int(tot_toks),
                        "k_members": int(K_ens),
                        "ensemble_spec": str(args.ensemble_spec),
                        "tok_fit_s": round(t_tok_fit, 2),
                        "retok_s": round(retok_stats["retok_s"], 2),
                        "pretag_s": round(pretag_s, 2),
                        "meta_s": round(meta_s, 2),
                        "triton_attn": bool(M._HAS_TRITON),
                        "split_far": bool(args.split_far),
                        "fourier_rel_near": int(args.fourier_rel_near),
                        "fourier_rel_freqs": int(args.fourier_rel_freqs),
                        "uniform_loss": bool(args.uniform_loss),
                        "head_bias_mode": str(args.head_bias_mode),
                        "conj_stats": conj_stats,
                        "selection": sel_stats,
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                        "ens_cal_oos": ens_cal_info,
                        "members": [rec["summary"] for rec in ens_records],
                    },
                }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                print(
                    f"[done] EnsembleInkling2Mini K={K_ens} steps={tot_steps} total_toks={tot_toks/1e9:.3f}B "
                    f"clock={tot_clock:.1f}s wall={time.perf_counter()-t_wall0:.1f}s "
                    f"weights={ens_weights} taus={[round(t, 4) for t in ens_taus]} beta_geo={ens_beta_geo:.2f}",
                    flush=True,
                )
    finally:
        if loader is not None:
            loader.stop()
        if rank == 0 and extra_stop_file is not None:
            try:
                with open(extra_stop_file, "w", encoding="utf-8") as f:
                    f.write("stop\n")
            except Exception:
                pass
        if rank == 0 and extra_proc is not None:
            try:
                extra_proc.wait(timeout=3.0)
            except Exception:
                try:
                    extra_proc.terminate()
                    extra_proc.wait(timeout=2.0)
                except Exception:
                    try:
                        extra_proc.kill()
                    except Exception:
                        pass
        if rank == 0 and extra_dir is not None and (retok_tmp_dir is None or not extra_dir.startswith(retok_tmp_dir)):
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


