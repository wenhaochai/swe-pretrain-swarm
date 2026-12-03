"""Group [A] 2.4-Hour Fast-Lane Speedrun Trainer (`sr-03/exp10-a2h4-inkling2-wide16-d1280-holodual-fourier-idtau`):
Pure-Static Unlooped `16L x 1` Wide `D=1280, I=3840` `Inkling 2 Mini` (`~343M` non-embed / `~429M` total params,
`loop_num_passes=1`, Boundary-Aligned `3:1` SWA-1024 / Full-32K at `L3, L7, L11, L15` after `BlockAttnRes(block=4)`
boundaries with Full-History `ar_reset_boundary=False` + Fused `inkling_attnres_v2` + `_MLP_POST_NORMED`)
+ `<eos>`-Isolated `HoloDual` (`inkling_holo_ema`: 4-rate EMA layer-0 residual shortcut + permanent `BlockAttnRes` source 0)
+ All-16-Layer Orthonormal DCT-II Split-Band FlashAttention-3 (`inkling_attn_fourier`, `GQA 20/5`, `head_dim=64`)
+ `SublayerScale(2.0, 0.5)` + `<eos>`-Isolated `SmearGate` + `Canon-D` + `Canon-AC` (`inkling_static_sconv`)
+ `HydraLexicalMemory(8192, source0=True)` + `SystemBodyMacro` `CopyTikTok` + `DualSurface` + `ArgsOnly-LSE0` `head_prior`
+ `BurstClamp` + Calibrated `[0.14..0.76]` Primary-Pass-Gated `Trajectory-DSIR` + `wsd_decay=0.78` + Re-Origined
`Power-EMA`/`SWA` (`alphas=(0.5, 0.75, 1.0)`) + 3-Stage Hierarchical `DualSurface` + `rcap=8.0` Empirical-Bayes
Post-Logit `id_inv_tau[ids[t]]` Calibration (`stateless_check = 0.0`, `prepare_cuda_eval()` zero-alloc fast path).
"""
import atexit
import os
import shutil as _early_shutil
import time as _early_time

_PROCESS_T0 = _early_time.perf_counter()

# Force per-rank isolated /tmp JIT + TMPDIR BEFORE `import tempfile, torch, triton` (prevents overlayfs EPERM & GPFS lock races)
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
for _sub in ("tmp", "triton", "inductor", "torch_ext"):
    os.makedirs(f"{_jit_root}/{_sub}", mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = f"{_jit_root}/tmp"
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
atexit.register(_early_shutil.rmtree, _jit_root, True)

import argparse
import collections
import glob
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
from concurrent.futures import ThreadPoolExecutor

tempfile.tempdir = os.environ["TMPDIR"]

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

import traceback

from nanotb import clock
from atomic_tagger import AtomicThinkMixin
from bpe_buffer import worker_encoder
from bulk_rotate import bulk_rotating
import cuda_kernels as CK
import dsir_extra as DSIR
from grouped_sampler import grouped_sampler
import lexical as LEX
import model as M
import optim_zero1 as OZ
from source_bytes import PackedBytes
from work_split import token_bounds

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
    ap.add_argument("--lr_mult", type=float, default=0.86)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    # Pure-Static Unlooped `16L x D=1280` Inkling 2 Mini (`L3/L7/L11/L15` Boundary-Aligned Full-32K + HoloDual + Fourier-FA3)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1280)
    ap.add_argument("--mlp_dim", type=int, default=3840)
    ap.add_argument("--heads", type=int, default=20)
    ap.add_argument("--kv_heads", type=int, default=5)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--swa_period", type=int, default=4)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--sconv_kernel", type=int, default=4)
    ap.add_argument("--loop_passes", type=int, default=1)
    ap.add_argument("--loop_start", type=int, default=4)
    ap.add_argument("--loop_end", type=int, default=12)
    ap.add_argument("--attn_res_block", type=int, default=4)
    ap.add_argument("--ar_reset_boundary", type=int, default=0)
    ap.add_argument("--use_holo_dual", type=int, default=1)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--smear_max", type=float, default=0.20)
    ap.add_argument("--smear_bias_init", type=float, default=-2.0)
    ap.add_argument("--use_x0_ve", type=int, default=0)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--use_canon_ac", type=int, default=1)
    ap.add_argument("--use_hydra_mem", type=int, default=1)
    ap.add_argument("--hydra_source0", type=int, default=1)
    ap.add_argument("--hydra_rows", type=int, default=8192)
    ap.add_argument("--hydra_head_dim", type=int, default=64)
    ap.add_argument("--hydra_heads", type=int, default=2)
    ap.add_argument("--pack_proj", type=int, default=1)
    # 3-Stage Native-32K Critical-Batch + SDE Step/Beta2 Scaling + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.12)
    ap.add_argument("--stage2_end", type=float, default=0.68)
    ap.add_argument("--stage3_double_batch", type=int, default=0)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD + Rotated-Prefix Orphan Copy Damping
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.80)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.18)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--fix_mean_q", type=int, default=1)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    ap.add_argument("--sub10_sha1", type=int, default=0)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`) + adaptive `SystemBodyMacro`
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=3600)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=64.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--sys_macro_enable", type=int, default=1)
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
    # Group [B] Zero-Eval-Cost Anti-Memorization Controls (`0.000s` inference overhead)
    ap.add_argument("--use_in_surface", type=int, default=1)
    ap.add_argument("--use_surf_head", type=int, default=1)
    ap.add_argument("--use_head_bias", type=int, default=1)
    ap.add_argument("--use_head_prior", type=int, default=1)
    ap.add_argument("--head_prior_args_only", type=int, default=1)
    ap.add_argument("--head_prior_mpt", type=float, default=8.0)
    ap.add_argument("--head_bias_wd", type=float, default=0.02)
    ap.add_argument("--head_bias_lr_scale", type=float, default=1.0)
    ap.add_argument("--disp_mode", type=str, default="pos_excess")
    ap.add_argument("--disp_d0", type=float, default=2.0)
    ap.add_argument("--disp_kappa", type=float, default=3.0)
    ap.add_argument("--use_extra_dsir", type=int, default=1)
    ap.add_argument("--extra_hard_js_max", type=float, default=0.30)
    ap.add_argument("--extra_soft_js_max", type=float, default=0.68)
    ap.add_argument("--extra_max_docs_rank", type=int, default=1200)
    ap.add_argument("--extra_max_bins_rank", type=int, default=2048)
    ap.add_argument("--extra_boot_docs", type=int, default=64)
    ap.add_argument("--extra_r_trigger", type=float, default=0.95)
    ap.add_argument("--extra_r_tau", type=float, default=0.75)
    ap.add_argument("--extra_p_max", type=float, default=0.42)
    ap.add_argument("--extra_start_frac", type=float, default=0.14)
    ap.add_argument("--extra_ramp_end", type=float, default=0.20)
    ap.add_argument("--extra_anneal_start", type=float, default=0.56)
    ap.add_argument("--extra_anneal_end", type=float, default=0.76)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--wd_emb", type=float, default=0.04)
    ap.add_argument("--head_dropout", type=float, default=0.03)
    ap.add_argument("--priv_drop", type=float, default=0.0)
    ap.add_argument("--priv_drop_start", type=float, default=0.60)
    ap.add_argument("--priv_drop_end", type=float, default=0.78)
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--conj_end", type=float, default=0.92)
    ap.add_argument("--unbiased_mtp", type=int, default=0)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.84)
    ap.add_argument("--swa_every", type=int, default=8)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_every", type=int, default=4)
    ap.add_argument("--pema_gamma", type=float, default=3.50)
    ap.add_argument("--pema_reorigin", type=int, default=1)
    ap.add_argument("--temp_cal", type=int, default=1)
    ap.add_argument("--use_id_inv_tau", type=int, default=1)
    ap.add_argument("--id_tau_rcap", type=float, default=8.0)
    ap.add_argument("--aux_fit_docs", type=int, default=48)
    ap.add_argument("--id_tau_force_smoke", type=int, default=0)
    ap.add_argument("--val_docs", type=int, default=32)
    ap.add_argument("--seen_eval_docs", type=int, default=0)
    ap.add_argument("--eval_milestones", type=str, default="3500,7000,10500")
    ap.add_argument("--target_train_wall", type=float, default=8380.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


def _inkling_logical_visits(args) -> int:
    L = max(1, int(args.layers))
    ls = max(0, min(int(args.loop_start), L))
    le = max(ls, min(int(args.loop_end), L))
    lp = max(1, int(args.loop_passes))
    return ls + (le - ls) * lp + (L - le)


def _inkling_layer_windows(args) -> list:
    L = max(1, int(args.layers))
    ls = max(0, min(int(args.loop_start), L))
    le = max(ls, min(int(args.loop_end), L))
    lp = max(1, int(args.loop_passes))
    sw = int(args.sliding_window)
    per = max(1, int(args.swa_period))
    raw_off = int(args.full_attn_offset)
    full_off = (per - 1) if raw_off < 0 else (raw_off % per)
    phys = [sw if ((i % per) != full_off) else -1 for i in range(L)]
    return phys[:ls] + (phys[ls:le] * lp) + phys[le:]


def _build_inkling_cfg(args, vocab: int, bos_id: int, eos_id: int, seq_len: int) -> dict:
    L = int(args.layers)
    lp = max(1, int(args.loop_passes))
    ar_blk = max(1, min(int(args.attn_res_block), L))
    ls = int(args.loop_start)
    le = int(args.loop_end)
    if lp > 1:
        if ls <= 0 or ls >= L or (ls % ar_blk != 0) or le <= ls or le > L or (le % ar_blk != 0):
            ar_blk = max(1, L // 4)
            ls = ar_blk
            le = min(L, 3 * ar_blk)
    else:
        if ls < 0 or le < ls or le > L:
            ls = min(L, ar_blk)
            le = max(ls, L - ar_blk)
    hd = int(args.head_dim)
    dr = int(args.d_rel)
    return dict(
        M.CONFIG,
        vocab=int(vocab),
        bos_id=int(bos_id),
        eos_id=int(eos_id),
        hidden=int(args.hidden),
        inter=int(args.mlp_dim),
        mlp_dim=int(args.mlp_dim),
        layers=L,
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=hd,
        seq_len=int(seq_len),
        sliding_window_size=int(args.sliding_window),
        swa_period=max(1, int(args.swa_period)),
        full_attn_offset=int(args.full_attn_offset),
        d_rel=dr,
        rel_extent=int(args.rel_extent),
        fourier_rel_near=int(args.fourier_rel_near),
        fourier_rel_freqs=int(args.fourier_rel_freqs),
        sconv_kernel_size=int(args.sconv_kernel),
        loop_num_passes=lp,
        loop_start=ls,
        loop_end=le,
        n_layers_per_attn_res_block=ar_blk,
        ar_reset_boundary=bool(args.ar_reset_boundary),
        use_holo_dual=bool(args.use_holo_dual),
        loop_gate_rank=max(1, int(args.loop_gate_rank)),
        sublayer_scale=bool(args.sublayer_scale),
        attn_scale_init=float(args.attn_scale_init),
        mlp_scale_init=float(args.mlp_scale_init),
        use_smear=bool(args.use_smear),
        smear_max=float(args.smear_max),
        smear_bias_init=float(args.smear_bias_init),
        use_x0_ve=bool(args.use_x0_ve),
        use_canon_d=bool(args.use_canon_d),
        use_canon_ac=bool(args.use_canon_ac),
        use_hydra_mem=bool(args.use_hydra_mem),
        hydra_source0=bool(args.hydra_source0),
        hydra_rows=int(args.hydra_rows),
        hydra_head_dim=int(args.hydra_head_dim),
        hydra_heads=int(args.hydra_heads),
        pack_proj=bool(args.pack_proj),
        qk_l2_clip_threshold=2.0 * math.sqrt(hd),
        rel_l2_clip_threshold=2.0 * math.sqrt(dr),
        checkpoint_loop=bool(args.checkpoint_loop),
        head_bias=bool(args.use_head_bias),
        disp_mode=str(args.disp_mode),
    )


# ----------------------------------------------- async streaming metadata scanner (overlapped with BPE fit/retok)
_META_WORKER_CODE = r"""
import json, queue, re, shutil, subprocess, sys, threading, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')

def iter_chunks(file_path):
    gz_bin = shutil.which("pigz")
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
        q = queue.Queue(maxsize=3)
        stop_ev = threading.Event()
        err_box = [None]
        def _reader():
            try:
                with pa.input_stream(file_path, compression="gzip", buffer_size=16777216) as s:
                    while not stop_ev.is_set():
                        buf = s.read(16777216)
                        if not buf:
                            break
                        while not stop_ev.is_set():
                            try:
                                q.put(buf, timeout=0.2)
                                break
                            except queue.Full:
                                continue
            except Exception as e:
                err_box[0] = e
            finally:
                while not stop_ev.is_set():
                    try:
                        q.put(None, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item
        finally:
            stop_ev.set()
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            th.join(timeout=1.0)
        if err_box[0] is None:
            return
    except Exception:
        pass
    gz_fb = shutil.which("gzip")
    if gz_fb:
        p = subprocess.Popen([gz_fb, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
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

stream_it = iter(iter_chunks(path))
head_chunks = []
first_line = bytearray()
for u in stream_it:
    head_chunks.append(u)
    nl = u.find(b"\n")
    if nl >= 0:
        first_line.extend(u[:nl])
        break
    first_line.extend(u)
    if len(first_line) > 262144:
        break

if not first_line:
    sys.exit(2)

def iter_all_chunks():
    for hc in head_chunks:
        yield hc
    head_chunks.clear()
    for c in stream_it:
        yield c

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
    for chunk in iter_all_chunks():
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
    for chunk in iter_all_chunks():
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

    def join(self):
        rem = max(1.0, self.timeout_s - (time.perf_counter() - self._t0) + 2.0)
        return self.try_join(max_wait_s=rem, force_kill=True)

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
        self.packed = PackedBytes(pb)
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
        return self.packed.text(toks[lo:hi]), has_bos, has_eos


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_name_str(s: str) -> str:
    """Zero-gzip intrinsic repository name strictly after the system header (`path:<repo>` or `""`)."""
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
    """Zero-gzip repository fingerprint strictly after the shared system header."""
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
    max_mb: float = 76.0,
    tc_frac: float = 0.10,
    sys_macro_enable: bool = True,
    extra_root: str | None = None,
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

    # Adaptive §1.2-agnostic repeated system-body macro discovery across primary + extra (`count >= 4`, up to 4 macros)
    macro_bodies = []
    sys_probe_texts = []
    if sys_macro_enable and "<|eot_id|>" in special_set:
        sys_hdr = "<|start_header_id|>system<|end_header_id|>"
        eot_str = "<|eot_id|>"
        sys_counts = collections.Counter()
        for idx_s in cand_idxs[:min(len(cand_idxs), 128)]:
            slo_s, shi_s = int(src_offs[idx_s, 0]), int(src_offs[idx_s, 1])
            if shi_s - slo_s <= 4:
                continue
            s_pre, _, _ = src_dec.decode_body(src_toks, slo_s, min(shi_s, slo_s + 8192))
            if s_pre.startswith(sys_hdr):
                b0 = len(sys_hdr)
                eot_p = s_pre.find(eot_str, b0)
                if eot_p > b0 and 128 <= (eot_p - b0) <= 32768:
                    body_s = s_pre[b0:eot_p]
                    if all(st not in body_s for st in specials):
                        sys_counts[body_s] += 1
                        if len(sys_probe_texts) < 4:
                            sys_probe_texts.append(s_pre)
        if extra_root and os.path.isdir(extra_root):
            try:
                for entry in sorted(os.listdir(extra_root)):
                    sub_d = os.path.join(extra_root, entry)
                    if not os.path.isdir(sub_d):
                        continue
                    gz_p = None
                    for fn_gz in ("sessions.jsonl.gz", "traces.jsonl.gz"):
                        cand_gz = os.path.join(sub_d, fn_gz)
                        if os.path.isfile(cand_gz) and os.path.getsize(cand_gz) > 64:
                            gz_p = cand_gz
                            break
                    if gz_p is None:
                        continue
                    n_ex = 0
                    for raw_l in DSIR._iter_gzip_lines(gz_p, buf_bytes=1 << 20):
                        n_ex += 1
                        if n_ex > 24:
                            break
                        try:
                            obj_l = json.loads(raw_l)
                        except Exception:
                            continue
                        txt_l = obj_l.get("text")
                        if not isinstance(txt_l, str) or len(txt_l) < 256:
                            continue
                        s_ex, _, _ = DSIR.strip_bos_eos_framing(txt_l[:40960])
                        if s_ex.startswith(sys_hdr):
                            b0 = len(sys_hdr)
                            eot_p = s_ex.find(eot_str, b0)
                            if eot_p > b0 and 128 <= (eot_p - b0) <= 32768:
                                body_ex = s_ex[b0:eot_p]
                                if all(st not in body_ex for st in specials):
                                    sys_counts[body_ex] += 1
                                    if len(sys_probe_texts) < 6:
                                        sys_probe_texts.append(s_ex[:eot_p + 128])
            except Exception:
                pass
        macro_bodies = [body for body, cnt in sys_counts.most_common(4) if cnt >= 4]

    chunks = []
    for s in texts:
        sc = s
        for body in macro_bodies:
            if body in sc:
                sc = sc.replace(body, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(macro_bodies))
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

    system_bodies = {}
    for body in macro_bodies:
        if body not in special_map and body.encode("utf-8") not in mergeable_ranks:
            system_bodies[body] = nxt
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
        system_bodies=system_bodies,
    )

    for s in (sys_probe_texts + texts[:min(8, len(texts))]):
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if len(offs) > 0:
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
class _BaseToolArgsTokenTagger:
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
        if len(singletons) < k_holdout:
            seen_r = {repos[i] for i in singletons}
            for max_rc in (2, 4):
                for i in range(n):
                    rk = repos[i]
                    if rk and rk not in seen_r and rc[rk] <= max_rc and min_l <= lens[i] <= max_l:
                        seen_r.add(rk)
                        singletons.append(i)
                if len(singletons) >= k_holdout:
                    break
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
    fix_mean_q: bool = True,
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

    if fix_mean_q:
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


GoldenEpochResampler = grouped_sampler(GoldenEpochResampler)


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


build_eval_aligned_bins = bulk_rotating(build_eval_aligned_bins)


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
        extra_pool=None,
        p_extra_box=None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.extra_pool = extra_pool
        self.p_extra_box = p_extra_box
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
        self._slot_prim_cnt = [self.bl] * self.RING_DEPTH
        self._prim_slots_delivered = 0
        self.extra_bins_delivered = 0
        self._slot_extra_cnt = [0] * self.RING_DEPTH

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
        """Computes exact `(cur_ep, ep_frac)` after `steps_consumed` primary-equivalent steps from initial cursor."""
        ep = self._init_ep
        pos = self._init_ep_step
        if self._prim_slots_delivered > 0 or self.extra_bins_delivered > 0:
            rem = int(round(self._prim_slots_delivered / float(max(1, self.bl))))
        else:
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
        prim_slot_cur = self.ep_step * self.bl
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        rng_coin = np.random.default_rng((self.data_seed, self._init_ep, self._init_ep_step, 918273))
        rng_pool = np.random.default_rng((self.data_seed, self.lo, self._init_ep, 551199))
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
                p_ex = float(self.p_extra_box[0]) if (self.extra_pool is not None and self.p_extra_box is not None) else 0.0
                prim_used = 0
                ex_used = 0
                for j in range(self.bl):
                    ex_bin = None
                    if p_ex > 0.0 and float(rng_coin.random()) < p_ex:
                        ex_bin = self.extra_pool.sample_bin(T, rng_pool)
                    if ex_bin is not None:
                        ids_1d, cats_1d, elig_1d = ex_bin
                        ex_used += 1
                    else:
                        prim_pos = prim_slot_cur // self.bl
                        prim_j = prim_slot_cur % self.bl
                        if prim_pos >= self.n_ep_steps:
                            ep += 1
                            prim_slot_cur = 0
                            prim_pos = 0
                            prim_j = 0
                            self._load_epoch(ep)
                        b_idx = int(self._perm[prim_pos * self.B + self.lo + prim_j])
                        prim_slot_cur += 1
                        prim_used += 1
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                            orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                        )
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d
                self._slot_prim_cnt[slot_idx] = prim_used
                self._slot_extra_cnt[slot_idx] = ex_used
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
        self._prim_slots_delivered += self._slot_prim_cnt[slot_idx]
        self.extra_bins_delivered += self._slot_extra_cnt[slot_idx]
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


def pick_seen_eval_docs(
    offs: np.ndarray,
    p_inc: np.ndarray,
    train_excl_set: set,
    k_seen: int,
    seed: int,
    T: int,
) -> list:
    """Deterministic length-stratified subset of active training sessions (`seen_train` probe for memorization gap)."""
    if k_seen <= 0 or len(offs) == 0:
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_len = min(2048, max(64, T // 8))
    cands = [
        d for d in range(len(offs))
        if (d not in train_excl_set) and (float(p_inc[d]) > 0.0) and (int(lens[d]) >= min_len)
    ]
    if len(cands) < k_seen:
        cands = [d for d in range(len(offs)) if (d not in train_excl_set) and (int(lens[d]) >= 16)]
    if not cands:
        return []
    cands.sort(key=lambda d: (int(lens[d]), d))
    if len(cands) <= k_seen:
        return cands
    rng = np.random.default_rng((int(seed), 4242))
    order = np.linspace(0, len(cands) - 1, k_seen, dtype=np.int64)
    chosen = sorted({int(cands[int(idx)]) for idx in order})
    if len(chosen) < k_seen:
        rem = [d for d in cands if d not in set(chosen)]
        rng.shuffle(rem)
        chosen.extend(rem[: k_seen - len(chosen)])
        chosen.sort()
    return chosen[:k_seen]


@torch.no_grad()
def eval_docs_tool_args_bpb(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    eval_docs,
    rank: int,
    world: int,
    head_weight: torch.Tensor = None,
    return_detail: bool = False,
    taus=None,
):
    """Exact window-sharded distributed `<tool_args>` BPB (`cats in {6, 7}`) at native `T=32,768, stride=16,384`.
    Optionally piggybacks a `taus` temperature grid (`0` extra trunk forwards) returning per-doc NLLs `[N_docs, N_taus]`.
    """
    docs_list = list(eval_docs)
    n_docs = len(docs_list)
    has_taus = taus is not None and len(taus) > 0
    n_taus = len(taus) if has_taus else 0
    if not docs_list:
        if has_taus:
            z_tn = np.zeros((0, n_taus), dtype=np.float64)
            z_db = np.zeros(0, dtype=np.float64)
            return (99.0, 0, 99.0, 99.0, z_tn, z_db)
        return (99.0, 0, 99.0, 99.0) if return_detail else (99.0, 0)
    device = model.embed.weight.device
    was_training = model.training
    model.eval()
    try:
        T = int(model.c["seq_len"])
        S = max(1, T // 2)
        eos_id = int(ctok.eos_id)
        pb_lens = ctok.pb_lens

        if head_weight is not None:
            W = head_weight
        elif model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
            W = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        else:
            W = model.lm_head.weight
        use_fp32_mm = (device.type == "cuda")
        W_bf16_t = W.to(torch.bfloat16).t() if use_fp32_mm else None
        W_fp32_t = None if use_fp32_mm else W.float().t()
        eb_eval = model.effective_bias()
        bias_f = eb_eval.detach().float() if eb_eval is not None else None
        id_tau_ev = (
            model.id_inv_tau.detach().float()
            if (model.id_inv_tau is not None and model.id_inv_tau.numel() > 0)
            else None
        )
        id_tau_mode_ev = str(getattr(model, "id_inv_tau_mode", "pre_head"))
        inv_taus = (
            torch.tensor([1.0 / float(t) for t in taus], dtype=torch.float32, device=device)
            if has_taus
            else None
        )
        doc_tau_nll = np.zeros((n_docs, n_taus), dtype=np.float64) if has_taus else None
        doc_bytes = np.zeros(n_docs, dtype=np.float64) if has_taus else None

        # Shard across ranks by window sorted longest-first (KNOWN_FAILURES Item 2 load-balance safety)
        all_wins = []
        for d_pos, doc in enumerate(docs_list):
            slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
            has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
            shi_ne = shi - int(has_eos)
            n = shi_ne - slo
            if n < 2:
                continue
            lo, prev_hi = 0, 0
            while True:
                hi = min(n, lo + T)
                score_from = max(1, prev_hi - lo)
                all_wins.append((-(hi - lo), d_pos, slo + lo, slo + hi, score_from))
                if hi >= n:
                    break
                prev_hi = hi
                lo += S
        all_wins.sort()
        my_wins = all_wins[rank::world]

        tot_nll = 0.0
        tot_bytes = 0
        syn_nll = 0.0
        syn_bytes = 0
        cpy_nll = 0.0
        cpy_bytes = 0
        for _, d_pos, w_lo, w_hi, score_from in my_wins:
            ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
            cats_np = np.asarray(cats[w_lo:w_hi], dtype=np.uint8)
            sub_cats = cats_np[score_from:]
            arg_mask = (sub_cats == 6) | (sub_cats == 7)
            if np.any(arg_mask):
                q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                tgt_cats_np = cats_np[q_pos_np + 1]
                tgt_bytes_np = pb_lens[ids_np[q_pos_np + 1]]
                ids = torch.from_numpy(ids_np).to(device)
                cu, mx = M.doc_boundaries(ids[None], eos_id=eos_id)
                h = model.hidden(ids, cu, mx)
                q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                in_tok_ev = ids.index_select(0, q_ix) if id_tau_ev is not None else None
                tgt = ids.index_select(0, q_ix + 1)
                nll_parts = []
                tau_acc = torch.zeros(n_taus, dtype=torch.float64, device=device) if has_taus else None
                for c0 in range(0, len(q_ix), 512):
                    qc = q_ix[c0 : c0 + 512]
                    tc = tgt[c0 : c0 + 512]
                    hq = h.index_select(0, qc)
                    if id_tau_ev is not None and id_tau_mode_ev == "pre_head":
                        ic_ev = in_tok_ev[c0 : c0 + 512]
                        hq = hq * id_tau_ev.index_select(0, ic_ev).to(hq.dtype).unsqueeze(-1)
                    if use_fp32_mm:
                        logits = torch.mm(hq.to(torch.bfloat16), W_bf16_t, out_dtype=torch.float32)
                    else:
                        logits = hq.float() @ W_fp32_t
                    if bias_f is not None:
                        logits.add_(bias_f)
                    if id_tau_ev is not None and id_tau_mode_ev == "post_logit":
                        ic_ev = in_tok_ev[c0 : c0 + 512]
                        logits.mul_(id_tau_ev.index_select(0, ic_ev).unsqueeze(-1))
                    tgt_logit = logits.gather(1, tc[:, None])[:, 0]
                    lse = torch.logsumexp(logits, dim=-1)
                    nll = lse - tgt_logit
                    nll_parts.append(nll)
                    if has_taus:
                        for ti in range(n_taus):
                            inv_t = inv_taus[ti]
                            lse_ti = torch.logsumexp(logits * inv_t, dim=-1)
                            tau_acc[ti] += (lse_ti - tgt_logit * inv_t).to(torch.float64).sum()
                nll_np = torch.cat(nll_parts, dim=0).cpu().numpy() if len(nll_parts) > 1 else nll_parts[0].cpu().numpy()
                w_bytes = int(tgt_bytes_np.sum())
                tot_nll += float(nll_np.sum())
                tot_bytes += w_bytes
                if has_taus:
                    doc_tau_nll[d_pos] += tau_acc.cpu().numpy()
                    doc_bytes[d_pos] += float(w_bytes)
                is_syn = tgt_cats_np == 6
                is_cpy = tgt_cats_np == 7
                if np.any(is_syn):
                    syn_nll += float(nll_np[is_syn].sum())
                    syn_bytes += int(tgt_bytes_np[is_syn].sum())
                if np.any(is_cpy):
                    cpy_nll += float(nll_np[is_cpy].sum())
                    cpy_bytes += int(tgt_bytes_np[is_cpy].sum())

        stats = torch.tensor(
            [tot_nll, float(tot_bytes), syn_nll, float(syn_bytes), cpy_nll, float(cpy_bytes)],
            dtype=torch.float64,
            device=device,
        )
        if world > 1 and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        if has_taus:
            tau_pack = torch.zeros((n_docs, n_taus + 1), dtype=torch.float64, device=device)
            tau_pack[:, :n_taus] = torch.from_numpy(doc_tau_nll).to(device)
            tau_pack[:, n_taus] = torch.from_numpy(doc_bytes).to(device)
            if world > 1 and dist.is_initialized():
                dist.all_reduce(tau_pack, op=dist.ReduceOp.SUM)
            tau_pack_np = tau_pack.cpu().numpy()
            doc_tau_nll = tau_pack_np[:, :n_taus]
            doc_bytes = tau_pack_np[:, n_taus]
        ln2 = math.log(2.0)
        all_nll = float(stats[0].item())
        all_bytes = int(round(float(stats[1].item())))
        s_nll = float(stats[2].item())
        s_bytes = int(round(float(stats[3].item())))
        c_nll = float(stats[4].item())
        c_bytes = int(round(float(stats[5].item())))
        all_bpb = (all_nll / ln2) / float(all_bytes) if all_bytes > 0 else 99.0
        syn_bpb = (s_nll / ln2) / float(s_bytes) if s_bytes > 0 else 99.0
        cpy_bpb = (c_nll / ln2) / float(c_bytes) if c_bytes > 0 else 99.0
        if has_taus:
            return all_bpb, all_bytes, syn_bpb, cpy_bpb, doc_tau_nll, doc_bytes
        if not return_detail:
            return all_bpb, all_bytes
        return all_bpb, all_bytes, syn_bpb, cpy_bpb
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def fit_and_select_post_id_inv_tau(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    fit_docs,
    val_docs,
    rank: int,
    world: int,
    base_tau: float = 1.0,
    pseudo_ms=(24.0, 48.0, 96.0, 192.0),
    hier_ms=(48.0, 32.0),
    repo_ids=None,
    rcap: float = 8.0,
    n_newton: int = 6,
    smoke_small: bool = False,
    force_accept: bool = False,
):
    """Distributed Empirical-Bayes `id_inv_tau[ids[t]]` (`post_logit`) solver on repo-disjoint `/data/train`
    `fit_docs` comparing flat 1D Newton and 3-Stage Hierarchical `DualSurface` (`suffix3 -> lemma -> token`)
    + per-`(repo, x_id)` `rcap` Newton, gated by split-half (`full`, `even`, `odd`) gain on held-out `val_docs`.
    """
    t0 = time.perf_counter()
    fit_list = list(fit_docs)
    val_list = list(val_docs)
    if not fit_list or not val_list:
        return None, {"accepted": False, "reason": "empty_docs", "fit_s": 0.0}

    device = model.embed.weight.device
    was_training = model.training
    model.eval()
    try:
        T = int(model.c["seq_len"])
        S = max(1, T // 2)
        V = int(model.c["vocab"])
        eos_id = int(ctok.eos_id)
        pb_lens = ctok.pb_lens

        if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
            W = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        else:
            W = model.lm_head.weight
        use_fp32_mm = (device.type == "cuda")
        W_bf16_t = W.to(torch.bfloat16).t() if use_fp32_mm else None
        W_fp32_t = None if use_fp32_mm else W.float().t()
        eb_eval = model.effective_bias()
        bias_f = eb_eval.detach().float() if eb_eval is not None else None

        r_raw_map = {}
        r_compact = []
        for d_pos, doc in enumerate(fit_list):
            rk = int(repo_ids[doc]) if (repo_ids is not None and 0 <= int(doc) < len(repo_ids)) else int(d_pos)
            if rk not in r_raw_map:
                r_raw_map[rk] = len(r_raw_map)
            r_compact.append(r_raw_map[rk])
        n_repos_fit = max(1, len(r_raw_map))

        def _make_wins(d_list):
            wins = []
            for d_pos, doc in enumerate(d_list):
                slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
                has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
                shi_ne = shi - int(has_eos)
                n = shi_ne - slo
                if n < 2:
                    continue
                lo, prev_hi = 0, 0
                while True:
                    hi = min(n, lo + T)
                    score_from = max(1, prev_hi - lo)
                    wins.append((-(hi - lo), d_pos, slo + lo, slo + hi, score_from))
                    if hi >= n:
                        break
                    prev_hi = hi
                    lo += S
            wins.sort()
            return wins

        fit_wins = _make_wins(fit_list)
        my_fit_wins = fit_wins[rank::world]
        max_rows_loc = 4096 if smoke_small else 49152
        hq_parts, in_parts, tgt_parts, rp_parts = [], [], [], []
        m_loc = 0
        hq_dt = torch.bfloat16 if use_fp32_mm else torch.float32
        for _, _dp, w_lo, w_hi, score_from in my_fit_wins:
            if m_loc >= max_rows_loc:
                break
            ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
            cats_np = np.asarray(cats[w_lo:w_hi], dtype=np.uint8)
            arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
            if not np.any(arg_mask):
                continue
            q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
            rem = max_rows_loc - m_loc
            if len(q_pos_np) > rem:
                q_pos_np = q_pos_np[:rem]
            ids_t = torch.from_numpy(ids_np).to(device)
            cu, mx = M.doc_boundaries(ids_t[None], eos_id=eos_id)
            h = model.hidden(ids_t, cu, mx)
            q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
            hq_parts.append(h.index_select(0, q_ix).to(hq_dt).contiguous())
            in_parts.append(ids_t.index_select(0, q_ix))
            tgt_parts.append(ids_t.index_select(0, q_ix + 1))
            rp_parts.append(torch.full((len(q_pos_np),), int(r_compact[_dp]), dtype=torch.long, device=device))
            m_loc += int(len(q_pos_np))

        cnt_t = torch.tensor([float(m_loc)], dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
        m_tot = int(round(float(cnt_t.item())))
        min_req = 4 if smoke_small else 64
        if m_tot < min_req:
            return None, {"accepted": False, "reason": "too_few_fit_tokens", "fit_tokens": m_tot, "fit_s": round(time.perf_counter() - t0, 2)}

        if m_loc > 0:
            hq_loc = torch.cat(hq_parts, dim=0) if len(hq_parts) > 1 else hq_parts[0]
            in_loc = torch.cat(in_parts, dim=0) if len(in_parts) > 1 else in_parts[0]
            tgt_loc = torch.cat(tgt_parts, dim=0) if len(tgt_parts) > 1 else tgt_parts[0]
            rp_loc = torch.cat(rp_parts, dim=0) if len(rp_parts) > 1 else rp_parts[0]
        else:
            hq_loc = in_loc = tgt_loc = rp_loc = None
        del hq_parts, in_parts, tgt_parts, rp_parts

        if float(rcap) > 0.0:
            cnt_rv = torch.zeros(n_repos_fit * V, dtype=torch.float32, device=device)
            if m_loc > 0:
                rv_idx = rp_loc * V + in_loc
                cnt_rv.scatter_add_(0, rv_idx, torch.ones(m_loc, dtype=torch.float32, device=device))
            if world > 1 and dist.is_initialized():
                dist.all_reduce(cnt_rv, op=dist.ReduceOp.SUM)
            if m_loc > 0:
                w_cap_loc = (float(rcap) / cnt_rv.index_select(0, rv_idx).clamp_min(1.0)).clamp_max(1.0)
                del rv_idx
            else:
                w_cap_loc = None
            del cnt_rv
        else:
            w_cap_loc = None
        del rp_loc

        g0 = 1.0 / max(1e-4, float(base_tau))
        s_lo = 0.72 * g0
        s_hi = 1.38 * g0
        K = len(pseudo_ms)
        lams = torch.tensor([float(m) for m in pseudo_ms], dtype=torch.float64, device=device).unsqueeze(1)
        s_mat = torch.full((K, V), g0, dtype=torch.float64, device=device)
        gh_pack = torch.zeros((2, K, V), dtype=torch.float64, device=device)
        cand_tags = ["base_tau"] + [f"flat_m{int(round(float(m)))}" for m in pseudo_ms]

        for _ in range(max(1, int(n_newton))):
            gh_pack.zero_()
            if m_loc > 0:
                for c0 in range(0, m_loc, 2048):
                    c1 = min(m_loc, c0 + 2048)
                    hq_c = hq_loc[c0:c1]
                    ic = in_loc[c0:c1]
                    tc = tgt_loc[c0:c1]
                    if use_fp32_mm:
                        logits = torch.mm(hq_c, W_bf16_t, out_dtype=torch.float32)
                    else:
                        logits = hq_c.float() @ W_fp32_t
                    if bias_f is not None:
                        logits.add_(bias_f)
                    z0 = logits - logits.max(dim=-1, keepdim=True).values
                    z0_tgt = z0.gather(1, tc[:, None])[:, 0]
                    for k_i in range(K):
                        sc = s_mat[k_i].index_select(0, ic).float()
                        w = torch.exp(z0 * sc.unsqueeze(-1))
                        Z_sum = w.sum(dim=-1)
                        wz = w * z0
                        mu0 = wz.sum(dim=-1) / Z_sum
                        e2 = (wz * z0).sum(dim=-1) / Z_sum
                        var = (e2 - mu0.square()).clamp_min(0.0)
                        gh_pack[0, k_i].scatter_add_(0, ic, (mu0 - z0_tgt).to(torch.float64))
                        gh_pack[1, k_i].scatter_add_(0, ic, var.to(torch.float64))
            if world > 1 and dist.is_initialized():
                dist.all_reduce(gh_pack, op=dist.ReduceOp.SUM)
            step_mat = (gh_pack[0] + lams * (s_mat - g0)) / (gh_pack[1] + lams).clamp_min(1e-6)
            s_mat = (s_mat - step_mat.clamp(-0.20, 0.20)).clamp(s_lo, s_hi)
        del gh_pack

        surf_r = (
            model.surface_rows
            if (model.surface_rows is not None and model.surface_rows.numel() > 0)
            else model.head_surface_rows
        )
        hier_list = [float(m) for m in hier_ms] if hier_ms else []
        has_hier = (
            len(hier_list) > 0
            and surf_r is not None
            and surf_r.ndim == 2
            and int(surf_r.shape[0]) == V
            and int(surf_r.shape[1]) >= 3
        )
        s_hier_f = None
        if has_hier:
            H = len(hier_list)
            lams_h = torch.tensor(hier_list, dtype=torch.float64, device=device).unsqueeze(1)
            lem_map = surf_r[:, 0].to(device=device, dtype=torch.long).clamp(0, V - 1)
            suf_map = surf_r[:, 2].to(device=device, dtype=torch.long).clamp(0, V - 1)

            def _run_newton_stage(s_cur, prior_mat, map_vec):
                gh_h = torch.zeros((2, H, V), dtype=torch.float64, device=device)
                for _ in range(max(1, int(n_newton))):
                    gh_h.zero_()
                    if m_loc > 0:
                        for c0 in range(0, m_loc, 2048):
                            c1 = min(m_loc, c0 + 2048)
                            hq_c = hq_loc[c0:c1]
                            ic = in_loc[c0:c1]
                            tc = tgt_loc[c0:c1]
                            wc = w_cap_loc[c0:c1] if w_cap_loc is not None else 1.0
                            gc = map_vec.index_select(0, ic) if map_vec is not None else ic
                            if use_fp32_mm:
                                logits = torch.mm(hq_c, W_bf16_t, out_dtype=torch.float32)
                            else:
                                logits = hq_c.float() @ W_fp32_t
                            if bias_f is not None:
                                logits.add_(bias_f)
                            z0 = logits - logits.max(dim=-1, keepdim=True).values
                            z0_tgt = z0.gather(1, tc[:, None])[:, 0]
                            for h_i in range(H):
                                sc = s_cur[h_i].index_select(0, gc).float()
                                w = torch.exp(z0 * sc.unsqueeze(-1))
                                Z_sum = w.sum(dim=-1)
                                wz = w * z0
                                mu0 = wz.sum(dim=-1) / Z_sum
                                e2 = (wz * z0).sum(dim=-1) / Z_sum
                                var = (e2 - mu0.square()).clamp_min(0.0)
                                gh_h[0, h_i].scatter_add_(0, gc, (wc * (mu0 - z0_tgt)).to(torch.float64))
                                gh_h[1, h_i].scatter_add_(0, gc, (wc * var).to(torch.float64))
                    if world > 1 and dist.is_initialized():
                        dist.all_reduce(gh_h, op=dist.ReduceOp.SUM)
                    step_h = (gh_h[0] + lams_h * (s_cur - prior_mat)) / (gh_h[1] + lams_h).clamp_min(1e-6)
                    s_cur = (s_cur - step_h.clamp(-0.20, 0.20)).clamp(s_lo, s_hi)
                return s_cur

            prior_grp = torch.full((H, V), g0, dtype=torch.float64, device=device)
            s_grp = _run_newton_stage(prior_grp.clone(), prior_grp, suf_map)
            prior_lem = s_grp.index_select(1, suf_map)
            s_lem = _run_newton_stage(prior_lem.clone(), prior_lem, lem_map)
            prior_tok = s_lem.index_select(1, lem_map)
            s_hier = _run_newton_stage(prior_tok.clone(), prior_tok, None)
            s_hier_f = s_hier.float()
            rc_tag = f"_rcap{int(round(float(rcap)))}" if float(rcap) > 0.0 else ""
            cand_tags.extend([f"hier_m{int(round(m))}{rc_tag}" for m in hier_list])
            del prior_grp, s_grp, prior_lem, s_lem, prior_tok, s_hier

        del hq_loc, in_loc, tgt_loc, w_cap_loc

        cand_parts = [torch.full((1, V), g0, dtype=torch.float32, device=device), s_mat.float()]
        if s_hier_f is not None:
            cand_parts.append(s_hier_f)
        cand_s = torch.cat(cand_parts, dim=0)
        n_cands = int(cand_s.shape[0])
        n_val = len(val_list)
        doc_cand_nll = np.zeros((n_val, n_cands), dtype=np.float64)
        doc_bytes = np.zeros(n_val, dtype=np.float64)
        val_wins = _make_wins(val_list)
        my_val_wins = val_wins[rank::world]

        for _, d_pos, w_lo, w_hi, score_from in my_val_wins:
            ids_np = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
            cats_np = np.asarray(cats[w_lo:w_hi], dtype=np.uint8)
            arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
            if not np.any(arg_mask):
                continue
            q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
            w_bytes = int(pb_lens[ids_np[q_pos_np + 1]].sum())
            ids_t = torch.from_numpy(ids_np).to(device)
            cu, mx = M.doc_boundaries(ids_t[None], eos_id=eos_id)
            h = model.hidden(ids_t, cu, mx)
            q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
            in_tok = ids_t.index_select(0, q_ix)
            tgt_tok = ids_t.index_select(0, q_ix + 1)
            c_acc = torch.zeros(n_cands, dtype=torch.float64, device=device)
            for c0 in range(0, len(q_ix), 512):
                qc = q_ix[c0 : c0 + 512]
                ic = in_tok[c0 : c0 + 512]
                tc = tgt_tok[c0 : c0 + 512]
                hq = h.index_select(0, qc)
                if use_fp32_mm:
                    logits = torch.mm(hq.to(torch.bfloat16), W_bf16_t, out_dtype=torch.float32)
                else:
                    logits = hq.float() @ W_fp32_t
                if bias_f is not None:
                    logits.add_(bias_f)
                tgt_logit = logits.gather(1, tc[:, None])[:, 0]
                for ci in range(n_cands):
                    sc = cand_s[ci].index_select(0, ic)
                    lse_ci = torch.logsumexp(logits * sc.unsqueeze(-1), dim=-1)
                    c_acc[ci] += (lse_ci - tgt_logit * sc).to(torch.float64).sum()
            doc_cand_nll[d_pos] += c_acc.cpu().numpy()
            doc_bytes[d_pos] += float(w_bytes)

        val_pack = torch.zeros((n_val, n_cands + 1), dtype=torch.float64, device=device)
        val_pack[:, :n_cands] = torch.from_numpy(doc_cand_nll).to(device)
        val_pack[:, n_cands] = torch.from_numpy(doc_bytes).to(device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(val_pack, op=dist.ReduceOp.SUM)
        vp_np = val_pack.cpu().numpy()
        doc_cand_nll = vp_np[:, :n_cands]
        doc_bytes = vp_np[:, n_cands]

        ln2 = math.log(2.0)
        tot_b = float(doc_bytes.sum())
        ev_b = float(doc_bytes[0::2].sum())
        od_b = float(doc_bytes[1::2].sum())
        if tot_b <= 0.0:
            return None, {"accepted": False, "reason": "zero_val_bytes", "fit_tokens": m_tot, "fit_s": round(time.perf_counter() - t0, 2)}

        full_bpb = (doc_cand_nll.sum(axis=0) / ln2) / tot_b
        best_ci = int(np.argmin(full_bpb[1:])) + 1
        g_full = float(full_bpb[0] - full_bpb[best_ci])
        if len(doc_bytes) >= 4 and ev_b > 0.0 and od_b > 0.0:
            even_bpb = (doc_cand_nll[0::2].sum(axis=0) / ln2) / ev_b
            odd_bpb = (doc_cand_nll[1::2].sum(axis=0) / ln2) / od_b
            g_even = float(even_bpb[0] - even_bpb[best_ci])
            g_odd = float(odd_bpb[0] - odd_bpb[best_ci])
            accepted = bool(force_accept or (g_full >= 2e-4 and g_even >= 1e-4 and g_odd >= 1e-4))
        else:
            g_even = g_full
            g_odd = g_full
            accepted = bool(force_accept)

        s_best = cand_s[best_ci].detach().clone()
        all_ms = [float(m) for m in pseudo_ms] + ([float(m) for m in hier_ms] if has_hier else [])
        best_pm = float(all_ms[best_ci - 1]) if 0 <= (best_ci - 1) < len(all_ms) else 0.0
        best_tag = cand_tags[best_ci] if 0 <= best_ci < len(cand_tags) else f"cand_{best_ci}"
        info = {
            "accepted": accepted,
            "best_cand_tag": best_tag,
            "best_pseudo_m": best_pm,
            "rcap": float(rcap),
            "base_tau": round(float(base_tau), 4),
            "base_val_bpb": round(float(full_bpb[0]), 6),
            "best_val_bpb": round(float(full_bpb[best_ci]), 6),
            "gain_full_bpb": round(g_full, 6),
            "gain_even_bpb": round(g_even, 6),
            "gain_odd_bpb": round(g_odd, 6),
            "cand_tags": cand_tags,
            "cand_bpbs": [round(float(x), 6) for x in full_bpb.tolist()],
            "s_min": round(float(s_best.min().item()), 4),
            "s_max": round(float(s_best.max().item()), 4),
            "fit_tokens": m_tot,
            "fit_docs": len(fit_list),
            "fit_s": round(time.perf_counter() - t0, 2),
        }
        return (s_best if accepted else None), info
    finally:
        if was_training:
            model.train()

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

    enc = worker_encoder(ctok)
    tok_buf = []
    cat_buf = []
    buf_toks = 0
    with open(tok_sh_path, "wb") as f_tok, open(cat_sh_path, "wb") as f_cat:
        for k_loc, g_idx in enumerate(range(d0, d1)):
            src_idx = int(doc_indices[g_idx])
            slo, shi = int(src_offs[src_idx, 0]), int(src_offs[src_idx, 1])
            s, hb, he = src_dec.decode_body(src_toks, slo, shi)
            repo_fbs[k_loc] = (DSIR.extract_repo_key_from_body(s) or _extract_repo_name_str(s)) if s else ""
            ids_body = enc(s) if s else []
            n_i = len(ids_body) + int(hb) + int(he)
            arr = np.empty(n_i, dtype=np.uint16)
            p_w = 0
            if hb:
                arr[0] = bos_id
                p_w = 1
            if len(ids_body):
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


def split_and_guard_holdout_docs(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    k_aux_fit: int,
    k_val: int,
    seed: int,
    seq_len: int,
    prev_fit=None,
    prev_val=None,
):
    """Selects (or refines on metadata hot-swap) strictly repo-disjoint `aux_fit_docs`, `val_eval_docs`, and `train_excl`."""
    n = len(offs)
    repos = meta[1] if meta is not None else ([""] * n)
    rc = collections.Counter(r for r in repos if r)

    if prev_fit is None and prev_val is None:
        k_tot = max(0, int(k_aux_fit) + int(k_val))
        raw_hold = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_tot, seed, seq_len)
        rng_sp = np.random.default_rng((int(seed), 88881))
        shuf = list(raw_hold)
        rng_sp.shuffle(shuf)
        val_docs = sorted(int(x) for x in shuf[:int(k_val)])
        val_repos = {repos[d] for d in val_docs if repos[d]}
        val_phs = {int(prompt_hashes[d]) for d in val_docs}
        fit_cands = [
            int(x) for x in shuf[int(k_val):]
            if (not repos[int(x)] or repos[int(x)] not in val_repos)
            and (int(prompt_hashes[int(x)]) not in val_phs)
        ]
        fit_docs = sorted(fit_cands[:int(k_aux_fit)])
    else:
        # Preserve Stage-1 unseen guarantee: NEVER add docs Stage 1 could have trained on!
        cand_val = [int(d) for d in prev_val if not repos[int(d)] or rc[repos[int(d)]] <= 6]
        val_docs = cand_val if len(cand_val) >= max(4, (len(prev_val) * 3) // 4) else list(prev_val)
        val_repos = {repos[d] for d in val_docs if repos[d]}
        val_phs = {int(prompt_hashes[d]) for d in val_docs}
        cand_fit = [
            int(d) for d in prev_fit
            if (not repos[int(d)] or (rc[repos[int(d)]] <= 6 and repos[int(d)] not in val_repos))
            and (int(prompt_hashes[int(d)]) not in val_phs)
        ]
        fit_docs = cand_fit if len(cand_fit) >= max(8, len(prev_fit) // 2) else [
            int(d) for d in prev_fit
            if (not repos[int(d)] or repos[int(d)] not in val_repos)
            and (int(prompt_hashes[int(d)]) not in val_phs)
        ]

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


_RE_WS_SLUG = re.compile(r"/workspace/([A-Za-z0-9_.\-]+)")
_SUB10_SCAN_CTX = None


def _extract_exact_repo_key_marin(src_toks, src_offs, src_dec, doc_idx: int) -> str:
    """Extracts exact canonical OpenHands `repo_key` (`<owner>_<repo>`) from random-access `tokens.bin`."""
    slo, shi = int(src_offs[doc_idx, 0]), int(src_offs[doc_idx, 1])
    if shi <= slo:
        return ""
    eot = src_dec.eot_id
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


def _sub10_scan_worker(bounds):
    lo, hi = bounds
    src_toks, src_offs, src_dec = _SUB10_SCAN_CTX
    found = 0
    matched = []
    for i in range(int(lo), int(hi)):
        rk = _extract_exact_repo_key_marin(src_toks, src_offs, src_dec, i)
        if rk:
            found += 1
            if hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0"):
                matched.append(i)
    return found, matched


def run_pre_cuda_fused_setup(args, rank: int, world: int, t_start_epoch: float):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU."""
    global _FUSED_SETUP_CTX, _SUB10_SCAN_CTX
    train_sub = os.path.join(args.data, "train")
    train_dir = train_sub if os.path.isfile(os.path.join(train_sub, "tokens.bin")) else args.data
    tok_src_path = M.resolve_tokenizer_path(
        os.path.join(args.data, "tokenizer", "tokenizer.json"),
        os.path.join(args.data, "tokenizer.json"),
        os.path.join(train_dir, "tokenizer.json"),
    )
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

        # 1. Launch streaming metadata scanner IMMEDIATELY in background
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)

        sub10_cand_idx = None
        if args.sub10_sha1:
            t_s10 = time.perf_counter()
            n_tot_raw = len(src_offs)
            n_cpu_s10 = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
            s_workers = min(64, max(1, n_cpu_s10 - 2), max(1, n_tot_raw // 32))
            s_bounds = np.linspace(0, n_tot_raw, s_workers + 1, dtype=np.int64)
            s_tasks = [(int(s_bounds[k]), int(s_bounds[k + 1])) for k in range(s_workers)]
            _SUB10_SCAN_CTX = (src_toks, src_offs, src_dec)
            try:
                if s_workers > 1:
                    with multiprocessing.get_context("fork").Pool(processes=s_workers) as s_pool:
                        s_parts = s_pool.map(_sub10_scan_worker, s_tasks)
                else:
                    s_parts = [_sub10_scan_worker(s_tasks[0])]
            finally:
                _SUB10_SCAN_CTX = None
            n_ws_found = sum(p[0] for p in s_parts)
            matched = [idx for p in s_parts for idx in p[1]]
            if n_ws_found < int(0.5 * max(1, n_tot_raw)):
                raw_m_sub, _, _ = meta_scanner.join()
                if raw_m_sub is not None:
                    repos_all = raw_m_sub[1]
                    matched = [
                        i for i, rk in enumerate(repos_all)
                        if rk and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")
                    ]
                else:
                    matched = []
                    for i in range(n_tot_raw):
                        s_hdr, _, _ = src_dec.decode_body(src_toks, int(src_offs[i, 0]), min(int(src_offs[i, 1]), int(src_offs[i, 0]) + 4096))
                        rk = _extract_repo_name_str(s_hdr) if s_hdr else ""
                        if rk and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0"):
                            matched.append(i)
            if len(matched) >= min(64, max(8, n_tot_raw // 32)):
                sub10_cand_idx = np.asarray(matched, dtype=np.int64)
                print(
                    f"[sub10_sha1] matched={len(sub10_cand_idx)}/{n_tot_raw} "
                    f"ws_found={n_ws_found} in {time.perf_counter()-t_s10:.2f}s",
                    flush=True,
                )

        # 2. Fit IsoHomoCopyTikTok BPE across all 96 CPU cores
        t_tok0 = time.perf_counter()
        pre_hold_src = set()
        if sub10_cand_idx is not None:
            if (args.val_docs > 0 or args.swa_enable) and len(sub10_cand_idx) >= 32:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(sub10_cand_idx, size=min(64, max(4, len(sub10_cand_idx) // 8)), replace=False)
                pre_hold_src = set(int(x) for x in cand_pool)
            outside_sub10 = set(range(len(src_offs))) - set(int(x) for x in sub10_cand_idx)
            tok_excl_src = pre_hold_src | outside_sub10
        else:
            if (args.val_docs > 0 or args.swa_enable) and len(src_offs) >= 128:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(len(src_offs), size=min(128, len(src_offs) // 8), replace=False)
                pre_hold_src = set(int(x) for x in cand_pool)
            tok_excl_src = pre_hold_src
        ctok = fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            exclude_src_set=tok_excl_src,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
            sys_macro_enable=bool(args.sys_macro_enable),
            extra_root=(os.path.join(train_dir, "extra") if args.use_extra_dsir else None),
        )
        ctok.save(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Calibrate & run 64-worker forked fused `decode + repo_fb + encode + 9-cat pretag + hashes`
        t_retok0 = time.perf_counter()
        tagger = ToolArgsTokenTagger(ctok)
        n_total = len(src_offs)
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers = min(64, max(1, n_cpu - 2))

        base_doc_pool = sub10_cand_idx if sub10_cand_idx is not None else np.arange(n_total, dtype=np.int64)
        n_pool = len(base_doc_pool)
        if 0 < args.max_steps <= 16 and args.seq_len < 8192:
            n_use = min(n_pool, max(96, args.max_steps * args.batch * 10))
            cal_mb_s = 0.0
        else:
            cal_n = min(n_pool, 24)
            cal_pos = np.linspace(0, n_pool - 1, cal_n, dtype=np.int64)
            cal_idx = base_doc_pool[cal_pos]
            cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
            cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
            tc0 = time.perf_counter()
            for s_cal in cal_texts:
                ctok.encode(s_cal)
            tc = max(1e-3, time.perf_counter() - tc0)
            cal_mb_s = (cal_bytes / 1e6) / tc
            est_total_mb = (cal_bytes / max(1, cal_n)) * n_pool / 1e6
            est_wall_s = est_total_mb / max(0.5, cal_mb_s * n_workers * 0.72)
            if est_wall_s <= args.retok_max_s:
                n_use = n_pool
            else:
                frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
                n_use = min(n_pool, max(1, int(round(n_pool * frac))))

        doc_indices = (
            base_doc_pool[np.linspace(0, n_pool - 1, n_use, dtype=np.int64)]
            if n_use < n_pool
            else base_doc_pool
        )
        eff_workers = min(n_workers, max(1, len(doc_indices)))
        est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
        tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)

        bounds = token_bounds(src_offs, doc_indices, eff_workers)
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
        dsir_plan = {"enabled": False, "reason": "disabled", "admitted": [], "p_lang": {"other": 1.0}}
        if args.use_extra_dsir:
            try:
                act_cost_pre = max(
                    10.0,
                    0.80 * float(_inkling_logical_visits(args)) * (float(args.hidden) / 1024.0) * (1.25 + float(args.mlp_dim) / 4096.0),
                )
                tok_rate_pre = 1.05e6 * min(1.25, 19.5 / act_cost_pre)
                if args.max_steps > 0:
                    est_upper_toks = float(args.max_steps * max(1, args.batch) * max(1, args.seq_len)) * 1.35
                elif args.target_train_wall > 0.0:
                    est_upper_toks = max(30.0, float(args.target_train_wall) - 55.0) * tok_rate_pre
                else:
                    est_upper_toks = 1.0e12
                if est_upper_toks / max(1.0, 0.56 * float(total_toks)) >= float(args.extra_r_trigger):
                    dsir_plan = DSIR.probe_extra_dsir_plan(
                        train_dir, src_toks, src_offs, src_dec,
                        doc_indices=doc_indices,
                        hard_js_max=float(args.extra_hard_js_max),
                        soft_js_max=float(args.extra_soft_js_max),
                        seed=int(args.seed),
                    )
                else:
                    dsir_plan = {"enabled": False, "reason": "below_r_trigger", "admitted": [], "p_lang": {"other": 1.0}}
            except Exception as _e_dsir:
                traceback.print_exc(file=sys.stderr)
                dsir_plan = {"enabled": False, "reason": f"probe_exc:{_e_dsir}", "admitted": [], "p_lang": {"other": 1.0}}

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
            "dsir_plan": dsir_plan,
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
        t_tok_fit = float(ready_info["tok_fit_s"])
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
    t_wall0 = _PROCESS_T0
    t_start_epoch = time.time()
    args = parse()
    use_ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    meta_scanner = None
    loader = None
    extra_pool = None
    _run_ok = False
    try:
        # 1-3. Pre-CUDA 64-worker forked fused setup BEFORE touching CUDA or NCCL!
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
        ) = run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        t_tok_fit = float(retok_stats["tok_fit_s"])
        dsir_plan = retok_stats.get("dsir_plan", {"enabled": False, "reason": "none", "admitted": []})
        pretag_s = 0.0

        # Initialize CUDA + NCCL AFTER forked CPU workers have cleanly exited
        if use_ddp:
            if torch.cuda.is_available():
                local_rank = int(os.environ["LOCAL_RANK"])
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                dist.init_process_group("nccl", device_id=device)
            else:
                dist.init_process_group("gloo")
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

        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Zero-wait metadata poll + Unseen-Repo Holdout Split (`val_eval_docs`) + Seen-Train Probe (`seen_eval_docs`)
        smoke_small = (0 < args.max_steps <= 16) or (len(offs) < 1024)
        if smoke_small:
            v_cap = int(args.val_docs) if args.val_docs > 0 else 4
            k_val_eval = min(v_cap, 4, max(1, len(offs) // 32)) if (args.val_docs > 0 or args.swa_enable or args.use_id_inv_tau) else 0
            k_aux_fit = min(max(1, int(args.aux_fit_docs)), 4, max(1, len(offs) // 32)) if args.use_id_inv_tau else 0
            k_seen_eval = min(int(args.seen_eval_docs), 4, max(1, len(offs) // 32)) if args.seen_eval_docs > 0 else 0
        else:
            k_val_eval = int(args.val_docs) if (args.val_docs > 0 or args.swa_enable or args.use_id_inv_tau) else 0
            k_aux_fit = max(0, int(args.aux_fit_docs)) if args.use_id_inv_tau else 0
            k_seen_eval = int(args.seen_eval_docs)

        n_src_docs = int(len(src_offs))
        raw_prim_toks = max(1.0, float(retok_stats["total_toks"]))
        act_cost_est = max(
            10.0,
            0.80 * float(_inkling_logical_visits(args)) * (float(args.hidden) / 1024.0) * (1.25 + float(args.mlp_dim) / 4096.0),
        )
        est_tok_rate = 1.05e6 * min(1.25, 19.5 / act_cost_est)
        if args.max_steps > 0:
            est_mp_toks = float(args.max_steps) * float(max(1, args.batch) * max(1, args.seq_len))
        elif args.target_train_wall > 0.0:
            est_mp_toks = max(30.0, float(args.target_train_wall) - 55.0) * est_tok_rate
        else:
            est_mp_toks = raw_prim_toks
        r_pass_full = est_mp_toks / raw_prim_toks
        eff_one_win = False if r_pass_full > 3.20 else bool(args.one_win_per_sess)
        eff_tier_a = max(float(args.tier_a_frac), 0.92) if r_pass_full > 3.20 else float(args.tier_a_frac)

        def _slice_raw_meta(raw_m):
            if raw_m is None:
                return None
            if len(doc_indices) != n_src_docs:
                res_full, repos_full, insts_full = raw_m
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return raw_m

        def _extract_repo_sets(act_meta, excl_set):
            if act_meta is None:
                return [], [], []
            res_a, repos_l, _ = act_meta
            hold_r, res1_r, all_r = set(), set(), set()
            n_d = min(len(offs), len(repos_l))
            for d_i in range(n_d):
                rk_c = DSIR.canon_repo_key(repos_l[d_i])
                if not rk_c:
                    continue
                if d_i in excl_set:
                    hold_r.add(rk_c)
                else:
                    all_r.add(rk_c)
                    if d_i < len(res_a) and int(res_a[d_i]) == 1:
                        res1_r.add(rk_c)
            return sorted(hold_r), sorted(res1_r), sorted(all_r)

        if rank == 0:
            try:
                shard_of, n_prompts, eff_shards = assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                raw_meta, meta_s, meta_err = meta_scanner.try_join(max_wait_s=0.05, force_kill=False)
                meta_pending = (meta_err == "running")
                if raw_meta is not None:
                    active_meta = _slice_raw_meta(raw_meta)
                else:
                    active_meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))

                aux_fit_docs, val_eval_docs, train_excl_set = split_and_guard_holdout_docs(
                    offs, active_meta, prompt_hashes, k_aux_fit, k_val_eval, args.seed, args.seq_len
                )
                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, active_meta, prompt_hashes, train_excl_set,
                    T=args.seq_len,
                    one_win_per_sess=eff_one_win,
                    tier_a_frac=eff_tier_a,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    fix_mean_q=bool(args.fix_mean_q),
                )
                hold_rl, res1_rl, all_rl = _extract_repo_sets(active_meta, train_excl_set)
                sel_stats["r_pass_full"] = round(r_pass_full, 3)
                sel_stats["eff_one_win"] = bool(eff_one_win)
                sel_stats["meta_pending_s1"] = bool(meta_pending)
                sel_stats["n_aux_fit"] = len(aux_fit_docs)
                sel_stats["n_val_eval"] = len(val_eval_docs)
                plan_pkg = (
                    shard_of, n_prompts, eff_shards, aux_fit_docs, val_eval_docs, sorted(train_excl_set),
                    p_inc, repo_ids, sel_stats, round(meta_s, 2), meta_err, bool(meta_pending),
                    hold_rl, res1_rl, all_rl,
                )
            except Exception as _e_plan:
                traceback.print_exc(file=sys.stderr)
                n_o = len(offs)
                fb_sh = np.zeros(n_o, dtype=np.int32)
                fb_p = np.ones(n_o, dtype=np.float64)
                fb_rid = np.arange(n_o, dtype=np.int32)
                plan_pkg = (
                    fb_sh, max(1, n_o), 1, [], [], [],
                    fb_p, fb_rid, {"fallback_err": str(_e_plan)}, 0.0, f"exc:{_e_plan}", False,
                    [], [], [],
                )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            shard_of, n_prompts, eff_shards, aux_fit_docs, val_eval_docs, train_excl_list,
            p_inc, repo_ids, sel_stats, meta_s, meta_err, meta_pending,
            holdout_repos_l, train_res1_repos_l, train_all_repos_l,
        ) = plan_pkg
        train_excl_set = set(train_excl_list)
        seen_eval_docs = pick_seen_eval_docs(offs, p_inc, train_excl_set, k_seen_eval, args.seed, args.seq_len)
        resampler_box = [GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)]

        # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule (guarded by unclocked Stage-3 warmup)
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        n_logical_visits = _inkling_logical_visits(args)
        act_cost = float(n_logical_visits) * (1.25 + float(args.mlp_dim) / 4096.0)
        s3_dbl = bool(args.checkpoint_loop) if int(args.stage3_double_batch) < 0 else bool(args.stage3_double_batch)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            if T_final <= 32768:
                T1 = max(128, T_final // 2)
                B1 = B_final * 2
                T2 = T_final
                B2 = B_final
                T3 = T_final
                B3 = (B_final * 2) if s3_dbl else B_final
            else:
                T1 = max(128, T_final // 4)
                B1 = B_final * 2
                T2 = max(256, T_final // 2)
                B2 = B_final
                T3 = T_final
                B3 = B_final
            if (T3, B3) == (T2, B2):
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, 2.0),
                ]
            else:
                stages = [
                    (T1, B1, float(args.stage1_end)),
                    (T2, B2, float(args.stage2_end)),
                    (T3, B3, 2.0),
                ]
        else:
            stages = [(T_final, B_final, 2.0)]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)
        layer_windows = _inkling_layer_windows(args)

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                one_win_per_sess=eff_one_win,
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=layer_windows,
            )

        epoch_cache = {}
        for (T_s, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        # 6. Build Pure-Static `D=1024` Inkling 2 Mini + 4 Group D Kernels + `#33e57c7` Init + DualSurface + BurstClamp
        mcfg = _build_inkling_cfg(args, ctok.vocab_size, ctok.bos_id, ctok.eos_id, T_final)
        model = M.Inkling2Mini(mcfg).to(device)
        model.reset_parameters(args.seed)
        surf_rows_all = None
        if args.use_in_surface or args.use_surf_head:
            surf_rows_all = LEX.surface_rows(
                ctok.pb,
                tagger.canon_lut,
                specials=(
                    *ctok.special_tokens.values(),
                    *ctok.system_bodies.values(),
                    ctok.bos_id,
                    ctok.eos_id,
                ),
            ).to(device=device, dtype=torch.long)
        if args.use_in_surface:
            model.surface_rows = surf_rows_all.clone()
            LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
        if args.use_surf_head:
            model.head_surface_rows = surf_rows_all.clone()
            LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)
        disp_stats = {"enabled": False, "mode": str(args.disp_mode)}
        use_disp_clamp = bool(args.use_head_bias) and str(args.disp_mode) in ("pos_excess", "full_center")
        if use_disp_clamp:
            g_disp, disp_stats = DSIR.compute_repo_disp_gate(
                toks, offs, repo_ids, train_excl_set, ctok.vocab_size,
                rank=rank, world=world, device=device, use_ddp=use_ddp,
                d0=float(args.disp_d0), kappa=float(args.disp_kappa),
            )
            disp_stats["enabled"] = True
            disp_stats["mode"] = str(args.disp_mode)
            model.disp_gate = g_disp
            model.disp_mode = str(args.disp_mode)
        head_prior_stats = {"enabled": False}
        use_head_prior = bool(args.use_head_bias) and bool(args.use_head_prior)
        if use_head_prior:
            hp, head_prior_stats = DSIR.compute_head_marginal_bias(
                toks, cats_mmap, offs, train_excl_set, ctok.vocab_size,
                ctok.bos_id, ctok.eos_id,
                rank=rank, world=world, device=device, use_ddp=use_ddp,
                args_only=bool(args.head_prior_args_only),
                mpt=float(args.head_prior_mpt),
            )
            model.head_prior = hp
            if rank == 0:
                try:
                    print(
                        f"[head_prior] mode={head_prior_stats.get('mode')} "
                        f"args_toks={head_prior_stats.get('tot_args_toks', 0):,} "
                        f"all_toks={head_prior_stats.get('tot_all_toks', 0):,} "
                        f"mpt={head_prior_stats.get('mpt', 0.0)} "
                        f"range=[{head_prior_stats.get('min_prior', 0.0):.3f}, {head_prior_stats.get('max_prior', 0.0):.3f}] "
                        f"lse={head_prior_stats.get('lse_check', 0.0):.2e} "
                        f"dt={head_prior_stats.get('prior_s', 0.0):.3f}s",
                        flush=True,
                    )
                except Exception as _hp_log_e:
                    print(f"[warn] head_prior log failed: {_hp_log_e}", flush=True)

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if args.smem_ce else False
        kcheck_info = M.run_kernel_self_checks(device, use_ddp=use_ddp)
        if rank == 0 and kcheck_info:
            print(f"[kernel_self_checks] {kcheck_info}", flush=True)

        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        opt = OZ.ShardedInklingMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            head_row_eq=float(args.head_row_eq),
            head_bias_lr_scale=float(args.head_bias_lr_scale),
            head_bias_wd=float(args.head_bias_wd),
            wd_emb=float(args.wd_emb),
        )
        if args.compile and device.type == "cuda":
            try:
                opt.warmup_compiled_helpers()
            except Exception as _comp_e:
                if "Compiler" in repr(_comp_e):
                    if rank == 0:
                        print(f"[warn] Inductor unavailable ({_comp_e}); falling back to eager+Triton", flush=True)
                    M._SLIDE_PRE = M._sliding_attn_pre
                    M._FULL_PRE = M._full_attn_pre
                    M._ATTN_POST = M._attn_out_and_sconv
                    M._MLP_POST = M._mlp_and_sconv
                    M._MLP_POST_NORMED = M._mlp_from_normed
                    M._MSG_GATE = M._msg_gate_fn
                    M._HYDRA_MEM = M._hydra_mem_fn
                    M._SMEAR = M._smear_fn
                    OZ._muon_shard_c_row = OZ._muon_shard_step_row
                    OZ._muon_shard_c_col = OZ._muon_shard_step_col
                    OZ._adamh_sh1_c = OZ._adamh_sharded_part1
                    OZ._adamh_sh2_c = OZ._adamh_sharded_part2
                    args.compile = 0
                else:
                    raise

        # Training-only Detached-Head `<tool_call>` TF-MTP-{2,3} with ZERO-COPY flat grad buffer!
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
                    fused=torch.cuda.is_available(),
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
        if args.ctx_only_conj:
            conj_cat_lut = torch.tensor(
                [True, False, True, True, False, False, False, False, True, False],
                dtype=torch.bool, device=device,
            )
        else:
            conj_cat_lut = torch.tensor(
                [True, False, True, True, False, False, True, True, True, True],
                dtype=torch.bool, device=device,
            )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=world,
            surf_rows=(model.head_surface_rows if args.use_surf_head else None),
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

            conj_end = float(args.conj_end) if args.ctx_only_conj else float(args.stage2_end)
            if t_frac >= conj_end:
                conj_scale = 0.0
            elif t_frac <= args.stage1_end:
                conj_scale = 1.0
            else:
                conj_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, conj_end - args.stage1_end)

            beta_conj_cur = (args.beta_conj_max * conj_scale) if has_conj_vocab else 0.0
            lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

        def run_step(
            batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None,
            do_swa_snap: bool = False, do_pema_snap: bool = False,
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
                    vf2 = valid2.to(torch.float32)
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * vf2
                    k2 = min(mtp_cap, N_loc - 1)
                    if args.unbiased_mtp:
                        idx2 = torch.topk(w2_cand + 1e-4 * torch.rand_like(w2_cand) * vf2, k=k2, largest=True, sorted=False).indices
                        w2_sel = w2_cand.index_select(0, idx2)
                    else:
                        w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    vf3 = valid3.to(torch.float32)
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * vf3
                    k3 = min(mtp_cap, N_loc - 2)
                    if args.unbiased_mtp:
                        idx3 = torch.topk(w3_cand + 1e-4 * torch.rand_like(w3_cand) * vf3, k=k3, largest=True, sorted=False).indices
                        w3_sel = w3_cand.index_select(0, idx3)
                    else:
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
            if do_prof:
                ev1.record()

            h_ce = (
                F.dropout(h, p=float(args.head_dropout), training=True)
                if (args.head_dropout > 0.0 and lr_cur > 0.0 and t_frac_cur < 0.90)
                else h
            )
            eff_bias = model.effective_bias()
            loss_main = CK.FusedDenseBF16CE.apply(
                h_ce, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True, eff_bias,
            )

            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                bias_det = eff_bias.detach() if eff_bias is not None else None
                emb_raw = model.embed.weight.detach()
                has_surf_emb = (model.surface_rows is not None and model.surface_rows.numel() > 0)

                def _mtp_emb(tok_ids: torch.Tensor) -> torch.Tensor:
                    return (
                        LEX.embed(tok_ids, emb_raw, model.surface_rows)
                        if has_surf_emb
                        else emb_raw.index_select(0, tok_ids)
                    )

                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    e1_2 = _mtp_emb(tgt.index_select(0, idx2))
                    z2 = mtp_mod.head2(h2_in, e1_2)
                    tgt2 = tgt.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, bias_det,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    h3_in = h.index_select(0, idx3)
                    e1_3 = _mtp_emb(tgt.index_select(0, idx3))
                    e2_3 = _mtp_emb(tgt.index_select(0, idx3 + 1))
                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                    tgt3 = tgt.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, bias_det,
                    )
                    total_loss = total_loss + lam3_cur * loss3
            if do_prof:
                ev2.record()

            total_loss.backward()
            if do_prof:
                ev3.record()

            # Overlap zero-copy `mtp_flat_buf` async `all_reduce` under `opt.step()`!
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
            if args.swa_enable and do_swa_snap and lr_cur > 0.0 and t_frac_cur >= float(args.swa_start):
                opt.swa_update()
            if args.pema_enable and do_pema_snap and lr_cur > 0.0 and t_frac_cur >= float(args.pema_start):
                opt.pema_update(t_frac_cur, gamma=float(args.pema_gamma), reorigin=bool(args.pema_reorigin))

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

        # Launch per-rank collective-free `ExtraDSIRPool` BEFORE unclocked GPU warmup so boot + EOF Gumbel
        # reservoir build overlaps 100% under `torch.compile` warmup (`0.0s` clock cost!)
        if args.use_extra_dsir and dsir_plan.get("enabled", False):
            extra_pool = DSIR.ExtraDSIRPool(
                dsir_plan, ctok, tagger, T_final, rank=rank, world=world, seed=int(args.seed),
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                max_bins=int(args.extra_max_bins_rank),
                boot_docs=int(args.extra_boot_docs),
                reservoir_docs=int(args.extra_max_docs_rank),
            )
            extra_pool.update_repo_sets(holdout_repos_l, train_res1_repos_l, train_all_repos_l)
            extra_pool.start()

        # 7. Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes
        # Keep `init_sd` on CPU (`RECENT_FAILURES.md` Cause N1: frees ~1.4 GiB HBM during torch.compile warmup!)
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        if device.type == "cuda":
            total_hbm_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)
        else:
            total_hbm_gb = 0.0
        s3_oom_dropped = False
        for s_i, (T_s, B_s, _) in enumerate(list(stages)):
            if device.type != "cuda" and s_i > 0:
                break
            n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
            warm_tf = 0.05 if s_i < 2 else 0.80
            warm_loader = StageLoader(
                toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            )
            is_s3_dbl_stage = (s_i == 2 and len(stages) == 3 and B_s > B_final)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            stage_oom = 0
            try:
                for _ in range(n_warm):
                    b_warm = warm_loader.next(device)
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    res_gb = torch.cuda.max_memory_reserved(device) / (1024.0 ** 3)
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                    if rank == 0:
                        print(
                            f"[warmup S{s_i+1}] T={T_s} B={B_s} peak_alloc={peak_gb:.2f}GiB reserved={res_gb:.2f}GiB/{total_hbm_gb:.1f}GiB",
                            flush=True,
                        )
                    if is_s3_dbl_stage and res_gb > (total_hbm_gb - 3.0):
                        stage_oom = 1
            except torch.cuda.OutOfMemoryError:
                if not is_s3_dbl_stage and not bool(model.c.get("checkpoint_loop", False)):
                    opt.zero_grads()
                    torch.cuda.empty_cache()
                    model.c["checkpoint_loop"] = True
                    model.c["unckpt_max_toks"] = 0
                    args.checkpoint_loop = 1
                    if rank == 0:
                        print("[warn] unckpt warmup OOM; enabling split_block selective checkpointing", flush=True)
                    b_warm = warm_loader.next(device)
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                elif not is_s3_dbl_stage:
                    warm_loader.stop()
                    raise
                else:
                    traceback.print_exc(file=sys.stderr)
                    stage_oom = 1
            except Exception as _w_exc:
                if s_i == 0 and args.compile and "Compiler" in repr(_w_exc):
                    if rank == 0:
                        print(f"[warn] Inductor failed in warmup ({_w_exc}); falling back to eager+Triton", flush=True)
                    M._SLIDE_PRE = M._sliding_attn_pre
                    M._FULL_PRE = M._full_attn_pre
                    M._ATTN_POST = M._attn_out_and_sconv
                    M._MLP_POST = M._mlp_and_sconv
                    M._MSG_GATE = M._msg_gate_fn
                    M._HYDRA_MEM = M._hydra_mem_fn
                    M._SMEAR = M._smear_fn
                    OZ._muon_shard_c_row = OZ._muon_shard_step_row
                    OZ._muon_shard_c_col = OZ._muon_shard_step_col
                    OZ._adamh_sh1_c = OZ._adamh_sharded_part1
                    OZ._adamh_sh2_c = OZ._adamh_sharded_part2
                    args.compile = 0
                    b_warm = warm_loader.next(device)
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                else:
                    warm_loader.stop()
                    raise
            finally:
                warm_loader.stop()
            if is_s3_dbl_stage:
                if use_ddp:
                    oom_t = torch.tensor([stage_oom], dtype=torch.int32, device=device)
                    dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                    stage_oom = int(oom_t.item())
                if stage_oom:
                    opt.zero_grads()
                    torch.cuda.empty_cache()
                    s3_dbl = False
                    s3_oom_dropped = True
                    stages = [stages[0], (stages[1][0], stages[1][1], 2.0)]
                    if rank == 0:
                        print(f"[warn] S3 2x batch tight/OOM; falling back to 2-stage schedule {stages}", flush=True)

        model.load_state_dict(init_sd)
        del init_sd
        if use_mtp and init_mtp_sd is not None:
            mtp_mod.load_state_dict(init_mtp_sd)
            del init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.swa_free()
        opt.swa_count = 0
        opt.zero_grads()

        # Harvest completed background `AsyncMetadataScanner` right after unclocked compile warmup (`0.0s` clock cost!)
        if meta_pending and not smoke_small:
            if rank == 0:
                try:
                    raw_m0, meta_s0, meta_err0 = meta_scanner.try_join(max_wait_s=2.5, force_kill=False)
                    if raw_m0 is not None:
                        act_m0 = _slice_raw_meta(raw_m0)
                        fit0, val0, excl0 = split_and_guard_holdout_docs(
                            offs, act_m0, prompt_hashes, k_aux_fit, k_val_eval,
                            args.seed, args.seq_len, prev_fit=aux_fit_docs, prev_val=val_eval_docs,
                        )
                        p_inc0, repo_ids0, sel_stats0 = compute_selection_plan(
                            offs, act_m0, prompt_hashes, excl0,
                            T=args.seq_len,
                            one_win_per_sess=eff_one_win,
                            tier_a_frac=eff_tier_a,
                            repo_alpha=args.repo_alpha,
                            res0_rel=args.res0_rel,
                            dup_rel=args.dup_rel,
                            fix_mean_q=bool(args.fix_mean_q),
                        )
                        hold0, res1_0, all0 = _extract_repo_sets(act_m0, excl0)
                        sel_stats0["r_pass_full"] = round(r_pass_full, 3)
                        sel_stats0["eff_one_win"] = bool(eff_one_win)
                        sel_stats0["meta_pre_s1_synced"] = True
                        sel_stats0["n_aux_fit"] = len(fit0)
                        sel_stats0["n_val_eval"] = len(val0)
                        pre_pkg = (
                            "swapped", fit0, val0, sorted(excl0), p_inc0, repo_ids0, sel_stats0,
                            round(meta_s0, 2), meta_err0, hold0, res1_0, all0,
                        )
                    else:
                        pre_pkg = (
                            "running" if meta_err0 == "running" else "failed",
                            None, None, None, None, None, None, round(meta_s0, 2), meta_err0,
                            None, None, None,
                        )
                except Exception as _e_pre:
                    traceback.print_exc(file=sys.stderr)
                    pre_pkg = ("failed", None, None, None, None, None, None, 0.0, f"exc:{_e_pre}", None, None, None)
            else:
                pre_pkg = None
            if use_ddp:
                pre_list = [pre_pkg]
                dist.broadcast_object_list(pre_list, src=0)
                pre_pkg = pre_list[0]
            if pre_pkg[0] == "swapped":
                meta_pending = False
                (
                    _, aux_fit_docs, val_eval_docs, excl0_l, p_inc, repo_ids, sel_stats,
                    meta_s, meta_err, holdout_repos_l, train_res1_repos_l, train_all_repos_l,
                ) = pre_pkg
                train_excl_set = set(excl0_l)
                seen_eval_docs = pick_seen_eval_docs(
                    offs, p_inc, train_excl_set, k_seen_eval, args.seed, args.seq_len
                )
                resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                epoch_cache.clear()
                if extra_pool is not None:
                    extra_pool.update_repo_sets(holdout_repos_l, train_res1_repos_l, train_all_repos_l)
                if use_disp_clamp:
                    g_disp, disp_stats = DSIR.compute_repo_disp_gate(
                        toks, offs, repo_ids, train_excl_set, ctok.vocab_size,
                        rank=rank, world=world, device=device, use_ddp=use_ddp,
                        d0=float(args.disp_d0), kappa=float(args.disp_kappa),
                    )
                    disp_stats["enabled"] = True
                    disp_stats["mode"] = str(args.disp_mode)
                    model.disp_gate = g_disp
                if use_head_prior:
                    hp, head_prior_stats = DSIR.compute_head_marginal_bias(
                        toks, cats_mmap, offs, train_excl_set, ctok.vocab_size,
                        ctok.bos_id, ctok.eos_id,
                        rank=rank, world=world, device=device, use_ddp=use_ddp,
                        args_only=bool(args.head_prior_args_only),
                        mpt=float(args.head_prior_mpt),
                    )
                    model.head_prior = hp
            elif pre_pkg[0] == "failed":
                meta_pending = False
                meta_s, meta_err = pre_pkg[7], pre_pkg[8]

        if (T_final, 0) not in epoch_cache:
            epoch_cache[(T_final, 0)] = pack_fn(T_final, 0)
        primary_eff_toks = max(float(T_final * B_final), float(len(epoch_cache[(T_final, 0)][0]) * T_final))

        def _build_extra_sched(est_toks_total: float):
            if extra_pool is None or not extra_pool.enabled:
                return {"active": False, "r_pass_raw": round(est_toks_total / primary_eff_toks, 3), "p_plateau": 0.0}
            return DSIR.compute_extra_schedule(
                primary_eff_toks=primary_eff_toks,
                est_budget_toks=est_toks_total,
                max_p_extra=float(args.extra_p_max),
                min_prim_passes=float(args.extra_r_trigger),
                slope_passes=float(args.extra_r_tau),
                start_frac=float(args.extra_start_frac),
                ramp_end=float(args.extra_ramp_end),
                anneal_start=float(args.extra_anneal_start),
                anneal_end=float(args.extra_anneal_end),
            )

        if args.max_steps > 0:
            est_init_toks = float(args.max_steps) * float(sum(t_s * b_s for (t_s, b_s, _) in stages)) / float(len(stages))
        elif args.target_train_wall > 0.0:
            est_init_toks = est_mp_toks
        else:
            est_init_toks = primary_eff_toks
        extra_sched = _build_extra_sched(est_init_toks)
        p_extra_box = [DSIR.eval_p_extra(extra_sched, 0.0)]

        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac = stages[0]
        base_bt = float(max(1, cur_T * cur_B))
        cur_batch_mult = 1.0
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            extra_pool=extra_pool, p_extra_box=p_extra_box,
        )
        first_batch = loader.next(device)

        if rank == 0:
            try:
                pcounts = model.param_counts()
                n_params = pcounts["total_params"]
                n_phys_ne = pcounts["non_embed_params"]
                n_log_ne = pcounts["logical_non_embed_activations"]
                n_mtp_p = sum(p.numel() for p in mtp_params)
                admitted_subs = [(s["subset"], s["d_score"], s["affinity"]) for s in dsir_plan.get("admitted", [])]
                print(
                    f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                    f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                    f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                    f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size}(sys_macros={len(ctok.system_bodies)}) conj={conj_stats} "
                    f"disp={disp_stats} dsir_admitted={admitted_subs}(probe={dsir_plan.get('probe_s', 0.0)}s,reason={dsir_plan.get('reason')}) "
                    f"params={n_params/1e6:.2f}M(phys_ne={n_phys_ne/1e6:.1f}M,log_ne={n_log_ne/1e6:.1f}M,+mtp={n_mtp_p/1e6:.2f}M) "
                    f"s3_dbl={s3_dbl}(dropped={s3_oom_dropped},visits={n_logical_visits},ckpt_loop={bool(args.checkpoint_loop)}) "
                    f"triton_trunk={M._HAS_TRITON} "
                    f"smem_ce={smem_ok}(chunk={ce_chunk_eff},fp32_mm={ce_ws.use_mm_fp32_out},addmm={ce_ws.use_addmm_fp32_out}) "
                    f"probe9={[int(x) for x in probe_counts.tolist()]} "
                    f"stages={[(t, b, e) for (t, b, e) in stages]} sel={sel_stats}",
                    flush=True,
                )
            except Exception as _setup_log_e:
                print(f"[warn] setup log failed: {_setup_log_e}", flush=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        if args.target_train_wall > 0.0:
            try:
                wall_so_far = time.perf_counter() - t_wall0
            except Exception:
                wall_so_far = 30.0
            tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(tw_t, src=0)
            wall_so_far = float(tw_t.item())
            min_bud = 3.0 if float(args.target_train_wall) < 60.0 else 30.0
            budget_s = min(raw_budget_s, max(min_bud, float(args.target_train_wall) - wall_so_far - (0.5 if min_bud < 10.0 else 7.5)))
        else:
            budget_s = raw_budget_s
        milestone_steps = {int(x.strip()) for x in args.eval_milestones.split(",") if x.strip()}
        if smoke_small and args.max_steps > 0:
            milestone_steps = {max(1, int(args.max_steps) // 2)}
        if float(args.target_train_wall) > 0.0 and float(args.target_train_wall) < 60.0:
            post_cal_reserve_s = 1.0
            min_step_bud = 1.5
        else:
            post_cal_reserve_s = (
                (56.0 if args.use_id_inv_tau else 38.0)
                if (args.swa_enable or args.pema_enable or args.use_id_inv_tau)
                else 1.0
            )
            min_step_bud = 10.0
        step_budget_s = max(min_step_bud, budget_s - post_cal_reserve_s) if math.isfinite(budget_s) else budget_s
        if args.max_steps == 0 and math.isfinite(step_budget_s):
            extra_sched = _build_extra_sched(step_budget_s * est_tok_rate)
            p_extra_box[0] = DSIR.eval_p_extra(extra_sched, 0.0)
        if extra_pool is not None and not extra_sched.get("active", False):
            p_extra_box[0] = 0.0
            extra_pool.stop()
        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"train_budget={budget_s:.1f}s step_budget={step_budget_s:.1f}s "
                f"milestones={sorted(milestone_steps)} val_docs={len(val_eval_docs)} seen_docs={len(seen_eval_docs)} "
                f"prim_eff_toks={primary_eff_toks/1e6:.1f}M extra_sched={extra_sched} "
                f"extra_ready_bins={extra_pool.ready_bins() if extra_pool is not None else 0}",
                flush=True,
            )

        # 8. Clocked Speedrun Training Loop + Seen/Unseen Memorization-Gap Milestones + Frobenius Sphere-SWA
        step = 0
        stage_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        stage_log = []
        milestone_log = []
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
        elapsed_s = 0.0
        avg_dt = 0.08
        last_sync_step = 0
        last_sync_tot = 0.0
        finalized_in_clock = False
        selected_tau = 1.0
        dyn_cfg = {"enabled": False, "lr_head": 0.0}
        swa_info = {
            "enabled": bool(args.swa_enable or args.pema_enable),
            "selected_mode": "final",
            "selected_alpha": 0.0,
            "selected_tau": 1.0,
            "swa_snapshots": 0,
            "pema_snapshots": 0,
        }
        total_extra_bins_r0 = 0
        extra_pool_stopped = (extra_pool is None) or (not extra_sched.get("active", False))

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
                est_tot = elapsed_s + avg_dt
            else:
                est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / max(1.0, step_budget_s))

            p_ex_cur = DSIR.eval_p_extra(extra_sched, t_frac_sched)
            p_extra_box[0] = p_ex_cur
            if (not extra_pool_stopped) and t_frac_sched >= float(args.extra_anneal_end):
                p_extra_box[0] = 0.0
                if extra_pool is not None:
                    extra_pool.stop()
                extra_pool_stopped = True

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

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
            do_swa_snap = bool(args.swa_enable) and (
                (step % max(1, int(args.swa_every)) == 0)
                or (args.max_steps > 0 and step >= args.max_steps - 1)
            )
            do_pema_snap = bool(args.pema_enable) and (
                (step % max(1, int(args.pema_every)) == 0)
                or (args.max_steps > 0 and step >= args.max_steps - 1)
            )
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
                do_swa_snap=do_swa_snap, do_pema_snap=do_pema_snap,
            )

            should_finalize_now = (not finalized_in_clock) and (
                (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )
            if (step in milestone_steps) and (not should_finalize_now) and (len(val_eval_docs) > 0 or len(seen_eval_docs) > 0):
                t_ms0 = time.perf_counter()
                seen_bpb, seen_b = eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world,
                    head_weight=opt.head_act,
                )
                unseen_bpb, unseen_b, unseen_syn, unseen_cpy = eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world,
                    head_weight=opt.head_act,
                    return_detail=True,
                )
                ms_rec = {
                    "tag": f"step_{step}",
                    "step": int(step),
                    "tokens": int(total_tokens),
                    "seen_train_bpb": round(seen_bpb, 6),
                    "unseen_val_bpb": round(unseen_bpb, 6),
                    "unseen_syn_bpb": round(unseen_syn, 6),
                    "unseen_cpy_bpb": round(unseen_cpy, 6),
                    "mem_gap_bpb": round(unseen_bpb - seen_bpb, 6),
                    "seen_bytes": int(seen_b),
                    "unseen_bytes": int(unseen_b),
                    "eval_s": round(time.perf_counter() - t_ms0, 2),
                }
                milestone_log.append(ms_rec)
                if rank == 0:
                    print(f"[milestone] {ms_rec}", flush=True)

            if should_finalize_now:
                model.eval()
                if args.swa_enable and opt.swa_count == 0 and lr_cur > 0.0:
                    opt.swa_update()
                if args.pema_enable and opt.pema_count == 0 and lr_cur > 0.0:
                    opt.pema_update(
                        max(1e-3, t_frac_sched),
                        gamma=float(args.pema_gamma),
                        reorigin=bool(args.pema_reorigin),
                    )
                opt.sync_fp32_to_model()
                t_swa0 = time.perf_counter()
                tau_grid = [round(0.88 + 0.02 * k, 4) for k in range(21)] if args.temp_cal else None
                t1_idx = tau_grid.index(1.0) if tau_grid is not None else -1
                if tau_grid is not None:
                    bpb_live, val_b, syn_live, cpy_live, best_doc_tau, best_doc_b = eval_docs_tool_args_bpb(
                        model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world,
                        return_detail=True, taus=tau_grid,
                    )
                else:
                    bpb_live, val_b, syn_live, cpy_live = eval_docs_tool_args_bpb(
                        model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, return_detail=True
                    )
                    best_doc_tau = best_doc_b = None
                cand_scores = {"final": round(bpb_live, 6)}
                best_mode = "final"
                best_alpha = 0.0
                best_bpb = bpb_live
                best_syn = syn_live
                best_cpy = cpy_live
                if len(val_eval_docs) > 0 and val_b > 0 and (
                    (args.swa_enable and opt.swa_count >= 1) or (args.pema_enable and opt.pema_count >= 1)
                ):
                    live_bak = None
                    alphas_try = (1.0,) if smoke_small else (0.5, 0.75, 1.0)
                    cand_specs = []
                    if args.swa_enable and opt.swa_count >= 1:
                        for a_try in alphas_try:
                            cand_specs.append(("swa", float(a_try), f"sph_swa_{a_try}"))
                    if args.pema_enable and opt.pema_count >= 1:
                        for a_try in alphas_try:
                            cand_specs.append(("pema", float(a_try), f"sph_pema_{a_try}"))
                    for c_mode, a_try, c_tag in cand_specs:
                        live_bak = opt.sync_avg_to_model(mode=c_mode, alpha=a_try, live_adam_backup=live_bak)
                        if tau_grid is not None:
                            bpb_a, _, syn_a, cpy_a, doc_tau_a, doc_b_a = eval_docs_tool_args_bpb(
                                model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world,
                                return_detail=True, taus=tau_grid,
                            )
                        else:
                            bpb_a, _, syn_a, cpy_a = eval_docs_tool_args_bpb(
                                model, ctok, toks, cats_mmap, offs, val_eval_docs, rank, world, return_detail=True
                            )
                            doc_tau_a = doc_b_a = None
                        cand_scores[c_tag] = round(bpb_a, 6)
                        if bpb_a < best_bpb - 1e-5:
                            best_bpb = bpb_a
                            best_syn = syn_a
                            best_cpy = cpy_a
                            best_mode = c_mode
                            best_alpha = float(a_try)
                            best_doc_tau = doc_tau_a
                            best_doc_b = doc_b_a
                    if best_mode in ("swa", "pema") and best_alpha > 0.0:
                        opt.sync_avg_to_model(mode=best_mode, alpha=best_alpha, live_adam_backup=live_bak)
                    else:
                        opt.restore_live_model(live_bak)
                    del live_bak

                tau_cal_gain = 0.0
                if (
                    tau_grid is not None
                    and best_doc_tau is not None
                    and best_doc_b is not None
                    and len(best_doc_b) >= 4
                    and t1_idx >= 0
                ):
                    ln2_c = math.log(2.0)
                    tot_b_c = float(best_doc_b.sum())
                    ev_b_c = float(best_doc_b[0::2].sum())
                    od_b_c = float(best_doc_b[1::2].sum())
                    if tot_b_c > 0.0 and ev_b_c > 0.0 and od_b_c > 0.0:
                        full_t = (best_doc_tau.sum(axis=0) / ln2_c) / tot_b_c
                        even_t = (best_doc_tau[0::2].sum(axis=0) / ln2_c) / ev_b_c
                        odd_t = (best_doc_tau[1::2].sum(axis=0) / ln2_c) / od_b_c
                        best_ti = int(np.argmin(full_t))
                        g_full = float(full_t[t1_idx] - full_t[best_ti])
                        g_even = float(even_t[t1_idx] - even_t[best_ti])
                        g_odd = float(odd_t[t1_idx] - odd_t[best_ti])
                        if g_full >= 2e-4 and g_even >= 1e-4 and g_odd >= 1e-4:
                            selected_tau = float(tau_grid[best_ti])
                            tau_cal_gain = g_full
                            best_bpb = float(full_t[best_ti])

                swa_snaps = int(opt.swa_count)
                pema_snaps = int(opt.pema_count)
                opt.swa_free()

                id_tau_info = {"enabled": False, "accepted": False}
                if args.use_id_inv_tau:
                    s_vec, id_tau_info = fit_and_select_post_id_inv_tau(
                        model, ctok, toks, cats_mmap, offs,
                        aux_fit_docs, val_eval_docs, rank, world,
                        base_tau=float(selected_tau),
                        repo_ids=repo_ids,
                        rcap=float(args.id_tau_rcap),
                        smoke_small=bool(smoke_small),
                        force_accept=bool(smoke_small and args.id_tau_force_smoke),
                    )
                    if s_vec is not None:
                        model.register_buffer(
                            "id_inv_tau",
                            s_vec.to(device=device, dtype=torch.float32).contiguous(),
                            persistent=True,
                        )
                        model.id_inv_tau_mode = "post_logit"
                        model.c["use_id_inv_tau"] = True
                        model.c["id_inv_tau_mode"] = "post_logit"
                        mcfg["use_id_inv_tau"] = True
                        mcfg["id_inv_tau_mode"] = "post_logit"
                        selected_tau = 1.0
                        best_bpb = float(id_tau_info["best_val_bpb"])
                        cand_scores["post_id_inv_tau"] = round(best_bpb, 6)

                seen_fin, seen_b_fin = eval_docs_tool_args_bpb(
                    model, ctok, toks, cats_mmap, offs, seen_eval_docs, rank, world
                )
                fin_rec = {
                    "tag": "final_post_swa",
                    "step": int(step),
                    "tokens": int(total_tokens),
                    "seen_train_bpb": round(seen_fin, 6),
                    "unseen_val_bpb": round(best_bpb, 6),
                    "unseen_syn_bpb": round(best_syn, 6),
                    "unseen_cpy_bpb": round(best_cpy, 6),
                    "mem_gap_bpb": round(best_bpb - seen_fin, 6),
                    "seen_bytes": int(seen_b_fin),
                    "unseen_bytes": int(val_b),
                    "selected_mode": best_mode,
                    "selected_alpha": best_alpha,
                    "selected_tau": selected_tau,
                    "id_inv_tau_accepted": bool(id_tau_info.get("accepted", False)),
                }
                milestone_log.append(fin_rec)
                swa_info = {
                    "enabled": bool(args.swa_enable or args.pema_enable or args.use_id_inv_tau),
                    "swa_snapshots": swa_snaps,
                    "pema_snapshots": pema_snaps,
                    "selected_mode": best_mode,
                    "selected_alpha": best_alpha,
                    "selected_tau": selected_tau,
                    "tau_cal_gain_bpb": round(tau_cal_gain, 6),
                    "id_inv_tau": id_tau_info,
                    "live_bpb": round(bpb_live, 6),
                    "selected_bpb": round(best_bpb, 6),
                    "delta_bpb": round(best_bpb - bpb_live, 6),
                    "candidates": cand_scores,
                    "val_bytes": int(val_b),
                    "eval_s": round(time.perf_counter() - t_swa0, 2),
                }
                if rank == 0:
                    print(f"[swa_select] {swa_info}", flush=True)
                    print(f"[milestone] {fin_rec}", flush=True)
                finalized_in_clock = True

            go = clock.stop()

            near_boundary = (
                step <= 4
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
                        traceback.print_exc(file=sys.stderr)
                        ctrl_t[0] = float(elapsed_s + avg_dt)
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t.item())
                if step > last_sync_step and not should_finalize_now:
                    avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                elapsed_s = new_tot
                if step == 24 and args.max_steps == 0 and math.isfinite(step_budget_s) and elapsed_s > 0.2:
                    meas_tok_s = float(total_tokens) / max(0.2, elapsed_s)
                    extra_sched = _build_extra_sched(step_budget_s * meas_tok_s * 0.96)
                    p_extra_box[0] = DSIR.eval_p_extra(extra_sched, t_frac_sched)
                    if not extra_sched.get("active", False) and not extra_pool_stopped:
                        p_extra_box[0] = 0.0
                        if extra_pool is not None:
                            extra_pool.stop()
                        extra_pool_stopped = True
            else:
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

            if rank == 0 and (step == 1 or step % args.log_every == 0 or finalized_in_clock or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = clock.total()
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} p_ex={p_ex_cur:.2f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                    flush=True,
                )

            stop_wall = (args.max_steps == 0 and elapsed_s >= budget_s)
            if finalized_in_clock or not go or stop_wall or (args.max_steps > 0 and step >= args.max_steps):
                total_extra_bins_r0 += int(loader.extra_bins_delivered)
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stage_log.append({
                    "stage": cur_stage_idx + 1,
                    "T": cur_T,
                    "B": cur_B,
                    "steps": stage_steps,
                    "end_s": round(elapsed_s, 2),
                    "step_s": round(stg_dt / max(1, stage_steps), 5),
                    "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                    "extra_bins_r0": int(loader.extra_bins_delivered),
                })
                break

            t_frac_next = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, step_budget_s))
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if args.max_steps == 0 and not near_boundary:
                    if rank == 0:
                        try:
                            ctrl_t[0] = float(clock.total())
                        except Exception:
                            traceback.print_exc(file=sys.stderr)
                            ctrl_t[0] = float(elapsed_s)
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t.item())
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = elapsed_s / max(1.0, step_budget_s)
                if t_frac_next >= cur_end_frac:
                    ep_next, frac_next = loader.cursor_state(stage_steps)
                    total_extra_bins_r0 += int(loader.extra_bins_delivered)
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
                        "extra_bins_r0": int(loader.extra_bins_delivered),
                    })
                    loader.stop()

                    # Hot-swap completed background `AsyncMetadataScanner` plan at stage boundary (`~2ms`)!
                    if meta_pending:
                        if rank == 0:
                            try:
                                raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=0.25, force_kill=False)
                                still_running = (meta_err2 == "running")
                                if raw_m2 is not None:
                                    act_m2 = _slice_raw_meta(raw_m2)
                                    fit2, val2, excl2 = split_and_guard_holdout_docs(
                                        offs, act_m2, prompt_hashes, k_aux_fit, k_val_eval,
                                        args.seed, args.seq_len, prev_fit=aux_fit_docs, prev_val=val_eval_docs,
                                    )
                                    p_inc2, repo_ids2, sel_stats2 = compute_selection_plan(
                                        offs, act_m2, prompt_hashes, excl2,
                                        T=args.seq_len,
                                        one_win_per_sess=eff_one_win,
                                        tier_a_frac=eff_tier_a,
                                        repo_alpha=args.repo_alpha,
                                        res0_rel=args.res0_rel,
                                        dup_rel=args.dup_rel,
                                        fix_mean_q=bool(args.fix_mean_q),
                                    )
                                    hold2, res1_2, all2 = _extract_repo_sets(act_m2, excl2)
                                    sel_stats2["r_pass_full"] = round(r_pass_full, 3)
                                    sel_stats2["eff_one_win"] = bool(eff_one_win)
                                    sel_stats2["meta_hotswapped"] = True
                                    sel_stats2["n_aux_fit"] = len(fit2)
                                    sel_stats2["n_val_eval"] = len(val2)
                                    hs_pkg = (
                                        "swapped", fit2, val2, sorted(excl2), p_inc2, repo_ids2, sel_stats2,
                                        round(meta_s2, 2), meta_err2, hold2, res1_2, all2,
                                    )
                                elif still_running:
                                    hs_pkg = ("running", None, None, None, None, None, None, round(meta_s2, 2), meta_err2, None, None, None)
                                else:
                                    hs_pkg = ("failed", None, None, None, None, None, None, round(meta_s2, 2), meta_err2, None, None, None)
                            except Exception as _e_hs:
                                traceback.print_exc(file=sys.stderr)
                                hs_pkg = ("failed", None, None, None, None, None, None, 0.0, f"exc:{_e_hs}", None, None, None)
                        else:
                            hs_pkg = None
                        if use_ddp:
                            hs_list = [hs_pkg]
                            dist.broadcast_object_list(hs_list, src=0)
                            hs_pkg = hs_list[0]
                        if hs_pkg[0] == "swapped":
                            meta_pending = False
                            (
                                _, aux_fit_docs, val_eval_docs, excl2_l, p_inc, repo_ids, sel_stats,
                                meta_s, meta_err, holdout_repos_l, train_res1_repos_l, train_all_repos_l,
                            ) = hs_pkg
                            train_excl_set = set(excl2_l)
                            seen_eval_docs = pick_seen_eval_docs(
                                offs, p_inc, train_excl_set, k_seen_eval, args.seed, args.seq_len
                            )
                            resampler_box[0] = GoldenEpochResampler(p_inc, repo_ids, train_excl_set, seed=args.seed + 777)
                            epoch_cache.clear()
                            if extra_pool is not None:
                                extra_pool.update_repo_sets(holdout_repos_l, train_res1_repos_l, train_all_repos_l)
                            if rank == 0:
                                print(
                                    f"[meta_hotswap] meta_s={meta_s:.1f}s err={meta_err} sel={sel_stats}",
                                    flush=True,
                                )
                        elif hs_pkg[0] == "failed":
                            meta_pending = False
                            meta_s, meta_err = hs_pkg[7], hs_pkg[8]
                            if rank == 0:
                                print(f"[meta_hotswap] kept_intrinsic meta_s={meta_s:.1f}s err={meta_err}", flush=True)

                    cur_stage_idx += 1
                    cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                        orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                        extra_pool=extra_pool, p_extra_box=p_extra_box,
                    )
                    if rank == 0:
                        print(
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                            f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                            flush=True,
                        )

        loader.stop()
        loader = None
        if extra_pool is not None:
            extra_pool.stop()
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
            opt.sync_fp32_to_model()
            opt.swa_free()

        # Bit-exact compile-away fold of DualSurface (`InSurface` + `SurfHead`) + `BurstClamp-Affine` (`effective_bias`)
        # into standard Inkling2Mini weights (`0.000s` eval cost, `stateless_check = 0.0`!)
        if model.surface_rows is not None and model.surface_rows.numel() > 0:
            LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
            model.surface_rows = None
        if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
            LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
            model.head_surface_rows = None
        if model.lm_head.bias is not None and (
            (model.disp_gate is not None and model.disp_gate.numel() > 0)
            or (model.head_prior is not None and model.head_prior.numel() > 0)
        ):
            with torch.no_grad():
                model.lm_head.bias.data.copy_(model.effective_bias().detach())
            model.disp_gate = None
            model.head_prior = None
        if abs(selected_tau - 1.0) > 1e-6:
            inv_tau = 1.0 / float(selected_tau)
            with torch.no_grad():
                model.lm_head.weight.data.mul_(inv_tau)
                if model.lm_head.bias is not None:
                    model.lm_head.bias.data.mul_(inv_tau)

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            mean_step_s = t_train_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, t_train_done)
            extra_stats_out = dict(extra_pool.stats) if extra_pool is not None else {"enabled": False}
            extra_stats_out["total_extra_bins_r0"] = int(total_extra_bins_r0)
            cfg_out = {
                "model": mcfg,
                "tokenizer_path": tok_src_path,
                "dyn_eval": dyn_cfg,
                "group_b_controls": {
                    "use_in_surface": bool(args.use_in_surface),
                    "use_surf_head": bool(args.use_surf_head),
                    "use_head_bias": bool(args.use_head_bias),
                    "use_head_prior": bool(args.use_head_prior),
                    "head_prior_stats": head_prior_stats,
                    "hydra_source0": bool(args.hydra_source0),
                    "pack_proj": bool(args.pack_proj),
                    "head_bias_wd": float(args.head_bias_wd),
                    "head_bias_lr_scale": float(args.head_bias_lr_scale),
                    "disp_mode": str(args.disp_mode),
                    "disp_d0": float(args.disp_d0),
                    "disp_kappa": float(args.disp_kappa),
                    "use_extra_dsir": bool(args.use_extra_dsir),
                    "head_row_eq": float(args.head_row_eq),
                    "wd_emb": float(args.wd_emb),
                    "head_dropout": float(args.head_dropout),
                    "sys_macro_enable": bool(args.sys_macro_enable),
                    "n_sys_macros": int(len(ctok.system_bodies)),
                    "stage3_double_batch": bool(s3_dbl),
                    "fix_mean_q": bool(args.fix_mean_q),
                    "sub10_sha1": bool(args.sub10_sha1),
                    "ctx_only_conj": bool(args.ctx_only_conj),
                    "conj_end": float(args.conj_end),
                    "unbiased_mtp": bool(args.unbiased_mtp),
                    "swa_start": float(args.swa_start),
                    "swa_every": int(args.swa_every),
                    "pema_enable": bool(args.pema_enable),
                    "pema_start": float(args.pema_start),
                    "pema_every": int(args.pema_every),
                    "pema_gamma": float(args.pema_gamma),
                    "pema_reorigin": bool(args.pema_reorigin),
                    "ar_reset_boundary": bool(args.ar_reset_boundary),
                    "wsd_decay": float(args.wsd_decay),
                    "use_id_inv_tau": bool(args.use_id_inv_tau),
                    "aux_fit_docs": int(args.aux_fit_docs),
                    "temp_cal": bool(args.temp_cal),
                    "selected_tau": float(selected_tau),
                },
                "train_summary": {
                    "steps": step,
                    "total_tokens": int(total_tokens),
                    "clock_s": round(t_train_done, 3),
                    "mean_step_s": round(mean_step_s, 5),
                    "tokens_per_s": int(round(overall_tok_s)),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "stages": stage_log,
                    "milestones": milestone_log,
                    "smem_ce": bool(smem_ok),
                    "ce_chunk": int(ce_chunk_eff),
                    "triton_trunk": bool(M._HAS_TRITON),
                    "param_counts": model.param_counts(),
                    "logical_visits": int(n_logical_visits),
                    "checkpoint_loop": bool(args.checkpoint_loop),
                    "conj_stats": conj_stats,
                    "disp_stats": disp_stats,
                    "dsir_plan": {
                        "enabled": bool(dsir_plan.get("enabled", False)),
                        "reason": dsir_plan.get("reason"),
                        "probe_s": dsir_plan.get("probe_s", 0.0),
                        "admitted": [
                            {"subset": s["subset"], "d_score": s["d_score"], "hard_js": s["hard_js"], "soft_js": s["soft_js"], "affinity": s["affinity"]}
                            for s in dsir_plan.get("admitted", [])
                        ],
                    },
                    "extra_sched": extra_sched,
                    "extra_pool_r0": extra_stats_out,
                    "selection": sel_stats,
                    "swa": swa_info,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] steps={step} toks={total_tokens/1e9:.3f}B clock={t_train_done:.2f}s "
                f"mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M wall={time.perf_counter()-t_wall0:.1f}s "
                f"extra_r0={extra_stats_out} swa={swa_info} milestones={milestone_log}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if extra_pool is not None:
            extra_pool.stop()
        if meta_scanner is not None:
            meta_scanner.close()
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
