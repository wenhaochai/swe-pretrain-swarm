"""Gen-10 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Inter-Layer Fused IsoCTW U-GAU
+ `IsoHomoCopyTikTok` + 396-CTA Branchless BF16 SMEM `HomoConj-CE` + Sync-Free `TF-MTP-{2,3}`
+ Zero-Padding 2-Bucket ZeRO-1 `ShardedSplitMuonH` + Horizon-b2 SDE Critical-Batch
+ Strictly In-Clock Unified Bijective-Conjugate / Cache-Tilted 3TS Krause-RMS DynEval (`nanotb-16/exp10`).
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
import traceback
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
import ensemble_calib as EC
import extra_data as ED
import layout as LY
import model as M
import optim_zero1 as OZ
import train_member as TM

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
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,8192,2048,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=2048)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--unet_skips", type=int, default=1)
    ap.add_argument("--global_shift_nope", type=int, default=1)
    ap.add_argument("--diag_beta_low", type=float, default=0.05)
    ap.add_argument("--diag_beta_high", type=float, default=0.80)
    ap.add_argument("--use_ctw_isocopy", type=int, default=1)
    ap.add_argument("--use_holo", type=int, default=1)
    ap.add_argument("--use_lexmix_v", type=int, default=1)
    ap.add_argument("--use_ssmax", type=int, default=0)
    ap.add_argument("--use_ptr_sink", type=int, default=0)
    ap.add_argument("--use_recency", type=int, default=1)
    ap.add_argument("--use_lexsym_init", type=int, default=1)
    ap.add_argument("--s_iso_init", type=float, default=0.25)
    ap.add_argument("--ctw0_diag_init", type=float, default=0.5)
    ap.add_argument("--ctw0_bias_init", type=float, default=-2.0)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)
    # 3-Stage Native-32K Critical-Batch + SDE Step/Beta2 Scaling + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.15)
    ap.add_argument("--stage2_end", type=float, default=0.55)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Group-B Two-Phase Target-Matched Stratified Diversity-to-Resolved Curriculum + Anti-Repetition Windowing
    ap.add_argument("--two_phase_data", type=int, default=1)
    ap.add_argument("--p1_tier_a_frac", type=float, default=0.95)
    ap.add_argument("--p1_repo_alpha", type=float, default=0.25)
    ap.add_argument("--p1_res0_rel", type=float, default=0.80)
    ap.add_argument("--p1_res1_dup_rel", type=float, default=0.90)
    ap.add_argument("--p1_dup_rel", type=float, default=0.35)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=0)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.68)
    ap.add_argument("--repo_alpha", type=float, default=0.35)
    ap.add_argument("--res0_rel", type=float, default=0.22)
    ap.add_argument("--res1_dup_rel", type=float, default=0.85)
    ap.add_argument("--dup_rel", type=float, default=0.20)
    ap.add_argument("--meta_timeout_s", type=float, default=300.0)
    # Dataset-Agnostic Curated Extra-Corpus Async Streaming + WSD Cooldown Annealing
    ap.add_argument("--extra_data", type=int, default=1)
    ap.add_argument("--extra_t0_max_toks", type=int, default=3600000000)
    ap.add_argument("--extra_t1_max_toks", type=int, default=1400000000)
    ap.add_argument("--extra_shard_toks", type=int, default=32000000)
    ap.add_argument("--extra_workers", type=int, default=6)
    ap.add_argument("--extra_p_t0", type=float, default=0.30)
    ap.add_argument("--extra_p_t1", type=float, default=0.10)
    ap.add_argument("--extra_p_t0_cool", type=float, default=0.00)
    ap.add_argument("--extra_wsd_start", type=float, default=0.66)
    ap.add_argument("--extra_wsd_end", type=float, default=0.76)
    ap.add_argument("--extra_role_gate", type=int, default=1)
    ap.add_argument("--extra_t0_r2_keep", type=float, default=0.60)
    ap.add_argument("--extra_t1_r2_keep", type=float, default=0.30)
    # IsoHomoCopyTikTok Repo-Stratified Fast BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=600.0)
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
    ap.add_argument("--ctx_only_conj", type=int, default=1)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Speedrun Wall-Clock Controller (Rule-1 Pure-Trunk Defaults)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=8192)
    ap.add_argument("--dyn_eval", type=int, default=0)
    ap.add_argument("--calib_fit_docs", type=int, default=40)
    ap.add_argument("--val_eval_docs", type=int, default=40)
    ap.add_argument("--train_probe_docs", type=int, default=32)
    ap.add_argument("--dyn_holdout_docs", type=int, default=80)
    ap.add_argument("--dyn_chunk", type=int, default=256)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--target_train_wall", type=float, default=21000.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    # Stage-2 / Stage-3 Scaling, Group-B Multi-Epoch Regularization, Dual-Window Sphere SWA, Cross-Family Ensemble
    ap.add_argument("--max_b_local", type=int, default=1)
    ap.add_argument("--emb_wd", type=float, default=0.025)
    ap.add_argument("--fball_final_scale", type=float, default=0.91)
    ap.add_argument("--z_loss_coeff", type=float, default=0.0002)
    ap.add_argument("--logit_softcap", type=int, default=0)
    ap.add_argument("--head_marginal", type=str, default="loss_weighted", choices=("none", "raw", "loss_weighted"))
    ap.add_argument("--head_marginal_mass", type=float, default=8.0)
    ap.add_argument("--neftune_eta", type=float, default=0.08)
    ap.add_argument("--emb_drop", type=float, default=0.04)
    ap.add_argument("--mlp_drop", type=float, default=0.05)
    ap.add_argument("--drop_cd_start", type=float, default=0.56)
    ap.add_argument("--drop_cd_end", type=float, default=0.71)
    ap.add_argument("--use_layout_rope", type=int, default=0)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--pmi_init_rank", type=int, default=256)
    ap.add_argument("--use_synth_resp", type=int, default=0)
    ap.add_argument("--resp_scale", type=float, default=1.0)
    ap.add_argument("--swa_start", type=float, default=0.76)
    ap.add_argument("--swa_late_start", type=float, default=0.86)
    ap.add_argument("--swa_max_ckpts", type=int, default=64)
    ap.add_argument("--ablate_train_ctrl", type=int, default=0)
    # Inkling-2 Looped KV-Conv Backbone parameters (also overridable per-member inside --ensemble_specs)
    ap.add_argument("--arch", type=str, default="mhgau")
    ap.add_argument("--inter", type=int, default=2560)
    ap.add_argument("--swa_window", type=int, default=2048)
    ap.add_argument("--full_attn_every", type=int, default=4)
    ap.add_argument("--use_sconv", type=int, default=1)
    ap.add_argument("--sconv_init_std", type=float, default=0.02)
    ap.add_argument("--num_ve_tables", type=int, default=5)
    ap.add_argument("--o_init_scale", type=float, default=0.5)
    ap.add_argument("--checkpoint_layers", type=int, default=0)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=9)
    ap.add_argument("--loop_num_passes", type=int, default=3)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=3)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--moe_experts", type=int, default=0)
    ap.add_argument("--moe_top_k", type=int, default=2)
    ap.add_argument("--moe_shared_inter", type=int, default=1024)
    ap.add_argument("--moe_exp_inter", type=int, default=512)
    ap.add_argument("--moe_start_layer", type=int, default=3)
    ap.add_argument("--moe_end_layer", type=int, default=9)
    ap.add_argument("--moe_balance_gamma", type=float, default=0.008)
    ap.add_argument("--moe_sqrt_gate", type=int, default=1)
    ap.add_argument("--ensemble_specs", type=str, default='[{"name":"m0_mhgau_wide16_483m","arch":"mhgau","layers":16,"hidden":1280,"mlp_dim":3072,"heads":20,"kv_heads":20,"head_dim":64,"rope_dim":32,"gate_groups":2,"window_schedule":"1024,2048,8192,-1","rope_theta":500000.0,"logit_softcap":0,"z_loss_coeff":0.0001,"lr_mult":0.94,"use_layout_rope":0,"use_surface_emb":1,"use_synth_resp":0,"fball_final_scale":0.91,"emb_wd":0.025,"emb_drop":0.04,"mlp_drop":0.04,"neftune_eta":0.08,"extra_p_t0":0.30,"extra_p_t1":0.10,"max_b_local":1,"seed_delta":0,"time_frac":0.31},{"name":"m1_mhgau_mid20_445m","arch":"mhgau","layers":20,"hidden":1024,"mlp_dim":3584,"heads":16,"kv_heads":16,"head_dim":64,"rope_dim":32,"gate_groups":2,"window_schedule":"1024,2048,4096,8192,-1","rope_theta":2000000.0,"logit_softcap":0,"z_loss_coeff":0.00015,"lr_mult":0.92,"use_layout_rope":0,"use_surface_emb":1,"use_synth_resp":0,"fball_final_scale":0.91,"emb_wd":0.025,"emb_drop":0.04,"mlp_drop":0.045,"neftune_eta":0.08,"extra_p_t0":0.28,"extra_p_t1":0.09,"max_b_local":1,"seed_delta":701,"time_frac":0.33},{"name":"m2_mhgau_deep24_495m","arch":"mhgau","layers":24,"hidden":1024,"mlp_dim":3072,"heads":16,"kv_heads":16,"head_dim":64,"rope_dim":32,"gate_groups":2,"window_schedule":"1024,2048,4096,2048,8192,-1","rope_theta":1000000.0,"logit_softcap":0,"z_loss_coeff":0.0002,"lr_mult":0.90,"use_layout_rope":0,"use_surface_emb":1,"use_synth_resp":0,"fball_final_scale":0.91,"emb_wd":0.025,"emb_drop":0.04,"mlp_drop":0.05,"neftune_eta":0.08,"extra_p_t0":0.25,"extra_p_t1":0.08,"max_b_local":1,"seed_delta":1337,"time_frac":0.36}]')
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
    ms = re_src.search(hdr)
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    lg = ml.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if ml else ""
    ts = ms.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if ms else ""
    rows.append(f"{rv}\t{rk}\t{ik}\t{lg}\t{ts}\n")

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
                    rem = 2048 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(nl, pos + rem)])
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    rem = 2048 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                    if len(hdr_buf) >= 2048:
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
                lg = str(d.get("language") or "").replace("\t", " ").replace("\n", " ")
                ts = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ")
                rows.append(f"{rvi}\t{rk}\t{ik}\t{lg}\t{ts}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        lg = str(d.get("language") or "").replace("\t", " ").replace("\n", " ")
        ts = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ")
        rows.append(f"{rvi}\t{rk}\t{ik}\t{lg}\t{ts}\n")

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
            langs = [""] * self.expected_n
            srcs = [""] * self.expected_n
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
                        if len(parts) >= 5:
                            srcs[n_read] = parts[4]
                    n_read += 1
            if n_read != self.expected_n:
                self.error = f"count_mismatch:{n_read}!={self.expected_n}"
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts, langs, srcs)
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
        # Group D (sr-54/decoder-corpus@f4d73f6b): exact PyArrow PackedBytes gather for decode_body
        self._packed_table = None
        try:
            import itertools
            import pyarrow as pa
            import pyarrow.compute as pc

            offs_b = np.fromiter(itertools.accumulate(map(len, pb), initial=0), dtype=np.int64)
            self._packed_pa = pa
            self._packed_pc = pc
            self._packed_table = pa.Array.from_buffers(
                pa.large_binary(), len(pb), [None, pa.py_buffer(offs_b), pa.py_buffer(b"".join(pb))]
            )
        except Exception:
            self._packed_table = None

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        if self._packed_table is not None:
            idx = np.ascontiguousarray(toks[lo:hi], dtype=np.uint32)
            pa = self._packed_pa
            keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
            values = self._packed_pc.take(self._packed_table, keys, boundscheck=True)
            _, offsets, data = values.buffers()
            end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
            return str(memoryview(data)[:end], "utf-8", "replace"), has_bos, has_eos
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

    # Dataset-agnostic SystemBodyMacro (sr-53/macro-static-trunk, nanotb/171 & nanotb/278):
    # compress only repeatedly observed complete system bodies from /data/train, never a scored field.
    sys_counts = collections.Counter()
    if src_dec.eot_id is not None:
        for idx in cand_idxs[:128]:
            lo, hi = map(int, src_offs[idx])
            ends = np.flatnonzero(src_toks[lo:min(hi, lo + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, lo, lo + int(ends[0]))
                if pref.startswith(M.SYSTEM_HEADER):
                    body = pref[len(M.SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        sys_counts[body] += 1
    bodies = [body for body, n in sys_counts.most_common(4) if n >= 4]

    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))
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

    system_bodies = {body: nxt + j for j, body in enumerate(bodies)}
    nxt += len(bodies)

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    bos_id = special_map["<|begin_of_text|>"]
    eos_id = special_map["<|end_of_text|>"]
    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        system_bodies=system_bodies,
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
    # N8 cgroup-RAM cap: only use /dev/shm for small (<=512 MiB) smoke datasets; multi-GB corpora go to /tmp
    bases = ("/dev/shm", tempfile.gettempdir(), fallback_parent) if est_bytes <= (512 << 20) else (tempfile.gettempdir(), fallback_parent, "/dev/shm")
    for base in bases:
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
        except BaseException:
            meta = [None, 0, 0.0, traceback.format_exc()]
    else:
        meta = [None, 0, 0.0, None]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if meta[3] is not None:
        raise RuntimeError(f"Rank-0 retokenize_corpus_parallel setup failed:\n{meta[3]}")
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
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.lf_id = tok.token_to_id("\n")
        self._slow_think = np.array([not p or b"<" in p for p in tok.pb], dtype=bool)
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

    def _think_prefix(self, body: np.ndarray) -> int:
        if self.think_open is None or self.think_close is None or not len(body):
            return 0
        i = int(body[0] == self.lf_id)
        if len(body) <= i or body[i] != self.think_open:
            return 0
        close = np.flatnonzero(body[i + 1:] == self.think_close)
        end = i + 1 + int(close[0]) if len(close) else len(body)
        if self._slow_think[body[i + 1:end]].any():
            return 0
        return end + (end < len(body))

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


def pick_unseen_holdout_splits(
    offs: np.ndarray, meta, prompt_hashes: np.ndarray, n_ptr: int, n_val: int, seed: int, seq_len: int
):
    """Picks strictly repo-disjoint `(ptr_fit_docs, val_eval_docs)` from `--data/train`.

    Guarantees zero repo overlap between training docs, `ptr_fit_docs`, and `val_eval_docs`.
    """
    k_tot = int(n_ptr) + int(n_val)
    n = len(offs)
    if k_tot <= 0 or n < max(32, k_tot * 3):
        return [], []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(256, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.95))))
    rng = np.random.default_rng((seed, 271828))

    groups = []
    used = set()
    if meta is not None:
        res_arr = meta[0]
        repos = meta[1]
        valid_r = res_arr >= 0
        p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
        prefer_res1 = (int(valid_r.sum()) >= int(0.5 * max(1, n))) and (0.05 < p_res1 < 0.95)
        by_repo = collections.defaultdict(list)
        for i in range(n):
            if repos[i]:
                by_repo[repos[i]].append(i)
        # Prefer pure resolved=1 small whole repos first (size 1..6), then other small whole repos, keeping every repo intact.
        by_size_res1 = collections.defaultdict(list)
        by_size_other = collections.defaultdict(list)
        for r, dlist in by_repo.items():
            elig = [i for i in dlist if min_l <= lens[i] <= max_l]
            if len(elig) == len(dlist) and len(dlist) <= 6:
                if prefer_res1 and all(int(res_arr[i]) == 1 for i in dlist):
                    by_size_res1[len(dlist)].append(dlist)
                else:
                    by_size_other[len(dlist)].append(dlist)
        for bucket in (by_size_res1, by_size_other):
            for sz in sorted(bucket.keys()):
                g_list = bucket[sz]
                rng.shuffle(g_list)
                for dlist in g_list:
                    groups.append(dlist)
                    used.update(dlist)

    # Fallback: singleton prompts if repo metadata was sparse/unavailable
    if sum(len(g) for g in groups) < k_tot:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        extra = [i for i in range(n) if i not in used and pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l]
        rng.shuffle(extra)
        for i in extra:
            groups.append([i])
            used.add(i)
    if sum(len(g) for g in groups) < k_tot:
        extra2 = [i for i in range(n) if i not in used and lens[i] >= min_l]
        rng.shuffle(extra2)
        for i in extra2:
            groups.append([i])
            used.add(i)

    # Assign whole repo groups sequentially: first to val_eval_docs (exact target), then to ptr_fit_docs
    val_docs = []
    ptr_docs = []
    for g in groups:
        if len(val_docs) < n_val:
            val_docs.extend(g)
        elif len(ptr_docs) < n_ptr:
            ptr_docs.extend(g)
        else:
            break
    return sorted(int(x) for x in ptr_docs), sorted(int(x) for x in val_docs)


def pick_unseen_holdout_docs(offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int):
    ptr_d, val_d = pick_unseen_holdout_splits(offs, meta, prompt_hashes, 0, k_holdout, seed, seq_len)
    return sorted(ptr_d + val_d)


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
    res1_dup_rel: float = 0.85,
):
    """Dataset-Agnostic Target-Matched Stratified PPS Selection, excluding `holdout_set`.

    Fixes the within-repo normalization inversion bug (`q_raw / mean_q[repo]` cancelling `res0_rel` on
    `res0`-only repos) by removing per-repo mean division and dynamically matching `resolved=1` empirical
    stratum token shares across generic metadata strata `(language, task_source)` when present.
    """
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = np.minimum(lens, T).astype(np.float64) if one_win_per_sess else lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)
    n_train = max(1, N - int(is_hold.sum()))

    if meta is not None:
        res_arr = meta[0]
        repos = meta[1]
        insts = meta[2]
        langs = meta[3] if len(meta) >= 4 else [""] * N
        srcs = meta[4] if len(meta) >= 5 else [""] * N
        non_empty_r = [r for i, r in enumerate(repos) if r and not is_hold[i]]
        use_repo = (len(non_empty_r) >= int(0.5 * n_train)) and (len(set(non_empty_r)) >= 4)
        valid_r = (res_arr >= 0) & (~is_hold)
        p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
        use_res = (int(valid_r.sum()) >= int(0.5 * n_train)) and (0.05 < p_res1 < 0.95)
        non_empty_i = [x for i, x in enumerate(insts) if x and not is_hold[i]]
        use_inst = (len(non_empty_i) >= int(0.5 * n_train)) and (len(set(non_empty_i)) < len(non_empty_i))
        non_empty_l = [x for i, x in enumerate(langs) if x and not is_hold[i]]
        use_lang = (len(non_empty_l) >= int(0.5 * n_train)) and (len(set(non_empty_l)) >= 2)
        non_empty_s = [x for i, x in enumerate(srcs) if x and not is_hold[i]]
        use_src = (len(non_empty_s) >= int(0.5 * n_train)) and (len(set(non_empty_s)) >= 2)
    else:
        res_arr = np.full(N, -1, dtype=np.int8)
        repos = [""] * N
        insts = [""] * N
        langs = [""] * N
        srcs = [""] * N
        use_repo = False
        use_res = False
        use_inst = False
        use_lang = False
        use_src = False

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

    if use_lang or use_src:
        strata_map = {}
        sids = np.empty(N, dtype=np.int32)
        for i in range(N):
            sk = (langs[i] if use_lang else "", srcs[i] if use_src else "")
            sid = strata_map.get(sk)
            if sid is None:
                sid = len(strata_map)
                strata_map[sk] = sid
            sids[i] = sid
        n_strata = len(strata_map)
    else:
        sids = np.zeros(N, dtype=np.int32)
        n_strata = 1

    repo_toks = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)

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
        use_inst = len(by_inst) < n_train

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
        if use_res:
            q_raw[(res_arr == 1) & (~is_prim)] *= float(res1_dup_rel)
            q_raw[(res_arr != 1) & (~is_prim)] *= float(dup_rel)
        else:
            q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    tot_eff = float(eff_L_train.sum())
    use_strat = bool(use_res and n_strata >= 2)

    if use_repo:
        repo_w = np.ones(n_repos, dtype=np.float64)
        if use_strat:
            for g in range(n_strata):
                mask_g = (sids == g) & (~is_hold)
                if not np.any(mask_g):
                    continue
                r_in_g = np.unique(repo_ids[mask_g])
                rt_g = repo_toks[r_in_g]
                pos_g = rt_g[rt_g > 0]
                med_g = float(np.median(pos_g)) if len(pos_g) else 1.0
                repo_w[r_in_g] = np.clip((np.maximum(rt_g, 1.0) / max(1.0, med_g)) ** (-repo_alpha), 0.20, 2.5)
        else:
            pos_rt = repo_toks[repo_toks > 0]
            med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
            repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-repo_alpha), 0.20, 2.5)
        unk_rid = repo_map.get("__unknown__")
        if unk_rid is not None:
            repo_w[unk_rid] = 1.0
    else:
        repo_w = np.ones(n_repos, dtype=np.float64)

    # Direct quality * within-stratum repo diversity weight (no per-repo mean_q cancellation!)
    score = repo_w[repo_ids] * q_raw
    score[is_hold] = 0.0

    if (not use_repo) and (not use_res) and (not use_inst) and (not use_strat):
        p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
    elif use_strat:
        res1_train = (res_arr == 1) & (~is_hold)
        str_res1 = np.bincount(sids, weights=np.where(res1_train, eff_L_train, 0.0), minlength=n_strata)
        str_cap = np.bincount(sids, weights=eff_L_train, minlength=n_strata)
        p_target = str_res1 / max(1.0, float(str_res1.sum()))
        active = (p_target > 1e-6) & (str_cap > 0.0)
        max_feasible_tot = float(np.min(str_cap[active] / p_target[active])) if np.any(active) else tot_eff
        target_tot = min(float(tier_a_frac) * tot_eff, max_feasible_tot)

        p_inc_64 = np.zeros(N, dtype=np.float64)
        for g in range(n_strata):
            idx = np.flatnonzero((sids == g) & (~is_hold))
            tg = float(p_target[g]) * target_tot
            if tg <= 0.0 or len(idx) == 0:
                continue
            lg = eff_L_train[idx]
            if float(lg.sum()) <= tg * 1.0001:
                p_inc_64[idx] = 1.0
                continue
            sg = score[idx]
            lo, hi = 0.0, 500.0
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(1.0, mid * sg) * lg)) < tg:
                    lo = mid
                else:
                    hi = mid
            p_inc_64[idx] = np.minimum(1.0, 0.5 * (lo + hi) * sg)
        p_inc = p_inc_64.astype(np.float32)
        p_inc[is_hold] = 0.0
    else:
        target_t = float(tier_a_frac) * tot_eff
        if target_t >= 0.995 * tot_eff:
            p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
        else:
            lo, hi = 0.0, 500.0
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(1.0, mid * score) * eff_L_train)) < target_t:
                    lo = mid
                else:
                    hi = mid
            p_inc = np.minimum(1.0, 0.5 * (lo + hi) * score).astype(np.float32)
            p_inc[is_hold] = 0.0

    exp_kept = float(np.sum(p_inc.astype(np.float64) * eff_L_train))
    exp_res1 = float(np.sum(np.where(res_arr == 1, p_inc.astype(np.float64) * eff_L_train, 0.0)))
    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(exp_kept / 1e9, 4),
        "res1_tok_frac": round(exp_res1 / max(1.0, exp_kept), 4) if use_res else -1.0,
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "use_strat": bool(use_strat),
        "n_strata": int(n_strata),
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
                rem = grp[1:]
            else:
                rem = grp
            u0 = float(rng.random())
            if len(rem) > 0:
                r_idxs = np.asarray(rem, dtype=np.int64)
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
    non_overlap_tiling: bool = False,
    jitter_stride: bool = False,
):
    """Packs `<=T` sessions intact and `>T` sessions via either:
    - Phase 1 (`one_win_per_sess=False, non_overlap_tiling=True, jitter_stride=True`): token-balanced
      non-overlapping `T`-chunks with per-epoch deterministic offset jitter (eliminating short-vs-long
      repetition bias & fixed boundary memorization), plus per-epoch FFD tie-break reshuffling; or
    - Phase 2 (`one_win_per_sess=True, jitter_stride=False`): 1-Window Rotating Eval-Aligned FFD (`L=T, S=T//2`).
    """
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
        hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
        if n <= T:
            if n == T:
                full_bins.append([(s_idx, slo, shi, 0)])
            else:
                tie = ((hv * 2654435761 + int(epoch) * 1013904223) & 0xFFFF) if jitter_stride else s_idx
                short_segs.append((-n, tie, s_idx, slo, shi, 0))
        elif one_win_per_sess:
            n_win = (n - T + S - 1) // S + 1
            w = (int(epoch) + hv) % n_win
            if w == 0:
                full_bins.append([(s_idx, slo, slo + T, 0)])
            elif w == n_win - 1:
                full_bins.append([(s_idx, shi - T, shi, warm)])
            else:
                lo = w * S
                full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
        elif non_overlap_tiling:
            # Token-balanced non-overlapping T-chunks with per-epoch deterministic offset jitter
            max_jit = min(S, max(1, n - T))
            off0 = ((hv * 2654435761 + int(epoch) * 1013904223) % max_jit) if (jitter_stride and max_jit > 1) else 0
            if off0 > 0:
                tie0 = (hv ^ (int(epoch) * 2654435761)) & 0xFFFF
                short_segs.append((-off0, tie0, s_idx, slo, slo + off0, 0))
            lo = off0
            while lo + T <= n:
                sf_i = warm if lo > 0 else 0
                full_bins.append([(s_idx, slo + lo, slo + lo + T, sf_i)])
                lo += T
            rem = n - lo
            if rem >= max(64, T // 8):
                # Cover tail intact via right-aligned [n-T, n) with sf covering only previously seen prefix
                t_lo = n - T
                sf_t = max(warm, lo - t_lo)
                full_bins.append([(s_idx, slo + t_lo, shi, min(sf_t, T - 1))])
            elif rem > 0:
                tie_r = ((hv + 17) ^ (int(epoch) * 1013904223)) & 0xFFFF
                short_segs.append((-rem, tie_r, s_idx, slo + lo, shi, 0))
        else:
            lo, prev = 0, 0
            while True:
                hi = min(n, lo + T)
                seg_len = hi - lo
                sf = prev - lo
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                else:
                    short_segs.append((-seg_len, s_idx, s_idx, slo + lo, slo + hi, sf))
                if hi >= n:
                    break
                prev = hi
                lo += S

    short_segs.sort()
    packed_bins = []
    heap = []
    for neg_len, _tie, s_idx, a_lo, a_hi, sf in short_segs:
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
    non_overlap_tiling: bool = False,
    jitter_stride: bool = False,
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
                non_overlap_tiling=non_overlap_tiling, jitter_stride=jitter_stride,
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
                        non_overlap_tiling=non_overlap_tiling, jitter_stride=jitter_stride,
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
        phase_tag: int = 1,
        extra_mixer=None,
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
        self.phase_tag = int(phase_tag)
        self.extra_mixer = extra_mixer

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
        key = (self.phase_tag, self.T, ep)
        if key in self.epoch_cache:
            bins, shard_bounds, bin_costs = self.epoch_cache[key]
        else:
            bins, shard_bounds, bin_costs = self.pack_fn(self.T, ep, self.phase_tag)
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
            key = (self.phase_tag, self.T, ep)
            if key not in self.epoch_cache:
                self.epoch_cache[key] = self.pack_fn(self.T, ep, self.phase_tag)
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
        key = (self.phase_tag, self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep, self.phase_tag)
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
        for _ in range(50):
            while True:
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    break
            if self._thr is None or not self._thr.is_alive():
                break
            self._thr.join(timeout=0.2)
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
                    ex_win = (
                        self.extra_mixer.maybe_sample_window(T, self.bos_id, self.eos_id)
                        if self.extra_mixer is not None else None
                    )
                    if ex_win is not None:
                        ids_1d, cats_1d, elig_1d = ex_win
                    else:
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


def verify_wrapper_causality(w_wrap, ctok: M.CopyTikTok, seq_len: int, chunk_hint: int = 128) -> tuple:
    """Runs exact prefix-perturbation causality check (`nanotb.bpb.causal_check` logic, including `<eos>`,
    `<tool_response>...</tool_response>`, `<tool_call>...</tool_call>`, and non-chunk-aligned `cut`)
    AND statelessness check on any deployed `M._M` (pure-static single model or ensemble)."""
    c_sz = max(64, int(chunk_hint))
    T_chk = min(int(seq_len), max(c_sz * 3 + 73, 640))
    if T_chk < 16:
        return 0.0, 0.0
    g = torch.Generator().manual_seed(4242)
    V = int(ctok.vocab_size)
    x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    if T_chk > 96:
        x[0, T_chk // 3] = int(ctok.eos_id)
    tr_in = ctok.token_to_id("<tool_response>")
    tr_out = ctok.token_to_id("</tool_response>")
    tc_in = ctok.token_to_id("<tool_call>")
    tc_out = ctok.token_to_id("</tool_call>")
    if tr_in is not None and tr_out is not None and T_chk > 80:
        x[0, 12] = int(tr_in)
        x[0, 48] = int(tr_out)
    if tc_in is not None and T_chk > 100:
        x[0, 64] = int(tc_in)
        if tc_out is not None and T_chk > 180:
            x[0, min(T_chk - 10, T_chk // 2 + 40)] = int(tc_out)
    y = x.clone()
    cut = T_chk // 2 + 17
    y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx1 = w_wrap.logits(x)
    ly = w_wrap.logits(y)
    lx2 = w_wrap.logits(x)
    causal_diff = float((lx1[:, :cut] - ly[:, :cut]).abs().max().item())
    stateless_diff = float((lx1 - lx2).abs().max().item())
    return causal_diff, stateless_diff


def verify_dyn_causality(
    model, ctok: M.CopyTikTok, device: torch.device, seq_len: int, dyn_cfg: dict, head_fisher
) -> tuple:
    c_sz = max(64, int(dyn_cfg.get("chunk", 128)))
    w_wrap = M._M(model, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=head_fisher)
    return verify_wrapper_causality(w_wrap, ctok, seq_len, chunk_hint=c_sz)


@torch.no_grad()
def _eval_static_val_bpb(
    model,
    ctok: M.CopyTikTok,
    val_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
) -> float:
    """Fast 8-GPU static sliding-window AgenticBPB on untouched unseen-repo `val_texts` (used to gate SWA)."""
    if not val_texts:
        return 0.0
    model.eval()
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id = int(model.c.get("eot_id", -1))
    ln2 = math.log(2.0)
    W_head_eval = model.lm_head.weight.detach().float()
    b_head_eval = model.head_bias.detach().float() if getattr(model, "head_bias", None) is not None else None
    head_srows = getattr(model, "head_surface_rows", None)
    if head_srows is not None:
        import lexical as LX
        W_head_eval = LX.compose_vocab(W_head_eval, head_srows)
    tot = torch.zeros(2, dtype=torch.float64, device=device)
    for d_idx in range(rank, len(val_texts), world):
        text = val_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 24:
            text = text[: seq_len * 24]
        ids_list = ctok.encode(text)
        if len(ids_list) <= 64:
            continue
        offs_list = ctok.token_offsets(text)
        a_spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        a_mask = model_output_mask(text, np.asarray(offs_list, dtype=np.int64), a_spans)
        tot[1] += float(a_bytes)
        S = max(1, seq_len // 2)
        lo, prev = 0, 0
        n_tok = len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            w_ids = ids_list[lo:hi]
            w_mask = a_mask[lo:hi]
            if len(w_ids) > sf and bool(w_mask[sf:].any()):
                ids_2d = torch.tensor([w_ids], dtype=torch.long, device=device)
                cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                ids_1d = ids_2d.reshape(-1)
                cos_r = rope_cos.index_select(0, pos_r)
                sin_r = rope_sin.index_select(0, pos_r)
                log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                sink_r = (~dk_r) | (ids_1d == eot_id) if eot_id >= 0 else (~dk_r)
                h = model.hidden(ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(w_ids)), log_pos=log_pos_r, sink_local=sink_r)
                sel = torch.from_numpy(w_mask[sf:]).to(device=device, dtype=torch.bool)
                pos_s = torch.nonzero(sel).flatten() + (sf - 1)
                logits_s = F.linear(h.index_select(0, pos_s).float(), W_head_eval, b_head_eval)
                if bool(model.c.get("logit_softcap", False)):
                    logits_s = M.apply_logit_softcap(logits_s)
                tgt_s = ids_1d[pos_s + 1]
                tot[0] += float(F.cross_entropy(logits_s, tgt_s, reduction="sum").item()) / ln2
            if hi == n_tok:
                break
            prev = hi
            lo += S
    if use_ddp and world > 1:
        dist.all_reduce(tot, op=dist.ReduceOp.SUM)
    return float(tot[0].item()) / max(1.0, float(tot[1].item()))


@torch.no_grad()
def _estimate_mlp_gn_floors(model, cached_windows: list, chunk_sz: int, device: torch.device, use_ddp: bool, world: int):
    """Estimates exact median Frobenius gradient norms on Layer L-1 SwiGLU (`w_gate, w_up, w_down`)
    using cached `(x_mid, h_mlp)` windows so Hyperball step normalization has zero rare-row instability."""
    if (not getattr(model, "supports_pre_mlp_ttt", True)) or (not model.layers) or getattr(model.layers[-1], "mlp_dim", 0) <= 0:
        return 1.0, 1.0, 1.0
    layer = model.layers[-1]
    Wg0 = layer.w_gate.weight.detach().float()
    Wu0 = layer.w_up.weight.detach().float()
    Wd0 = layer.w_down.weight.detach().float()
    Wh0 = model.lm_head.weight.detach().float()
    post_ln = layer.post_mlp_layernorm.detach().float()
    final_ln = model.norm.detach().float()
    eps = float(model.c.get("eps", 1e-6))
    gn_g_acc, gn_u_acc, gn_d_acc, cnt = 0.0, 0.0, 0.0, 0

    for item in cached_windows[:2]:
        _, _, ids_1d, _, x_mid, h_mlp, w_tgt, _, _ = item
        T = int(ids_1d.shape[0])
        for s in range(0, T - 1, chunk_sz):
            e = min(T, s + chunk_sz)
            e_tr = min(e, T - 1)
            if e_tr <= s:
                continue
            hm_c = h_mlp[s:e_tr].float()
            xm_c = x_mid[s:e_tr].float()
            w_c = w_tgt[s + 1:e_tr + 1]
            w_sum = float(w_c.sum().item())
            if w_sum <= 1e-6:
                continue
            g_lin = hm_c @ Wg0.t()
            u_lin = hm_c @ Wu0.t()
            sig_g = torch.sigmoid(g_lin)
            silu_g = g_lin * sig_g
            act = silu_g * u_lin
            down_c = act @ Wd0.t()
            dn_norm, r_d = M._rms_norm_with_r(down_c, post_ln, eps)
            x_out = xm_c + dn_norm
            h_f, r_f = M._rms_norm_with_r(x_out, final_ln, eps)
            logits_c = h_f @ Wh0.t()
            p = F.softmax(logits_c, dim=-1)
            tgt = ids_1d[s + 1:e_tr + 1]
            p.scatter_add_(1, tgt[:, None], torch.full((e_tr - s, 1), -1.0, device=device, dtype=torch.float32))
            dl = p * (w_c / float(max(1, e_tr - s)))[:, None]
            dh_f = dl @ Wh0
            dx_out = M._rms_norm_bwd(dh_f, x_out, final_ln, r_f)
            ddown = M._rms_norm_bwd(dx_out, down_c, post_ln, r_d)
            g_wd = ddown.t() @ act
            dact = ddown @ Wd0
            g_wu = (dact * silu_g).t() @ hm_c
            dsilu = sig_g * (1.0 + g_lin * (1.0 - sig_g))
            g_wg = (dact * u_lin * dsilu).t() @ hm_c
            gn_g_acc += float(g_wg.norm().item())
            gn_u_acc += float(g_wu.norm().item())
            gn_d_acc += float(g_wd.norm().item())
            cnt += 1
            if cnt >= 12:
                break
        if cnt >= 12:
            break

    stat = torch.tensor([gn_g_acc, gn_u_acc, gn_d_acc, float(cnt)], dtype=torch.float64, device=device)
    if use_ddp and world > 1:
        dist.all_reduce(stat, op=dist.ReduceOp.SUM)
    c_tot = max(1.0, float(stat[3].item()))
    # Floor at 0.5 * empirical mean chunk grad norm so small noisy chunks damp smoothly without shrinking active chunks
    fg = max(1e-5, 0.5 * float(stat[0].item()) / c_tot)
    fu = max(1e-5, 0.5 * float(stat[1].item()) / c_tot)
    fd = max(1e-5, 0.5 * float(stat[2].item()) / c_tot)
    return round(fg, 6), round(fu, 6), round(fd, 6)


def calibrate_dynamic_eval(
    model,
    ctok: M.CopyTikTok,
    head_fisher: torch.Tensor,
    holdout_texts: list,
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """8-GPU parallel calibration of Zero-Stale-KV Final-SwiGLU + 3TS Spherical-Head TTA on unseen-repo `val_eval_docs`.
    Caches `(x_mid, h_mlp)` once per window -> 0 trunk recompute, 0 autograd, ~4s wall across 8xH100.
    """
    t0 = time.perf_counter()
    static_cfg = {
        "name": "static",
        "enabled": False,
        "head_mode": "sph_multits",
        "chunk": int(dyn_chunk),
        "lr_mlp": 0.0,
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "gamma_conj": 0.0,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
        "lr_head": 0.0,
    }
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return static_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    Wh0 = model.lm_head.weight.detach().float()
    has_mlp = getattr(model, "supports_pre_mlp_ttt", True) and len(model.layers) > 0 and getattr(model.layers[-1], "mlp_dim", 0) > 0
    min_doc_toks = 64

    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)
    my_docs = list(range(rank, n_docs, world))
    cached_windows = []
    with torch.no_grad():
        for d_idx in my_docs:
            text = holdout_texts[d_idx]
            if not text:
                continue
            if smoke_mode and len(text) > seq_len * 24:
                text = text[:seq_len * 24]
            ids_list = w_helper.tokenize(text)
            if len(ids_list) <= min_doc_toks:
                continue
            offs_list = w_helper.token_offsets(text)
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
            lo, prev = 0, 0
            n_tok = len(ids_list)
            while lo < n_tok:
                hi = min(lo + seq_len, n_tok)
                sf = max(1, prev - lo)
                win_ids_list = ids_list[lo:hi]
                win_mask_np = a_mask[lo:hi]
                if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                    ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
                    cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                    cos_r = rope_cos.index_select(0, pos_r)
                    sin_r = rope_sin.index_select(0, pos_r)
                    ids_1d = ids_2d.reshape(-1)
                    log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                    sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
                    if has_mlp:
                        x_mid, h_mlp = model.hidden(
                            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                            log_pos=log_pos_r, sink_local=sink_r, return_pre_final_mlp=True,
                        )
                    else:
                        h_st = model.hidden(
                            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
                            log_pos=log_pos_r, sink_local=sink_r,
                        )
                        x_mid, h_mlp = h_st, None
                    w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
                    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                    sel_mask = torch.from_numpy(win_mask_np[sf:len(win_ids_list)]).to(device=device, dtype=torch.bool)
                    cached_windows.append((d_idx, sf, ids_1d, sel_mask, x_mid, h_mlp, w_tgt, w_np, reset_np))
                if hi == n_tok:
                    break
                prev = hi
                lo += S

        fg, fu, fd = _estimate_mlp_gn_floors(model, cached_windows, max(128, int(dyn_chunk)), device, use_ddp, world)

        candidates = [
            static_cfg,
            {"name": "head_2ts_512_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 0.0, "eta_ultra": 0.0, "eta_fast": 0.14, "eta_slow": 0.06, "dec_ultra": 0.0, "dec_fast": 0.24, "dec_slow": 0.018, "max_rel_tan": 0.25, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "head_3ts_512_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 0.0, "eta_ultra": 0.09, "eta_fast": 0.14, "eta_slow": 0.06, "dec_ultra": 0.55, "dec_fast": 0.22, "dec_slow": 0.018, "max_rel_tan": 0.25, "gamma_conj": 0.10, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "head_2ts_256", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "lr_mlp": 0.0, "eta_ultra": 0.0, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.0, "dec_fast": 0.14, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "head_2ts_512", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 0.0, "eta_ultra": 0.0, "eta_fast": 0.38, "eta_slow": 0.16, "dec_ultra": 0.0, "dec_fast": 0.24, "dec_slow": 0.018, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "head_3ts_256_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "lr_mlp": 0.0, "eta_ultra": 0.26, "eta_fast": 0.36, "eta_slow": 0.15, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
            {"name": "head_3ts_512_conj", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 0.0, "eta_ultra": 0.24, "eta_fast": 0.38, "eta_slow": 0.16, "dec_ultra": 0.55, "dec_fast": 0.22, "dec_slow": 0.018, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        ]
        if has_mlp:
            mlp_base = {"gn_floor_gate": fg, "gn_floor_up": fu, "gn_floor_down": fd}
            candidates.extend([
                {"name": "mlp_2ts_512_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 0.0012, "dec_mlp": 0.08, "max_rel_mlp": 0.035, "eta_ultra": 0.0, "eta_fast": 0.14, "eta_slow": 0.06, "dec_ultra": 0.0, "dec_fast": 0.24, "dec_slow": 0.018, "max_rel_tan": 0.25, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, **mlp_base},
                {"name": "mlp_3ts_512_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 0.0014, "dec_mlp": 0.08, "max_rel_mlp": 0.035, "eta_ultra": 0.09, "eta_fast": 0.14, "eta_slow": 0.06, "dec_ultra": 0.55, "dec_fast": 0.22, "dec_slow": 0.018, "max_rel_tan": 0.25, "gamma_conj": 0.10, "gamma_neg": 1.0, "r0_pow": 1.0, **mlp_base},
                {"name": "mlp_only_512_8e4", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 0.0008, "dec_mlp": 0.08, "max_rel_mlp": 0.035, "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0, "gamma_conj": 0.0, **mlp_base},
                {"name": "mlp_only_512_2e3", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 0.0020, "dec_mlp": 0.07, "max_rel_mlp": 0.04, "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0, "gamma_conj": 0.0, **mlp_base},
                {"name": "mlp_only_256_1e3", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "lr_mlp": 0.0010, "dec_mlp": 0.04, "max_rel_mlp": 0.04, "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0, "gamma_conj": 0.0, **mlp_base},
                {"name": "mlp_only_256_2e3", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "lr_mlp": 0.0020, "dec_mlp": 0.04, "max_rel_mlp": 0.045, "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0, "gamma_conj": 0.0, **mlp_base},
                {"name": "mlp_2ts_256_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 256, "lr_mlp": 0.0020, "dec_mlp": 0.04, "max_rel_mlp": 0.05, "eta_ultra": 0.0, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.0, "dec_fast": 0.14, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, **mlp_base},
                {"name": "mlp_2ts_512_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 0.0030, "dec_mlp": 0.07, "max_rel_mlp": 0.05, "eta_ultra": 0.0, "eta_fast": 0.38, "eta_slow": 0.16, "dec_ultra": 0.0, "dec_fast": 0.24, "dec_slow": 0.018, "max_rel_tan": 0.30, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, **mlp_base},
                {"name": "mlp_3ts_512_mid", "enabled": True, "head_mode": "sph_multits", "chunk": 512, "lr_mlp": 0.0035, "dec_mlp": 0.07, "max_rel_mlp": 0.05, "eta_ultra": 0.24, "eta_fast": 0.38, "eta_slow": 0.16, "dec_ultra": 0.55, "dec_fast": 0.22, "dec_slow": 0.018, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, **mlp_base},
            ])
        if smoke_mode:
            candidates = [candidates[0], candidates[1]] + ([candidates[7], candidates[9]] if has_mlp else [])

        # Precompute exact static h_final once for head-only arms
        h_static_list = []
        if has_mlp:
            layer_last = model.layers[-1]
            post_ln = layer_last.post_mlp_layernorm.detach().float()
            final_ln = model.norm.detach().float()
            eps_m = float(model.c.get("eps", 1e-6))
            for (_, _, _, _, x_mid, h_mlp, _, _, _) in cached_windows:
                dt_m = h_mlp.dtype
                act_st = (
                    F.silu(F.linear(h_mlp, layer_last.w_gate.weight.detach().to(dt_m)).float())
                    * F.linear(h_mlp, layer_last.w_up.weight.detach().to(dt_m)).float()
                ).to(dt_m)
                down_st = F.linear(act_st, layer_last.w_down.weight.detach().to(dt_m)).float()
                dn_st, _ = M._rms_norm_with_r(down_st, post_ln, eps_m)
                h_st_f, _ = M._rms_norm_with_r(x_mid.float() + dn_st, final_ln, eps_m)
                h_static_list.append(h_st_f.to(dt_m))
        else:
            h_static_list = [item[4] for item in cached_windows]

        n_cand = len(candidates)
        doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)

        for c_idx, c_cfg in enumerate(candidates):
            use_mlp_c = has_mlp and bool(c_cfg.get("enabled", False)) and float(c_cfg.get("lr_mlp", 0.0)) > 0.0
            for w_i, (d_idx, sf, ids_1d, sel_mask, x_mid, h_mlp, w_tgt, w_np, reset_np) in enumerate(cached_windows):
                if use_mlp_c:
                    logits, _ = M.dyn_logits_and_h_from_pre_mlp(
                        model, x_mid, h_mlp, ids_1d, w_tgt, w_np, reset_np, head_fisher, c_cfg,
                        bij_lut=w_helper._bij_lut,
                    )
                else:
                    logits = M.dyn_logits_from_h_static(
                        Wh0, h_static_list[w_i], ids_1d, w_tgt, w_np, reset_np, head_fisher, c_cfg,
                        bij_lut=w_helper._bij_lut,
                    )
                T_w = ids_1d.shape[0]
                nll_bits = F.cross_entropy(logits[sf - 1:T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                doc_bits[c_idx, d_idx] += float(nll_bits[sel_mask].double().sum().item())

    del cached_windows, h_static_list
    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)

    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid == 0 or total_bytes <= 0:
        return static_cfg, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    cand_bpb = (doc_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    per_doc_bpb = (doc_bits[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    valid_bytes_np = doc_bytes[valid_d].cpu().numpy()
    base_bpb = cand_bpb[0]

    best_idx = 0
    best_gain = 0.0
    best_win_rate = 0.0
    for c_idx in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_idx]
        wins = float(np.sum(valid_bytes_np[per_doc_bpb[c_idx] < per_doc_bpb[0] - 1e-6]) / max(1.0, float(np.sum(valid_bytes_np))))
        if gain >= 0.00018 and wins >= 0.55 and gain > best_gain:
            best_idx = c_idx
            best_gain = gain
            best_win_rate = wins

    cau_smoke, st_smoke = 0.0, 0.0
    if smoke_mode:
        for cand_s in candidates[1:]:
            cd, sd = verify_dyn_causality(model, ctok, device, seq_len, cand_s, head_fisher)
            cau_smoke = max(cau_smoke, cd)
            st_smoke = max(st_smoke, sd)

    if best_idx > 0:
        chosen = dict(candidates[best_idx])
        shrink = 0.94
        for k_lr in ("lr_mlp", "eta_ultra", "eta_fast", "eta_slow", "lr_head"):
            if k_lr in chosen and float(chosen[k_lr]) > 0.0:
                chosen[k_lr] = round(float(chosen[k_lr]) * shrink, 6)
        cau_diff, st_diff = verify_dyn_causality(model, ctok, device, seq_len, chosen, head_fisher)
        cau_diff = max(cau_smoke, cau_diff)
        st_diff = max(st_smoke, st_diff)
        if not (math.isfinite(cau_diff) and cau_diff <= 1e-4 and math.isfinite(st_diff) and st_diff <= 1e-5):
            chosen = static_cfg
            status = f"rejected_check:cau={cau_diff:.3e},st={st_diff:.3e}"
        else:
            status = f"enabled:{chosen.get('name', best_idx)}"
    else:
        chosen = static_cfg
        cau_diff = cau_smoke
        st_diff = st_smoke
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
        "mlp_gn_floors": [fg, fu, fd],
        "cand_scores": {str(c.get("name", i)): round(cand_bpb[i], 6) for i, c in enumerate(candidates)},
        "causal_max_diff": float(cau_diff),
        "stateless_max_diff": float(st_diff),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return chosen, info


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
            dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=2400))
        else:
            dist.init_process_group("gloo")
            device = torch.device("cpu")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    retok_tmp_dir = None
    extra_builder = None
    extra_owned_dir = None
    extra_report = {"status": "disabled"}
    _run_ok = False
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                torch._dynamo.config.recompile_limit = 64
            except Exception:
                pass

        # Parse optional ensemble specs
        if args.ensemble_specs.strip():
            raw_specs = json.loads(args.ensemble_specs)
            assert isinstance(raw_specs, list) and len(raw_specs) >= 1, "--ensemble_specs must be a non-empty JSON list"
        else:
            raw_specs = [{"name": "m0", "time_frac": 1.0, "seed_delta": 0}]
        K = len(raw_specs)
        tot_tf = sum(max(1e-3, float(s.get("time_frac", 1.0 / K))) for s in raw_specs)
        time_fracs = [max(1e-3, float(s.get("time_frac", 1.0 / K))) / tot_tf for s in raw_specs]

        train_dir = os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
        src_toks, src_offs = load_source_tokens(train_dir)
        src_dec = SourceDecoder(tok_src_path)

        # 1. Start async streaming metadata scan on rank 0 BEFORE BPE fit + parallel retok
        meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

        pre_hold_src = set()
        if args.dyn_eval and args.dyn_holdout_docs > 0 and len(src_offs) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(len(src_offs), size=min(64, len(src_offs) // 8), replace=False)
            pre_hold_src = set(int(x) for x in cand_pool)

        # 2. Fit IsoHomoCopyTikTok BPE (`V=32,768`) once on `--data/train`
        t_tok0 = time.perf_counter()
        tok_err = [None]
        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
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
            except BaseException:
                tok_err[0] = traceback.format_exc()
        if use_ddp:
            dist.broadcast_object_list(tok_err, src=0)
        if tok_err[0] is not None:
            raise RuntimeError(f"Rank-0 fit_copy_tokenizer failed:\n{tok_err[0]}")
        if rank != 0:
            ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Multi-rank parallel corpus re-tokenization + 9-category pre-tagging (once for all members!)
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Join metadata scan + Within-Repo PPS + Strictly Repo-Disjoint Unseen Holdout Split
        plan_err = None
        if rank == 0:
            try:
                raw_meta, meta_s, meta_err = meta_scanner.join()
                if raw_meta is not None and len(doc_indices) != len(src_offs):
                    res_full, repos_full, insts_full = raw_meta[0], raw_meta[1], raw_meta[2]
                    langs_full = raw_meta[3] if len(raw_meta) >= 4 else [""] * len(res_full)
                    srcs_full = raw_meta[4] if len(raw_meta) >= 5 else [""] * len(res_full)
                    idx_np = np.asarray(doc_indices, dtype=np.int64)
                    meta = (
                        res_full[idx_np],
                        [repos_full[int(i)] for i in idx_np],
                        [insts_full[int(i)] for i in idx_np],
                        [langs_full[int(i)] for i in idx_np],
                        [srcs_full[int(i)] for i in idx_np],
                    )
                else:
                    meta = raw_meta
                prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                    toks, offs, tagger, args.stratify_shards, args.seed + 1000
                )
                need_holdout = bool(args.dyn_eval) or K >= 2 or int(args.val_eval_docs) > 0
                n_calib_req = int(args.calib_fit_docs) if K >= 2 else 0
                n_val_req = int(args.val_eval_docs) if need_holdout else 0
                if 0 < args.max_steps <= 16 and need_holdout:
                    n_calib_req = min(4, max(2, len(offs) // 16)) if K >= 2 else 0
                    n_val_req = min(4, max(2, len(offs) // 16))
                ptr_fit_docs, val_eval_docs = pick_unseen_holdout_splits(
                    offs, meta, prompt_hashes, n_calib_req, n_val_req, args.seed, args.seq_len
                )
                holdout_docs = sorted(set(ptr_fit_docs) | set(val_eval_docs))
                holdout_set = set(holdout_docs)
                excl_repo_keys = {
                    str(meta[1][i]) for i in holdout_docs
                    if meta is not None and i < len(meta[1]) and meta[1][i]
                }
                prim_res1_repos = {
                    str(meta[1][i]) for i in range(len(offs))
                    if meta is not None and i not in holdout_set and i < len(meta[1]) and meta[1][i] and int(meta[0][i]) == 1
                }
                if bool(args.extra_data):
                    extra_subsets, extra_report = ED.discover_curated_extra(train_dir, probe_n=64)
                    if extra_subsets:
                        extra_shard_dir, owns_extra_dir = ED.pick_extra_shard_dir(retok_tmp_dir)
                        if owns_extra_dir:
                            extra_owned_dir = extra_shard_dir
                        extra_builder = ED.AsyncExtraBuilder(
                            selected_subsets=extra_subsets,
                            ctok=ctok,
                            tagger=tagger,
                            shard_dir=extra_shard_dir,
                            excl_repo_keys=excl_repo_keys,
                            prim_res1_repos=prim_res1_repos,
                            t0_max_toks=int(args.extra_t0_max_toks),
                            t1_max_toks=int(args.extra_t1_max_toks),
                            t0_r2_keep=float(args.extra_t0_r2_keep),
                            t1_r2_keep=float(args.extra_t1_r2_keep),
                            extra_role_gate=bool(args.extra_role_gate),
                            shard_toks=int(args.extra_shard_toks),
                            n_workers=int(args.extra_workers),
                            seed=int(args.seed),
                        )
                        extra_builder.start()
                    print(
                        f"[extra_data] excl_repos={len(excl_repo_keys)} prim_res1_repos={len(prim_res1_repos)} "
                        f"role_gate={int(bool(args.extra_role_gate))} report={extra_report}",
                        flush=True,
                    )
                # Pick matched seen-train probe docs (outside holdout_set; balanced short <=T / long >T, prefer res=1)
                n_tp_req = int(args.train_probe_docs)
                if 0 < args.max_steps <= 16:
                    n_tp_req = min(4, max(2, len(offs) // 16))
                train_probe_docs = []
                if n_tp_req > 0 and len(offs) > len(holdout_set) + 4:
                    rng_tp = np.random.default_rng((args.seed, 515151))
                    lens_all = offs[:, 1] - offs[:, 0]
                    res_m = meta[0] if meta is not None else np.full(len(offs), -1, dtype=np.int8)
                    elig_s = [i for i in range(len(offs)) if i not in holdout_set and 256 <= lens_all[i] <= args.seq_len]
                    elig_l = [i for i in range(len(offs)) if i not in holdout_set and lens_all[i] > args.seq_len]
                    if np.any(res_m == 1):
                        es1 = [i for i in elig_s if res_m[i] == 1]
                        el1 = [i for i in elig_l if res_m[i] == 1]
                        if len(es1) >= n_tp_req // 2:
                            elig_s = es1
                        if len(el1) >= n_tp_req // 2:
                            elig_l = el1
                    rng_tp.shuffle(elig_s)
                    rng_tp.shuffle(elig_l)
                    half_tp = n_tp_req // 2
                    train_probe_docs = elig_s[:half_tp] + elig_l[:n_tp_req - half_tp]
                    if len(train_probe_docs) < n_tp_req:
                        rem_pool = [i for i in elig_s[half_tp:] + elig_l[n_tp_req - half_tp:]]
                        train_probe_docs.extend(rem_pool[:n_tp_req - len(train_probe_docs)])
                    train_probe_docs = sorted(int(x) for x in train_probe_docs)

                p_inc, repo_ids, sel_stats = compute_selection_plan(
                    offs, meta, prompt_hashes, holdout_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                    res1_dup_rel=args.res1_dup_rel,
                )
                if bool(args.two_phase_data):
                    p_inc_p1, _, sel_stats_p1 = compute_selection_plan(
                        offs, meta, prompt_hashes, holdout_set,
                        T=args.seq_len,
                        one_win_per_sess=False,
                        tier_a_frac=args.p1_tier_a_frac,
                        repo_alpha=args.p1_repo_alpha,
                        res0_rel=args.p1_res0_rel,
                        dup_rel=args.p1_dup_rel,
                        res1_dup_rel=args.p1_res1_dup_rel,
                    )
                    sel_stats["p1_exp_kept_B"] = sel_stats_p1.get("exp_kept_B", 0.0)
                    sel_stats["p1_tot_eff_B"] = sel_stats_p1.get("tot_eff_B", 0.0)
                    sel_stats["p1_res1_tok_frac"] = sel_stats_p1.get("res1_tok_frac", -1.0)
                else:
                    p_inc_p1 = p_inc
                plan_pkg = (
                    sess_hashes, shard_of, n_prompts, eff_shards,
                    ptr_fit_docs, val_eval_docs, holdout_docs, train_probe_docs,
                    p_inc, p_inc_p1, repo_ids, sel_stats, meta_s, meta_err,
                )
            except BaseException:
                plan_pkg = None
                plan_err = traceback.format_exc()
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg, plan_err]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg, plan_err = obj_list[0], obj_list[1]
        if plan_err is not None:
            raise RuntimeError(f"Rank-0 planning/extra_data setup failed:\n{plan_err}")
        (
            sess_hashes, shard_of, n_prompts, eff_shards,
            ptr_fit_docs, val_eval_docs, holdout_docs, train_probe_docs,
            p_inc, p_inc_p1, repo_ids, sel_stats, meta_s, meta_err,
        ) = plan_pkg
        holdout_set = set(holdout_docs)

        def _snake_balance_texts(texts, n_ranks: int):
            if n_ranks <= 1 or len(texts) <= n_ranks:
                return texts
            order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
            balanced = []
            for start in range(0, len(order), n_ranks):
                chunk = order[start:start + n_ranks]
                if ((start // n_ranks) & 1) == 1 and len(chunk) == n_ranks:
                    chunk = chunk[::-1]
                for idx in chunk:
                    balanced.append(texts[idx])
            return balanced

        fit_texts = []
        val_texts = []
        train_probe_texts = []
        for d_i in ptr_fit_docs:
            src_i = int(doc_indices[d_i])
            slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
            s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
            fit_texts.append(s_txt)
        for d_i in val_eval_docs:
            src_i = int(doc_indices[d_i])
            slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
            s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
            val_texts.append(s_txt)
        for d_i in train_probe_docs:
            src_i = int(doc_indices[d_i])
            slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
            s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
            train_probe_texts.append(s_txt)
        fit_texts = _snake_balance_texts(fit_texts, world)
        val_texts = _snake_balance_texts(val_texts, world)
        train_probe_texts = _snake_balance_texts(train_probe_texts, world)

        if rank == 0:
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} K={K} "
                f"holdout=(fit={len(ptr_fit_docs)},val={len(val_eval_docs)}) sel={sel_stats}",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        wall_so_far = time.perf_counter() - t_wall0
        tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(tw_t, src=0)
        wall_so_far = float(tw_t.item())
        score_reserve = (360.0 if not bool(args.dyn_eval) else 720.0) if raw_budget_s >= 7200.0 else (240.0 if raw_budget_s >= 2400.0 else 60.0)
        hard_wall_cap = max(60.0 * K, raw_budget_s - score_reserve)
        eff_target_wall = min(hard_wall_cap, float(args.target_train_wall)) if args.target_train_wall > 0.0 else hard_wall_cap
        post_reserve = (90.0 + 55.0 * K) if bool(args.dyn_eval) else (40.0 + 30.0 * K)
        total_train_budget = max(30.0 * K, eff_target_wall - wall_so_far - post_reserve)

        pmi_fitted = None
        if int(getattr(args, "pmi_init_rank", 0)) > 0:
            import lexical as LX
            min_d = min(int(sp.get("hidden", args.hidden)) for sp in raw_specs)
            eff_pmi_r = min(int(args.pmi_init_rank), max(0, min_d // 4))
            if eff_pmi_r > 0:
                if rank == 0:
                    try:
                        pmi_pairs = LX.sample_directed_pairs_from_corpus(
                            toks, offs, holdout_set, ctok.vocab_size, ctok.eos_id,
                            seed=args.seed + 8301, limit=2**21,
                        )
                        pmi_fitted, pmi_stats = LX.compute_pmi_svd_factors(
                            pmi_pairs, ctok.vocab_size, eff_pmi_r, seed=args.seed + 8301,
                        )
                        print(f"[pmi_init] {pmi_stats}", flush=True)
                    except Exception:
                        import traceback
                        traceback.print_exc()
                        pmi_fitted = None
                if use_ddp:
                    obj = [pmi_fitted]
                    dist.broadcast_object_list(obj, src=0)
                    pmi_fitted = obj[0]

        head_marginal_bias = None
        hm_mode = str(getattr(args, "head_marginal", "none"))
        if hm_mode != "none":
            if rank == 0:
                try:
                    t_hm0 = time.perf_counter()
                    V_hm = int(ctok.vocab_size)
                    eos_hm = int(ctok.eos_id)
                    af_dead_hm = 1.0 if anneal_min >= 0.999 else 0.25
                    af_src_hm = 1.0 if anneal_min >= 0.999 else 0.50
                    w_cat_256 = np.zeros(256, dtype=np.float64)
                    w_cat_20 = np.array([
                        af_dead_hm * args.w_tool,
                        anneal_min * args.w_sys,
                        anneal_min * args.w_user,
                        af_dead_hm * args.w_think,
                        anneal_min * w_reply,
                        anneal_min * w_tc_shell,
                        float(args.w_args),
                        float(args.w_args),
                        af_src_hm * args.w_copy_src,
                        0.0,
                        af_dead_hm * 0.30 * args.w_tool,
                        0.0,
                        anneal_min * 0.30 * args.w_user,
                        af_dead_hm * 0.20 * args.w_think,
                        anneal_min * 0.20 * w_reply,
                        anneal_min * 0.20 * w_tc_shell,
                        1.25 * float(args.w_args),
                        1.25 * float(args.w_args),
                        af_src_hm * 1.25 * args.w_copy_src,
                        0.0,
                    ], dtype=np.float64)
                    w_cat_256[:20] = w_cat_20
                    elig_docs = [d for d in range(len(offs)) if d not in holdout_set and float(p_inc[d]) > 0.0]
                    if not elig_docs:
                        elig_docs = [d for d in range(len(offs)) if d not in holdout_set]
                    n_ed = len(elig_docs)
                    if n_ed > 4096:
                        stride_hm = n_ed / 4096.0
                        elig_docs = [elig_docs[int(i * stride_hm)] for i in range(4096)]
                    cnt_hm = np.zeros(V_hm, dtype=np.float64)
                    n_tok_hm = 0
                    for d in elig_docs:
                        lo_d, hi_d = int(offs[d, 0]), int(offs[d, 1])
                        if hi_d - lo_d < 2:
                            continue
                        tk = toks[lo_d:hi_d]
                        t0_d = tk[:-1]
                        t1_d = tk[1:]
                        val_d = (t0_d != eos_hm) & (t1_d != eos_hm) & (t1_d < V_hm)
                        if not val_d.any():
                            continue
                        p_d = max(1e-6, float(p_inc[d]))
                        if hm_mode == "loss_weighted":
                            ct1_d = cats_mmap[lo_d + 1:hi_d][val_d]
                            cnt_hm += np.bincount(t1_d[val_d], weights=p_d * w_cat_256[ct1_d], minlength=V_hm)
                        else:
                            cnt_hm += np.bincount(t1_d[val_d], weights=np.full(int(val_d.sum()), p_d, dtype=np.float64), minlength=V_hm)
                        n_tok_hm += int(val_d.sum())
                    tot_mass_hm = float(cnt_hm.sum())
                    if tot_mass_hm > 0.0:
                        scale_hm = (float(args.head_marginal_mass) * float(V_hm)) / tot_mass_hm
                        b_hm = np.log(cnt_hm * scale_hm + 1.0)
                        b_hm = (b_hm - b_hm.mean()).astype(np.float32)
                        head_marginal_bias = b_hm
                    print(
                        f"[head_marginal] mode={hm_mode} mass={float(args.head_marginal_mass):.1f} "
                        f"docs={len(elig_docs)} toks={n_tok_hm} std={(float(head_marginal_bias.std()) if head_marginal_bias is not None else 0.0):.3f} "
                        f"wall={time.perf_counter()-t_hm0:.3f}s",
                        flush=True,
                    )
                except Exception:
                    import traceback
                    traceback.print_exc()
                    head_marginal_bias = None
            if use_ddp:
                hm_obj = [head_marginal_bias]
                dist.broadcast_object_list(hm_obj, src=0)
                head_marginal_bias = hm_obj[0]

        smoke_mode = 0 < args.max_steps <= 16
        shared = {
            "rank": rank, "world": world, "use_ddp": use_ddp, "device": device,
            "ctok": ctok, "toks": toks, "cats_mmap": cats_mmap, "offs": offs, "tagger": tagger,
            "shard_of": shard_of, "eff_shards": eff_shards, "sess_hashes": sess_hashes,
            "p_inc": p_inc, "p_inc_p1": p_inc_p1, "repo_ids": repo_ids, "holdout_set": holdout_set,
            "val_texts": val_texts, "train_probe_texts": train_probe_texts,
            "w_tc_shell": w_tc_shell, "w_reply": w_reply,
            "anneal_min": anneal_min, "smoke_mode": smoke_mode,
            "pmi_fitted": pmi_fitted,
            "head_marginal_bias": head_marginal_bias,
            "extra_builder": extra_builder,
            "extra_enabled": bool(args.extra_data),
        }
        helpers = {
            "GoldenEpochResampler": GoldenEpochResampler,
            "pack_epoch_sharded_bins": pack_epoch_sharded_bins,
            "StageLoader": StageLoader,
            "ExtraWindowMixer": ED.ExtraWindowMixer,
            "ToolCallMTPAdapter": ToolCallMTPAdapter,
            "clock_wsd_schedule": clock_wsd_schedule,
            "build_head_fisher_precond": build_head_fisher_precond,
            "calibrate_dynamic_eval": calibrate_dynamic_eval,
            "eval_static_val_bpb": _eval_static_val_bpb,
        }

        if rank == 0:
            print(
                f"[clock] raw_budget={raw_budget_s:.1f}s target_wall={args.target_train_wall:.1f}s "
                f"total_train_budget={total_train_budget:.1f}s K={K} fracs={[round(x, 3) for x in time_fracs]}",
                flush=True,
            )

        # 5. Train K members sequentially (freeing training buffers & saving weights between members!)
        member_mcfgs = []
        member_dyn_cfgs = []
        member_summaries = []
        member_weight_files = []
        member_fisher_files = []

        if K == 1:
            m_args = TM.build_member_args(args, raw_specs[0])
            model0, hf0, mcfg0, dyn0, sum0 = TM.train_one_member(
                0, str(raw_specs[0].get("name", "m0")), m_args,
                total_train_budget, int(args.max_steps), shared, helpers,
            )
            models_eval = [model0]
            head_fishers_eval = [hf0]
            member_mcfgs.append(mcfg0)
            member_dyn_cfgs.append(dyn0)
            member_summaries.append(sum0)
            if rank == 0:
                os.makedirs(args.out, exist_ok=True)
                torch.save(model0.state_dict(), os.path.join(args.out, "model.pt"))
                torch.save(hf0.cpu(), os.path.join(args.out, "head_fisher.pt"))
        else:
            for m_i, spec in enumerate(raw_specs):
                m_args = TM.build_member_args(args, spec)
                m_budget = total_train_budget * time_fracs[m_i]
                m_steps = max(1, int(round(args.max_steps * time_fracs[m_i]))) if args.max_steps > 0 else 0
                m_name = str(spec.get("name", f"m{m_i}"))
                model_m, hf_m, mcfg_m, dyn_m, sum_m = TM.train_one_member(
                    m_i, m_name, m_args, m_budget, m_steps, shared, helpers,
                )
                w_file = f"model_{m_i}.pt"
                hf_file = f"head_fisher_{m_i}.pt"
                if rank == 0:
                    os.makedirs(args.out, exist_ok=True)
                    torch.save(model_m.state_dict(), os.path.join(args.out, w_file))
                    torch.save(hf_m.cpu(), os.path.join(args.out, hf_file))
                member_mcfgs.append(mcfg_m)
                member_dyn_cfgs.append(dyn_m)
                member_summaries.append(sum_m)
                member_weight_files.append(w_file)
                member_fisher_files.append(hf_file)
                del model_m, hf_m
                import gc
                gc.collect()
                try:
                    torch._dynamo.reset()
                except Exception:
                    pass
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if use_ddp:
                dist.barrier()
            # Reload all K eval models in FP32 via meta-device materialization for ensemble calibration
            models_eval = []
            head_fishers_eval = []
            for m_i in range(K):
                sd_m = torch.load(os.path.join(args.out, member_weight_files[m_i]), map_location=device, weights_only=True)
                mm = M.load_member_from_state_dict(member_mcfgs[m_i], sd_m, device)
                if getattr(mm, "use_layout_rope", False):
                    mm.set_layout_lut(LY.token_layout(ctok))
                mm.eval()
                hff = torch.load(os.path.join(args.out, member_fisher_files[m_i]), map_location=device, weights_only=True)
                models_eval.append(mm)
                head_fishers_eval.append(hff)

        span_fns = (assistant_spans, tool_call_spans, tool_args_spans, span_bytes, model_output_mask)
        T_final = int(args.seq_len)

        # 6. Pure-static ensemble probability-space + Hybrid Linear/PoE calibration (K >= 2)
        ens_weights, ens_temps, ens_info = EC.calibrate_ensemble_weights(
            models_eval, ctok, fit_texts, val_texts, head_fishers_eval, member_dyn_cfgs,
            seq_len=T_final, device=device, rank=rank, world=world, use_ddp=use_ddp,
            span_fns=span_fns, smoke_mode=smoke_mode,
        )
        ens_beta_geo = float(ens_info.get("beta_geo", 0.0))

        # 7. Save config.json and run FULL end-to-end deployed M.load() causality + statelessness check!
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            t_clock_tot = float(clock.total())
            tot_steps = sum(s["steps"] for s in member_summaries)
            tot_toks = sum(s["total_tokens"] for s in member_summaries)

            if K == 1:
                cfg_out = {
                    "model": member_mcfgs[0],
                    "tokenizer_path": tok_src_path,
                    "dyn_eval": member_dyn_cfgs[0],
                    "train_summary": {
                        "k_members": 1,
                        "steps": tot_steps,
                        "total_tokens": int(tot_toks),
                        "clock_s": round(t_clock_tot, 3),
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "members": member_summaries,
                        "selection": sel_stats,
                        "extra_data": {
                            "report": extra_report,
                            "stats": (extra_builder.stats_copy() if extra_builder is not None else None),
                        },
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                    },
                }
            else:
                cfg_out = {
                    "model": member_mcfgs[0],
                    "tokenizer_path": tok_src_path,
                    "ensemble": [
                        {
                            "model": member_mcfgs[i],
                            "model_file": member_weight_files[i],
                            "head_fisher_file": member_fisher_files[i],
                            "dyn_eval": member_dyn_cfgs[i],
                            "weight": float(ens_weights[i]),
                            "temp": float(ens_temps[i]),
                        }
                        for i in range(K)
                    ],
                    "ens_beta_geo": float(ens_beta_geo),
                    "train_summary": {
                        "k_members": K,
                        "steps": tot_steps,
                        "total_tokens": int(tot_toks),
                        "clock_s": round(t_clock_tot, 3),
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "members": member_summaries,
                        "ensemble_calibration": ens_info,
                        "selection": sel_stats,
                        "extra_data": {
                            "report": extra_report,
                            "stats": (extra_builder.stats_copy() if extra_builder is not None else None),
                        },
                        "probe_counts": [int(x) for x in probe_counts.tolist()],
                    },
                }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)

            w_dep = M.load(args.out, device)
            cau_dep, st_dep = verify_wrapper_causality(w_dep, ctok, T_final, chunk_hint=args.dyn_chunk)
            print(f"[verify_deployed] causal={cau_dep:.3e} stateless={st_dep:.3e}", flush=True)
            assert math.isfinite(cau_dep) and cau_dep <= 1e-4 and math.isfinite(st_dep) and st_dep <= 1e-5, (
                f"Deployed causality/statelessness check failed: causal={cau_dep} stateless={st_dep}"
            )
            print(
                f"[done] K={K} steps={tot_steps} toks={tot_toks/1e9:.3f}B clock={t_clock_tot:.2f}s "
                f"wall={time.perf_counter()-t_wall0:.1f}s ens={ens_info}",
                flush=True,
            )
        _run_ok = True
    finally:
        if device.type == "cuda":
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        if extra_builder is not None:
            try:
                extra_builder.stop(timeout=10.0)
            except Exception:
                pass
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        _cleanup_retok_dir(retok_tmp_dir, rank)
        if extra_owned_dir is not None:
            _cleanup_retok_dir(extra_owned_dir, rank)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()
