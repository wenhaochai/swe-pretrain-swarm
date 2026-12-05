"""Main Line v2 baseline submission (`v1_130m`): frozen Inkling 2 Mini 130M recipe with `FRAC` knob.

    torchrun --standalone --nproc_per_node=8 train.py --data /data --out /out --seed 0 [--frac 0.1]

Exact frozen Main Line v1 130M recipe packaged as a standard `nanotb.judge --mode speedrun` submission
reading ONLY sandbox mounts (`--data/train`, `--data/train/extra/*`, `--data/tokenizer`):
  - Model: 12-layer Inkling 2 Mini (`hidden=512`, `inter=576`, `heads=8`, `kv_heads=2`, `head_dim=64`,
    `qk_l2_clip=16.0`, `5:1` sliding-1024 : full-32K attention at L3 & L9, `BlockAttnRes` every 3 layers,
    `SmearGate`, `SublayerScale(2.0, 0.5)`, `56,341,505` total / `22,787,073` non-embedding params).
  - Kernels (`data_ref` v2): `inkling_attn_fused` (`SPLIT_FAR=True`, `BIAS_MODE="hyb"`), `inkling_attnres_v2`,
    `inkling_static_sconv`, `inkling_sconv`, `inkling_ckpt`, SM90 396-CTA `FusedDenseBF16CE`.
  - Data & Objective: deterministic `SystemBodyMacro + IsoHomoCopyTikTok` (`V=32,768`, `seed=0`), compile-away
    4-channel `DualSurface` folded on save, 9-category `ToolArgsTokenTagger` role/copy loss weights, context-only
    `HomoConj-CE`, detached `<tool_call>` `TF-MTP-{2,3}`, `head_drop=0.03` annealed after `0.82`.
  - Optimizer & Schedule: ZeRO-1 `ShardedInklingMuonH` (`RowEq-AdamH=0.15`, `emb_wd=0.04`), `B=16`, `T=32,768`
    (`524,288` tok/step, `micro=2`), `lr_mult=0.90`, step-based Linear WSD (`wsd_decay=0.78`, `min_lr_frac=0.015`,
    `mom_cooldown=True`) compressed to `total_steps = stream.n // B` over the first `FRAC` of the 1-epoch all-data
    session order (`perm = np.random.default_rng(seed).permutation(N_sess)`).
"""
from __future__ import annotations

import atexit
import os
import shutil
import tempfile

_EARLY_RANK = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
_SHARED_TMP = f"/tmp/nanotb_tmp_{os.getuid()}"
_JIT_ROOT = f"/tmp/nanotb_a4_{os.getuid()}_p{os.getpid()}_r{_EARLY_RANK}"
os.makedirs(_SHARED_TMP, mode=0o755, exist_ok=True)
for _jit_sub in ("triton", "inductor", "torch_ext"):
    os.makedirs(f"{_JIT_ROOT}/{_jit_sub}", mode=0o755, exist_ok=True)
# Unconditionally override judge noexec TMPDIR/TORCHINDUCTOR_CACHE_DIR before importing torch/triton
# to prevent PyTorch 2.10 Inductor header_CxxBuild PermissionError (EPERM) on /workspace/out/judge/*/tmp.
os.environ["TRITON_CACHE_DIR"] = f"{_JIT_ROOT}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_JIT_ROOT}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_JIT_ROOT}/torch_ext"
os.environ["_NANOTB_A4_JIT_PID"] = str(os.getpid())
os.environ["TMPDIR"] = _SHARED_TMP
os.environ["TEMP"] = _SHARED_TMP
os.environ["TMP"] = _SHARED_TMP
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
tempfile.tempdir = _SHARED_TMP
atexit.register(shutil.rmtree, _JIT_ROOT, True)

# Primary Main Line v2 ablation knob: fraction of the 1-epoch all-data session order (`0 < FRAC <= 1.0`).
# Default `FRAC = 0.1` (~11,994 steps, ~6.29B CopyTikTok tokens, ~1.4 h on 8xH100).
FRAC = float(os.environ.get("V2_FRAC", "0.1"))

import argparse
import copy
import datetime
import gc
import json
import math
import queue
import statistics
import sys
import threading
import time
import traceback
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    import torch._inductor.config as _ind_cfg
    _ind_cfg.cpp_cache_precompile_headers = False
except Exception:
    pass

_A4_SUMMARY_LINES: list[str] = []
_A4_SUMMARY_PRINTED = False


def _record_a4_line(line: str) -> None:
    _A4_SUMMARY_LINES.append(line)


def _emit_a4_final_summary(force: bool = False) -> None:
    global _A4_SUMMARY_PRINTED
    if _A4_SUMMARY_PRINTED and not force:
        return
    if not _A4_SUMMARY_LINES:
        return
    _A4_SUMMARY_PRINTED = True
    print("[a4_final_summary_begin]", flush=True)
    for ln in _A4_SUMMARY_LINES:
        print(ln, flush=True)
    print("[a4_final_summary_end]", flush=True)


if _EARLY_RANK == 0:
    atexit.register(_emit_a4_final_summary)

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
import cuda_kernels as CK
import data_prep as DP
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import kprof as KP
import lexical as LEX
import model as M
import optim_zero1 as OZ
try:
    import sr71_sconv_res
except ImportError:
    sr71_sconv_res = None
try:
    import sr24_dyn_sconv
except ImportError:
    sr24_dyn_sconv = None
try:
    import sr35_static_sconv_kv
except ImportError:
    sr35_static_sconv_kv = None


def _select_a4_part_ac_cuda(device, rank: int, world: int, hidden_c: int, kv_c: int, n_micro_tok: int, log_fn=None) -> int:
    """Collective-safe startup selection for Area A4 Part A (`sr71_sconv_res`) and Part C (`sr35_static_sconv_kv`).
    Propagates any rank-0 selector failure across all ranks via `RuntimeError` (#dbc99fe #25 item 4)."""
    smoke_12b = os.environ.get("NANOTB_SMOKE") == "1" and int(hidden_c) == 512 and int(kv_c) == 128
    if sr71_sconv_res is not None and hasattr(sr71_sconv_res, "select_res_fwd_impl"):
        objf = [{}, [], ""]
        if rank == 0:
            try:
                chf, lnf = sr71_sconv_res.select_res_fwd_impl(device, [int(hidden_c)], N=int(n_micro_tok), iters=20)
                if smoke_12b:
                    chf_12b, lnf_12b = sr71_sconv_res.select_res_fwd_impl(device, [2048], N=32768, iters=20)
                    chf = {**(chf or {}), **(chf_12b or {})}
                    lnf = [*(lnf or []), *(lnf_12b or [])]
                objf = [chf or {}, lnf or [], ""]
            except BaseException as e:
                traceback.print_exc()
                objf = [{}, [], f"[res_fwd] select raised {type(e).__name__}: {e}"]
        if world > 1:
            dist.broadcast_object_list(objf, src=0)
        if objf[2]:
            raise RuntimeError(objf[2])
        sr71_sconv_res.RES_FWD_IMPL.clear()
        sr71_sconv_res.RES_FWD_IMPL.update(objf[0] or {})
        if rank == 0:
            for ln in objf[1]:
                print(ln, flush=True)
                KP.note(ln)
                if log_fn is not None:
                    log_fn(ln)

    g2_level = 0
    if sr71_sconv_res is not None and hasattr(sr71_sconv_res, "select_res_bwd_impl"):
        obj2 = [{}, [], ""]
        if rank == 0:
            try:
                ch2, ln2 = sr71_sconv_res.select_res_bwd_impl(device, [int(hidden_c)], N=int(n_micro_tok), iters=20)
                if smoke_12b:
                    ch2_12b, ln2_12b = sr71_sconv_res.select_res_bwd_impl(device, [2048], N=32768, iters=20)
                    ch2 = {**(ch2 or {}), **(ch2_12b or {})}
                    ln2 = [*(ln2 or []), *(ln2_12b or [])]
                obj2 = [ch2 or {}, ln2 or [], ""]
            except BaseException as e:
                traceback.print_exc()
                obj2 = [{}, [], f"[res_bwd] select raised {type(e).__name__}: {e}"]
        if world > 1:
            dist.broadcast_object_list(obj2, src=0)
        if obj2[2]:
            raise RuntimeError(obj2[2])
        sr71_sconv_res.RES_BWD_IMPL.clear()
        sr71_sconv_res.RES_BWD_IMPL.update(obj2[0] or {})
        if rank == 0:
            for ln in obj2[1]:
                print(ln, flush=True)
                KP.note(ln)
                if log_fn is not None:
                    log_fn(ln)
        if int(hidden_c) in sr71_sconv_res.RES_BWD_IMPL:
            g2_level = 1

    if g2_level >= 1 and sr71_sconv_res is not None and hasattr(sr71_sconv_res, "select_res3_bwd_impl"):
        obj3 = [{}, [], ""]
        if rank == 0:
            try:
                ch3, ln3 = sr71_sconv_res.select_res3_bwd_impl(device, [int(hidden_c)], N=int(n_micro_tok), iters=20)
                if smoke_12b:
                    ch3_12b, ln3_12b = sr71_sconv_res.select_res3_bwd_impl(device, [2048], N=32768, iters=20)
                    ch3 = {**(ch3 or {}), **(ch3_12b or {})}
                    ln3 = [*(ln3 or []), *(ln3_12b or [])]
                obj3 = [ch3 or {}, ln3 or [], ""]
            except BaseException as e:
                traceback.print_exc()
                obj3 = [{}, [], f"[res3_bwd] select raised {type(e).__name__}: {e}"]
        if world > 1:
            dist.broadcast_object_list(obj3, src=0)
        if obj3[2]:
            raise RuntimeError(obj3[2])
        sr71_sconv_res.RES3_BWD_IMPL.clear()
        sr71_sconv_res.RES3_BWD_IMPL.update(obj3[0] or {})
        if rank == 0:
            for ln in obj3[1]:
                print(ln, flush=True)
                KP.note(ln)
                if log_fn is not None:
                    log_fn(ln)
        if int(hidden_c) in sr71_sconv_res.RES3_BWD_IMPL:
            g2_level = 2

    if g2_level >= 2 and sr71_sconv_res is not None and hasattr(sr71_sconv_res, "check_res4_bwd"):
        obj4 = [[], [], ""]
        if rank == 0:
            try:
                ok4, ln4 = sr71_sconv_res.check_res4_bwd(device, [int(hidden_c)], N=int(n_micro_tok))
                if smoke_12b:
                    ok4_12b, ln4_12b = sr71_sconv_res.check_res4_bwd(device, [2048], N=32768)
                    ok4 = [*(ok4 or []), *(ok4_12b or [])]
                    ln4 = [*(ln4 or []), *(ln4_12b or [])]
                obj4 = [list(ok4 or []), list(ln4 or []), ""]
            except BaseException as e:
                traceback.print_exc()
                obj4 = [[], [], f"[res4_bwd] check raised {type(e).__name__}: {e}"]
        if world > 1:
            dist.broadcast_object_list(obj4, src=0)
        if obj4[2]:
            raise RuntimeError(obj4[2])
        if rank == 0:
            for ln in obj4[1]:
                print(ln, flush=True)
                KP.note(ln)
                if log_fn is not None:
                    log_fn(ln)
        if int(hidden_c) in (obj4[0] or []):
            g2_level = 3

    if g2_level >= 3 and sr71_sconv_res is not None and hasattr(sr71_sconv_res, "check_scale3"):
        obj5 = [[], [], ""]
        if rank == 0:
            try:
                ok5, ln5 = sr71_sconv_res.check_scale3(device, [int(hidden_c)], N=int(n_micro_tok))
                if smoke_12b:
                    ok5_12b, ln5_12b = sr71_sconv_res.check_scale3(device, [2048], N=32768)
                    ok5 = [*(ok5 or []), *(ok5_12b or [])]
                    ln5 = [*(ln5 or []), *(ln5_12b or [])]
                obj5 = [list(ok5 or []), list(ln5 or []), ""]
            except BaseException as e:
                traceback.print_exc()
                obj5 = [[], [], f"[scale3] check raised {type(e).__name__}: {e}"]
        if world > 1:
            dist.broadcast_object_list(obj5, src=0)
        if obj5[2]:
            raise RuntimeError(obj5[2])
        if rank == 0:
            for ln in obj5[1]:
                print(ln, flush=True)
                KP.note(ln)
                if log_fn is not None:
                    log_fn(ln)
        if int(hidden_c) in (obj5[0] or []):
            g2_level = 4

    if sr35_static_sconv_kv is not None and hasattr(sr35_static_sconv_kv, "select_kv_impl"):
        smoke_extra = os.environ.get("NANOTB_SMOKE") == "1" and int(hidden_c) == 512 and int(kv_c) == 128
        kv_shapes = [(int(n_micro_tok), int(kv_c), int(hidden_c))]
        if smoke_extra:
            kv_shapes = [
                (65536, 256, 768),
                (32768, 256, 1024),
                (32768, 512, 2048),
                (int(n_micro_tok), int(kv_c), int(hidden_c)),
            ]
        kv_obj = [{}, {}, {}, [], ""]
        if rank == 0:
            try:
                f_map, b_map, pk_map, kv_lines = {}, {}, {}, []
                for n_s, c_s, d_s in kv_shapes:
                    f_kv, b_kv, kv_t = sr35_static_sconv_kv.select_kv_impl(n_s, c_s, device=device, warmup=6, iters=25, D=d_s)
                    f_us = kv_t["fwd"].get(f_kv, float("nan"))
                    b_us = kv_t["bwd"].get(b_kv, float("nan"))
                    e2e = kv_t.get("e2e", {})
                    use_pk = bool(e2e.get("packed", 1.0) > 0.5) if e2e else True
                    f_map[(n_s, c_s)] = f_kv
                    b_map[(n_s, c_s)] = b_kv
                    pk_map[(c_s, d_s)] = use_pk
                    msg = f"[sconv_kv] N={n_s} D={d_s} C_kv={c_s} fwd={f_kv}({f_us:.1f}us) bwd={b_kv}({b_us:.1f}us)"
                    if e2e:
                        msg += f" e2e_unp={e2e['unpacked_us']:.1f}us e2e_pk={e2e['packed_us']:.1f}us pk_rel_f32={e2e['pk_rel_f32']:.2e} packed={'ON' if use_pk else 'OFF'}"
                    kv_lines.append(msg)
                kv_obj = [f_map, b_map, pk_map, kv_lines, ""]
            except BaseException as e:
                traceback.print_exc()
                kv_obj = [{}, {}, {}, [], f"[sconv_kv] select_kv_impl raised {type(e).__name__}: {e}"]
        if world > 1:
            dist.broadcast_object_list(kv_obj, src=0)
        if kv_obj[4]:
            raise RuntimeError(kv_obj[4])
        for (n_s, c_s), f_kv in (kv_obj[0] or {}).items():
            sr35_static_sconv_kv.FWD_KV_BY_NC[(n_s, c_s)] = f_kv
            sr35_static_sconv_kv.FWD_KV_BY_C[c_s] = f_kv
            sr35_static_sconv_kv.FWD_KV_IMPL = f_kv
        for (n_s, c_s), b_kv in (kv_obj[1] or {}).items():
            sr35_static_sconv_kv.BWD_KV_BY_NC[(n_s, c_s)] = b_kv
            sr35_static_sconv_kv.BWD_KV_BY_C[c_s] = b_kv
            sr35_static_sconv_kv.BWD_KV_IMPL = b_kv
        for (c_s, d_s), use_pk in (kv_obj[2] or {}).items():
            sr35_static_sconv_kv.PACKED_KV_BY_CD[(c_s, d_s)] = bool(use_pk)
            sr35_static_sconv_kv.PACKED_KV_BY_C[c_s] = bool(use_pk)
        if rank == 0:
            for msg in (kv_obj[3] or []):
                print(msg, flush=True)
                KP.note(msg)
                if log_fn is not None:
                    log_fn(msg)
    return g2_level


def _set_a4_joint_mode(mode_val: int, g2_level: int = 4) -> None:
    """Toggle all 3 Area A4 parts between Rule-12 starting stack (`mode_val=0`) and unified A4 (`mode_val=1`)."""
    M.set_a4_enabled(bool(mode_val != 0), g2_level=int(g2_level))

LADDER_CONFIGS = {
    "130m": dict(layers=12, hidden=512,  inter=576,  heads=8,  kv_heads=2, head_dim=64,  qk_l2_clip=16.0,               batch=16, micro=2, act_ckpt=0),
    "300m": dict(layers=12, hidden=768,  inter=2688, heads=12, kv_heads=4, head_dim=64,  qk_l2_clip=16.0,               batch=16, micro=2, act_ckpt=0),
    "520m": dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64,  qk_l2_clip=16.0,               batch=32, micro=1, act_ckpt=0),
    "1_2b": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=1),
}
LADDER_DYN_SHAPES = [
    (65536, 2, 64, 512),   # 130M
    (65536, 4, 64, 768),   # 300M
    (32768, 4, 64, 1024),  # 520M
    (32768, 4, 128, 2048), # 1.2B
]


def _load_kernel_run_cfg() -> dict:
    p = os.path.join(HERE, "kernel_run.json")
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    return {}


def _dyn_sconv_grad_check(model, ids_bl, eos_id, device, g2_level: int = 3) -> str:
    """Single-microbatch hidden fwd+bwd parity check: stock(0) vs stock(0) vs unified Area A4(1)."""
    try:
        ids_2d = ids_bl[:1]
        cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
        ids_1d = ids_2d.reshape(-1)
        params = [p for p in model.parameters() if p.requires_grad]
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        rng = torch.cuda.get_rng_state(device)
        g_cot = torch.Generator(device=device).manual_seed(4242)

        def _cmp(ha, ga, hb, gb):
            h_diff = int((ha != hb).sum().item())
            h_rel = ((ha.float() - hb.float()).abs().max() / ha.float().abs().max().clamp_min(1e-30)).item()
            nbad, worst, wname = 0, 0.0, ""
            for n, x, y in zip(names, ga, gb):
                if x is None and y is None:
                    continue
                if x is None or y is None or not torch.equal(x, y):
                    nbad += 1
                    d = float("inf") if (x is None or y is None) else (
                        (x.float() - y.float()).abs().max() / x.float().abs().max().clamp_min(1e-30)
                    ).item()
                    if d > worst:
                        worst, wname = d, n
            return h_diff, h_rel, nbad, worst, wname

        _set_a4_joint_mode(0, g2_level)
        torch.cuda.set_rng_state(rng, device)
        h0 = model.hidden(ids_1d, cu, mx)
        cot = torch.randn(h0.shape, generator=g_cot, device=device, dtype=torch.float32)
        g0 = torch.autograd.grad((h0.float() * cot).sum(), params, allow_unused=True)
        h_ref = h0.detach().clone()
        g_ref = [None if g is None else g.detach().clone() for g in g0]
        del h0, g0

        torch.cuda.set_rng_state(rng, device)
        h_a = model.hidden(ids_1d, cu, mx)
        g_a = torch.autograd.grad((h_a.float() * cot).sum(), params, allow_unused=True)
        hd0, hr0, n0, w0, m0 = _cmp(h_ref, g_ref, h_a.detach(), g_a)
        del h_a, g_a

        _set_a4_joint_mode(1, g2_level)
        torch.cuda.set_rng_state(rng, device)
        h_b = model.hidden(ids_1d, cu, mx)
        g_b = torch.autograd.grad((h_b.float() * cot).sum(), params, allow_unused=True)
        hd1, hr1, n1, w1, m1 = _cmp(h_ref, g_ref, h_b.detach(), g_b)
        del h_b, g_b, h_ref, g_ref, cot

        return (
            f"params={len(params)} | 0v0: h_diff={hd0}(rel={hr0:.2e}) grad_diff={n0}(max_rel={w0:.2e} {m0}) | "
            f"0v1: h_diff={hd1}(rel={hr1:.2e}) grad_diff={n1}(max_rel={w1:.2e} {m1})"
        )
    except Exception as e:
        traceback.print_exc()
        return f"grad_check_error: {type(e).__name__}: {str(e)[:160]}"
    finally:
        _set_a4_joint_mode(1, g2_level)

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=FRAC, help="Fraction of 1-epoch all-data session order (0 < frac <= 1)")
    ap.add_argument("--lr_mult", type=float, default=0.90)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--inter", type=int, default=576)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv_heads", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--qk_l2_clip", type=float, default=16.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--act_ckpt", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--wall_reserve_s", type=float, default=90.0)
    ap.add_argument(
        "--kernel_set",
        default="auto",
        choices=["auto", "gd_joint_opt", "v2_base"],
        help="Kernel set switch: 'auto' uses M.SIZE_KERNEL_SET['130m'] (default 'gd_joint_opt'); 'v2_base' selects legacy set.",
    )
    ap.add_argument("--shape", default="", choices=["", "130m", "300m", "520m", "1_2b"])
    ap.add_argument("--extra_shapes", default="")
    ap.add_argument("--ref_steps", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--bench_all_shapes", type=int, default=0)
    args = ap.parse_args()

    # Apply optional kernel_run.json + ladder shape defaults only on full-seq runs (not CPU preflight --seq_len 1024)
    cli_flags = {tok.split("=", 1)[0] for tok in sys.argv[1:] if tok.startswith("--")}
    kcfg = _load_kernel_run_cfg() if int(args.seq_len) == 32768 else {}
    for k in ("shape", "extra_shapes", "ref_steps", "max_steps", "bench_all_shapes", "log_every"):
        if f"--{k}" not in cli_flags and k in kcfg:
            v = kcfg[k]
            if k == "extra_shapes" and isinstance(v, list):
                v = ",".join(str(x) for x in v)
            setattr(args, k, v)
    shape_key = str(args.shape).strip()
    if shape_key in LADDER_CONFIGS:
        for k, v in LADDER_CONFIGS[shape_key].items():
            if f"--{k}" not in cli_flags:
                setattr(args, k, v)
    return args


def build_model_config(args, ctok: M.CopyTikTok) -> dict:
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    L = int(args.layers)
    loop_start = min(3, max(0, L - 1))
    return dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        eot_id=eot_id,
        layers=L,
        hidden=int(args.hidden),
        inter=int(args.inter),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=int(args.head_dim),
        qk_l2_clip_threshold=float(args.qk_l2_clip),
        seq_len=int(args.seq_len),
        sliding_window_size=1024,
        d_rel=16,
        rel_extent=1024,
        sconv_kernel_size=4,
        loop_start=loop_start,
        loop_end=L,
        loop_num_passes=1,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=bool(args.act_ckpt),
        full_attn_every=6,
        full_attn_offset=3,
        use_split_band=True,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        attn_out_scale_init=2.0,
        mlp_out_scale_init=0.5,
        emb_drop=0.0,
    )


class InklingLoader:
    """Background prefetch loader: Levanter linear window permutation `(a * i + b) % n`, slice `[rank*bl : (rank+1)*bl]`."""

    def __init__(self, stream: DP.FracInklingStream, B: int, rank: int, world: int, data_seed: int, start_step: int, pin: bool = True):
        self.st = stream
        self.n = stream.n
        rng = np.random.default_rng(data_seed)
        if self.n == 1:
            self.a, self.b = 1, 0
        else:
            while True:
                a = int(rng.integers(1, self.n))
                if math.gcd(a, self.n) == 1:
                    break
            self.a, self.b = a, int(rng.integers(0, self.n))
        self.B = int(B)
        self.bl = self.B // int(world)
        self.lo = int(rank) * self.bl
        self.pin = bool(pin)
        self.q: queue.Queue = queue.Queue(maxsize=3)
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, args=(int(start_step),), daemon=True)
        self._thr.start()

    def wid(self, i: int) -> int:
        return (self.a * (i % self.n) + self.b) % self.n

    def _run(self, start_s: int):
        s = start_s
        while not self._stop.is_set():
            pairs = [self.st.window(self.wid(s * self.B + j)) for j in range(self.lo, self.lo + self.bl)]
            ids = torch.from_numpy(np.stack([p[0] for p in pairs]))
            cats = torch.from_numpy(np.stack([p[1] for p in pairs]))
            if self.pin:
                ids = ids.pin_memory()
                cats = cats.pin_memory()
            while not self._stop.is_set():
                try:
                    self.q.put((ids, cats), timeout=0.2)
                    break
                except queue.Full:
                    continue
            s += 1

    def next(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        ids, cats = self.q.get()
        return ids.to(device, non_blocking=self.pin), cats.to(device, non_blocking=self.pin)

    def stop(self):
        self._stop.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        if self._thr.is_alive():
            self._thr.join(timeout=5.0)


class _MTPHorizonHead(torch.nn.Module):
    def __init__(self, d: int, n_ctx_toks: int = 1, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.eps = float(eps)
        in_d = self.d * (1 + int(n_ctx_toks))
        mid = max(256, self.d // 2)
        self.ln_h = torch.nn.Parameter(torch.ones(self.d))
        self.w_gate = torch.nn.Linear(in_d, mid, bias=False)
        self.w_cand = torch.nn.Linear(in_d, mid, bias=False)
        self.w_proj = torch.nn.Linear(mid, self.d, bias=False)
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


def step_wsd_schedule(
    step_1idx: int,
    total_steps: int,
    peak_lr: float,
    warmup_steps: int,
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.60,
    anneal_min: float = 0.15,
    mom_cooldown: bool = True,
):
    t_frac = min(1.0, max(0.0, (float(step_1idx) - 0.5) / float(max(1, total_steps))))
    warm = min(1.0, float(step_1idx) / float(max(1, warmup_steps)))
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
    return t_frac, lr, af, mom_cd_frac


def compute_aux_schedules(t_frac: float, has_conj_vocab: bool, use_mtp: bool, anneal_min: float = 0.15):
    anneal_start = 0.60
    anneal_min_dead = 0.15
    anneal_min_src = max(0.50, float(anneal_min))
    stage1_end = 0.12
    stage2_end = 0.65

    if t_frac <= anneal_start:
        af_dead = 1.0
        af_src = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
        af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

    p_cal = min(1.0, max(0.0, (t_frac - stage2_end) / 0.20))
    w6_cur = (1.0 - p_cal) * 1.24 + p_cal * 1.00
    w7_cur = (1.0 - p_cal) * 0.96 + p_cal * 1.00

    if t_frac >= stage2_end:
        stg12_scale = 0.0
    elif t_frac <= stage1_end:
        stg12_scale = 1.0
    else:
        stg12_scale = 1.0 - (t_frac - stage1_end) / max(1e-6, stage2_end - stage1_end)

    beta_conj = (0.10 * stg12_scale) if has_conj_vocab else 0.0
    lam2 = (0.12 * stg12_scale) if use_mtp else 0.0
    lam3 = (0.06 * stg12_scale) if use_mtp else 0.0
    head_drop = 0.03 * (1.0 if t_frac <= 0.82 else max(0.0, 1.0 - (t_frac - 0.82) / 0.18))
    return af_dead, af_src, w6_cur, w7_cur, beta_conj, lam2, lam3, head_drop


def save_submission_checkpoint(
    out_dir: str,
    rank: int,
    world: int,
    opt: OZ.ShardedInklingMuonH,
    mcfg: dict,
    meta_dict: dict,
):
    """Exports Spec 8.2 checkpoint (`model.pt` with folded DualSurface + `config.json`) into `out_dir`."""
    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)
    save_err = [0, ""]
    if rank == 0:
        try:
            assert folded_sd is not None
            os.makedirs(out_dir, exist_ok=True)
            tmp_pt = os.path.join(out_dir, "model.pt.tmp")
            torch.save(folded_sd, tmp_pt)
            os.replace(tmp_pt, os.path.join(out_dir, "model.pt"))

            cfg_export = dict(mcfg)
            cfg_export["checkpoint_loop"] = False
            cfg_export["seq_len"] = max(32768, int(mcfg["seq_len"]))
            tmp_cfg = os.path.join(out_dir, "config.json.tmp")
            with open(tmp_cfg, "w", encoding="utf-8") as f:
                json.dump({"model": cfg_export, "meta": meta_dict}, f, indent=2)
            os.replace(tmp_cfg, os.path.join(out_dir, "config.json"))
        except BaseException as exc:
            traceback.print_exc()
            save_err = [1, f"{type(exc).__name__}: {exc}"]
    if world > 1:
        dist.broadcast_object_list(save_err, src=0)
    if save_err[0] != 0:
        raise RuntimeError(f"save_submission_checkpoint failed on rank 0: {save_err[1]}")


def main():
    t_proc0 = time.perf_counter()
    args = parse()
    use_cuda = torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"
    use_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if use_ddp:
        dist.init_process_group(backend, timeout=datetime.timedelta(minutes=30))
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
    local = int(os.environ.get("LOCAL_RANK", 0))
    if use_cuda:
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch._dynamo.config.cache_size_limit = 256
        if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
            torch._dynamo.config.accumulated_cache_size_limit = 512
    else:
        device = torch.device("cpu")

    T = int(args.seq_len)
    B = max(world, int(args.batch))
    if B % world != 0:
        B = ((B + world - 1) // world) * world
    bl = B // world
    micro = min(bl, max(1, int(args.micro)))
    while bl % micro != 0 and micro > 1:
        micro -= 1
    n_micro = bl // micro
    N_micro = micro * T

    tmp_store_dir = None
    stream = None
    loader = None
    logf = None
    try:
        ctok, ctok_path, stream, tmp_store_dir, prep_info = DP.build_sandbox_frac_store(
            data_dir=args.data,
            out_dir=args.out,
            seed=args.seed,
            frac=float(args.frac),
            T=T,
            B=B,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            is_cpu_only=(device.type == "cpu"),
        )
        eos_id = int(ctok.eos_id)
        phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)

        raw_shape = (args.shape or "130m").strip().lower().replace(".", "_")
        size_key = raw_shape if raw_shape in M.SIZE_KERNEL_SET else "130m"
        kernel_set = M.configure_kernel_set(args.kernel_set, size=size_key)
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set != "v2_base")
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
        if sr71_sconv_res is not None:
            sr71_sconv_res.patch(M)
        if sr24_dyn_sconv is not None:
            sr24_dyn_sconv.patch(M)
        sconv_bwd_choice = {}
        dyn_fwd_choice = {}
        dyn_bwd_choice = {}
        g2_level_main = 4
        if device.type == "cuda":
            if kernel_set != "v2_base" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                cs_list = sorted({int(args.hidden), int(args.kv_heads) * int(args.head_dim), *([2048] if os.environ.get("NANOTB_SMOKE") == "1" else [])})
                obj = [{}, [], ""]
                if rank == 0:
                    try:
                        ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                        obj = [ch, ln, ""]
                    except BaseException as e:
                        traceback.print_exc()
                        obj = [{}, [], f"[static_sconv] select_bwd_impl raised {type(e).__name__}: {e}"]
                if world > 1:
                    dist.broadcast_object_list(obj, src=0)
                if obj[2]:
                    raise RuntimeError(obj[2])
                sconv_bwd_choice, sconv_bwd_lines = obj[0], obj[1]
                inkling_static_sconv.BWD_IMPL.clear()
                inkling_static_sconv.BWD_IMPL.update(sconv_bwd_choice)
                if rank == 0:
                    for line in sconv_bwd_lines:
                        print(line, flush=True)
                g2_level_main = _select_a4_part_ac_cuda(
                    device, rank, world, int(args.hidden), int(args.kv_heads) * int(args.head_dim), N_micro, _record_a4_line
                )
            else:
                inkling_static_sconv.BWD_IMPL.clear()
                g2_level_main = 0
            if sr24_dyn_sconv is not None and hasattr(sr24_dyn_sconv, "select_impl"):
                cur_dyn_shape = (int(N_micro), int(args.kv_heads), int(args.head_dim), int(args.hidden))
                if args.bench_all_shapes or os.environ.get("NANOTB_SMOKE") == "1":
                    dyn_shapes = list(LADDER_DYN_SHAPES)
                    if cur_dyn_shape not in dyn_shapes:
                        dyn_shapes.append(cur_dyn_shape)
                else:
                    dyn_shapes = [cur_dyn_shape]
                d_obj = [{}, {}, [], ""]
                if rank == 0:
                    try:
                        f_ch, b_ch, d_ln = sr24_dyn_sconv.select_impl(device, dyn_shapes, N=N_micro, iters=25)
                        d_obj = [f_ch, b_ch, d_ln, ""]
                    except BaseException as e:
                        traceback.print_exc()
                        d_obj = [{}, {}, [], f"[dyn_sconv] select_impl raised {type(e).__name__}: {e}"]
                if world > 1:
                    dist.broadcast_object_list(d_obj, src=0)
                if d_obj[3]:
                    raise RuntimeError(d_obj[3])
                dyn_fwd_choice, dyn_bwd_choice, dyn_lines = d_obj[0], d_obj[1], d_obj[2]
                sr24_dyn_sconv.FWD_IMPL.clear()
                sr24_dyn_sconv.FWD_IMPL.update(dyn_fwd_choice)
                sr24_dyn_sconv.BWD_IMPL.clear()
                sr24_dyn_sconv.BWD_IMPL.update(dyn_bwd_choice)
                if rank == 0:
                    for line in dyn_lines:
                        print(line, flush=True)
                        KP.note(line)
                        _record_a4_line(line)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        _set_a4_joint_mode(1 if kernel_set != "v2_base" else 0, g2_level_main)
        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        total_steps = max(1, stream.n // B)
        mcfg = build_model_config(args, ctok)
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)

        surf_specials = (
            *ctok.special_tokens.values(),
            *getattr(ctok, "system_bodies", {}).values(),
            ctok.bos_id,
            ctok.eos_id,
        )
        surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
        model.surface_rows = surf_rows_all
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        model.head_surface_rows = surf_rows_all
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

        if device.type == "cuda":
            CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device)

        batch_mult = float(B) / 16.0
        sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
        base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(args.lr_mult) * sde_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        warmup_steps = min(200, max(1, total_steps // 100))

        opt = OZ.ShardedInklingMuonH(
            model,
            rank=rank,
            world=world,
            horizon_b2=True,
            mom_warm_steps=min(200, max(2, total_steps // 20)),
            emb_wd=0.04,
            muon_wd=0.0,
            head_wd=0.0,
            head_row_eq=0.15,
        )
        if args.compile and device.type == "cuda":
            opt.warmup_compiled_helpers()

        mtp_cap_micro = max(16, min(int(args.mtp_cap) // n_micro, N_micro))
        mtp_mod = ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(args.seed)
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

        def _make_mtp_opt():
            return torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                fused=(device.type == "cuda"),
            )

        mtp_opt = _make_mtp_opt()
        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

        ce_chunk_eff = min(int(args.ce_chunk), N_micro)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
            surf_rows=model.head_surface_rows,
        )
        gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]
        head_works: list = []

        # Exact frozen v1 9-category loss weights (`all_manifest.json` `adapted_weights`)
        w_tc_shell = 0.36
        w_reply = 0.28
        anneal_min = 0.15
        w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
        phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
        has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
            t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule(
                step_1idx=step_1idx,
                total_steps=total_steps,
                peak_lr=peak_lr,
                warmup_steps=warmup_steps,
                anneal_min=anneal_min,
            )
            if zero_lr:
                lr_cur = 0.0
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules(
                t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
            )
            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )

            mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
            micro_inputs = []
            w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)

            for m_i in range(n_micro):
                ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
                cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
                cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)

                tgt_2d = torch.roll(ids_2d, -1, dims=1)
                cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
                boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
                boundary[:, -1] = True
                valid = (~boundary).reshape(-1)
                vf = valid.to(torch.float32)

                ids_1d = ids_2d.reshape(-1)
                tgt_1d = tgt_2d.reshape(-1)
                cat_idx = cat_tgt_2d.reshape(-1).long()

                w_m = w_lut_cur.index_select(0, cat_idx) * vf
                a_mask_m = ((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf
                w_tot_sum = w_tot_sum + w_m.sum()

                if beta_conj_cur > 0.0:
                    raw_phi = phi_lut_gpu.index_select(0, tgt_1d)
                    use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                    conj_m = torch.where(use_conj, raw_phi, -1)
                else:
                    conj_m = None

                idx2 = idx3 = w2_sel = w3_sel = None
                if mtp_active:
                    N_loc = valid.shape[0]
                    if lam2_cur > 0.0 and N_loc >= 2:
                        valid2 = valid[:-1] & valid[1:]
                        w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                        k2 = min(mtp_cap_micro, N_loc - 1)
                        jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                        _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                        w2_sel = w2_cand.index_select(0, idx2)
                        w2_tot_sum = w2_tot_sum + w2_sel.sum()
                    if lam3_cur > 0.0 and N_loc >= 3:
                        valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                        w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                        k3 = min(mtp_cap_micro, N_loc - 2)
                        jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                        _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                        w3_sel = w3_cand.index_select(0, idx3)
                        w3_tot_sum = w3_tot_sum + w3_sel.sum()

                micro_inputs.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

            w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])
            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

            opt.zero_grads()
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
            head_works.clear()
            if gW_acc is not None:
                gW_acc.zero_()

            loss_step = torch.zeros((), dtype=torch.float32, device=device)
            args_nll_sum = torch.zeros((), dtype=torch.float32, device=device)
            args_cnt_sum = torch.zeros((), dtype=torch.float32, device=device)

            W_det = opt.head_act.detach() if mtp_active else None
            emb_det = None
            if mtp_active:
                emb_det = model.embed.weight.detach()
                if model.surface_rows is not None and model.surface_rows.numel() > 0:
                    emb_det = LEX.compose_vocab(emb_det, model.surface_rows)

            for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
                is_last = (m_i == n_micro - 1)
                h = model.hidden(ids_1d, cu, mx)
                if head_drop_cur > 0.0 and model.training:
                    h = F.dropout(h, p=head_drop_cur, training=True)

                if n_micro == 1:
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, opt.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                        conj_m, beta_conj_cur, True, 0.0,
                    )
                else:
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, opt.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_stats_out,
                        conj_m, beta_conj_cur, True, 0.0,
                    )
                    gW_acc.add_(ce_ws.gW_fp32_pad)
                    if is_last:
                        if world > 1 and dist.get_backend() != "gloo":
                            head_works.append(
                                dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True)
                            )
                        elif world > 1:
                            head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                        else:
                            opt.g_head_sh.copy_(gW_acc[: opt.g_head_sh.shape[0]])

                args_nll_sum = args_nll_sum + args_stats_out[0]
                args_cnt_sum = args_cnt_sum + args_stats_out[1]
                loss_step = loss_step + loss_m.detach()

                tot_m = loss_m
                if mtp_active:
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt_1d.index_select(0, idx2 + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
                        )
                        tot_m = tot_m + lam2_cur * loss2
                    if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                        m3 = idx3.numel()
                        h3_in = h.index_select(0, idx3)
                        e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                        e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                        z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                        tgt3 = tgt_1d.index_select(0, idx3 + 2)
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                            w_stats[2], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
                        )
                        tot_m = tot_m + lam3_cur * loss3

                tot_m.backward()

            mtp_work = None
            if mtp_active and world > 1:
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        if p.grad is not None:
                            fv.copy_(p.grad)
                        p.grad = fv
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

            gW_src_for_gloo = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
            st = opt.step(
                lr_cur, adam_lr_cur, gW_src_for_gloo, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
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

            args_nll = float((args_nll_sum / args_cnt_sum.clamp(min=1.0)).item())
            return loss_step, args_nll, lr_cur / max(1e-12, peak_lr), st

        is_smoke_lane = os.environ.get("NANOTB_SMOKE") == "1"
        is_full_seq_cuda = (device.type == "cuda" and T == 32768)
        eff_ref_steps = int(args.ref_steps) if (is_full_seq_cuda and not is_smoke_lane) else 0
        eff_max_steps = int(args.max_steps) if (is_full_seq_cuda and not is_smoke_lane) else 0

        def _seed_train_rng():
            s = 133700 + args.seed * 100 + rank
            torch.manual_seed(s)
            np.random.seed(s)
            if device.type == "cuda":
                torch.cuda.manual_seed(s)

        def _reset_to_init():
            nonlocal mtp_opt
            model.init_weights(args.seed)
            LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
            LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
            mtp_mod.init_weights(args.seed)
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            if gW_acc is not None:
                gW_acc.zero_()
            opt.reset_from_model()
            opt.zero_grads()

        # Untimed Triton/Inductor compile warmup (`lr=0`), restoring exact initial weights before `clock.init()`
        t_comp0 = time.perf_counter()
        if args.compile and device.type == "cuda":
            warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
            b_ids, b_cats = warm_loader.next(device)
            warm_loader.stop()
            if eff_ref_steps > 0:
                _set_a4_joint_mode(0, g2_level_main)
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                torch.cuda.synchronize()
                _reset_to_init()
            _set_a4_joint_mode(1, g2_level_main)
            run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
            torch.cuda.synchronize()
            if is_full_seq_cuda:
                gc_info = _dyn_sconv_grad_check(model, b_ids, eos_id, device, g2_level_main)
                if rank == 0:
                    gc_line = f"[dyn_sconv_grad_check] shape={raw_shape} {gc_info}"
                    print(gc_line, flush=True)
                    KP.note(gc_line)
                    _record_a4_line(gc_line)
            _reset_to_init()
        compile_s = round(time.perf_counter() - t_comp0, 2)

        ref_step_max_ms = None
        ref_rank_med_max_ms = None
        ref_losses_global = None
        ref_peak_gb = None
        ref_peak_rsv_gb = None
        if eff_ref_steps > 0:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            _seed_train_rng()
            _set_a4_joint_mode(0, g2_level_main)
            ref_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
            model.train()
            ref_ev = [
                (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                for _ in range(eff_ref_steps)
            ]
            ref_losses_all = []
            ref_win_losses = []
            t_rlog = time.perf_counter()
            n_rlog = 0
            for r_idx in range(eff_ref_steps):
                r_ids, r_cats = ref_loader.next(device)
                r_s = r_idx + 1
                e0, e1 = ref_ev[r_idx]
                with KP.step(f"{raw_shape}_m0", "prof" if r_s == 25 else None, rank):
                    e0.record()
                    r_loss, r_args_nll, r_lr_fac, _ = run_step(r_ids, r_cats, step_1idx=r_s, zero_lr=False)
                    e1.record()
                ref_losses_all.append(r_loss.detach().float())
                ref_win_losses.append(r_loss)
                n_rlog += 1
                if r_s % args.log_every == 0 or r_s <= 3 or r_s == eff_ref_steps:
                    r_ls = torch.stack(ref_win_losses).float().mean().item()
                    r_dt = (time.perf_counter() - t_rlog) / max(1, n_rlog)
                    if rank == 0:
                        r_mem = torch.cuda.max_memory_allocated(device) / (2 ** 30)
                        print(
                            json.dumps({
                                "pass": "ref_mode0",
                                "shape": raw_shape,
                                "step": r_s,
                                "loss": round(r_ls, 6),
                                "args_nll": round(r_args_nll, 6),
                                "lr_factor": round(r_lr_fac, 6),
                                "step_ms": round(r_dt * 1000.0, 2),
                                "mem_gb": round(r_mem, 2),
                            }),
                            flush=True,
                        )
                    if not math.isfinite(r_ls):
                        raise SystemExit(f"non-finite ref_mode0 loss at step {r_s}")
                    ref_win_losses, t_rlog, n_rlog = [], time.perf_counter(), 0
            ref_loader.stop()
            torch.cuda.synchronize()

            ref_local_ms = [float(e0.elapsed_time(e1)) for (e0, e1) in ref_ev]
            ref_local_med = statistics.median(ref_local_ms[20:] if len(ref_local_ms) > 20 else ref_local_ms)
            ref_ms_t = torch.tensor(ref_local_ms, dtype=torch.float64, device=device)
            ref_med_t = torch.tensor([ref_local_med], dtype=torch.float64, device=device)
            ref_loss_t = torch.stack(ref_losses_all).to(torch.float64)
            ref_mem_t = torch.tensor([torch.cuda.max_memory_allocated(device) / (2 ** 30), torch.cuda.max_memory_reserved(device) / (2 ** 30)], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(ref_ms_t, op=dist.ReduceOp.MAX)
                dist.all_reduce(ref_med_t, op=dist.ReduceOp.MAX)
                dist.all_reduce(ref_loss_t, op=dist.ReduceOp.AVG)
                dist.all_reduce(ref_mem_t, op=dist.ReduceOp.MAX)
            ref_step_max_ms = ref_ms_t.cpu().tolist()
            ref_rank_med_max_ms = float(ref_med_t.item())
            ref_losses_global = ref_loss_t.cpu().tolist()
            ref_peak_gb = float(ref_mem_t[0].item())
            ref_peak_rsv_gb = float(ref_mem_t[1].item())

            _reset_to_init()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        _set_a4_joint_mode(1, g2_level_main)

        # Deterministic per-rank training RNG (`train_ot_ink.py` exact seed formula)
        _seed_train_rng()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        declared_budget = os.environ.get("NANOTB_BUDGET_DECLARED") == "1"
        if is_smoke_lane:
            hard_wall_s = 460.0
        elif declared_budget:
            hard_wall_s = raw_budget_s
        else:
            job_s = float(os.environ.get("NANOTB_JOB_SECONDS") or (10800.0 if raw_budget_s <= 9000.0 else 23400.0))
            hard_wall_s = max(raw_budget_s, job_s - 600.0)
        wall_stop_s = max(30.0, hard_wall_s - float(args.wall_reserve_s))

        pc = model.param_counts()
        tok_step = B * T
        step_cap = min(total_steps, eff_max_steps) if eff_max_steps > 0 else total_steps
        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
                plan = {
                    "variant": "v1_130m",
                    "shape": raw_shape,
                    "frac": float(args.frac),
                    "prep": {k: v for k, v in prep_info.items() if k != "tmp_dir"},
                    "compile_s": compile_s,
                    "params": {
                        "total": pc["total_params"],
                        "non_embedding": pc["non_embed_params"],
                        "embedding": pc["embed_params"],
                        "lm_head": pc["lm_head_params"],
                    },
                    "batch_windows": B,
                    "micro": micro,
                    "n_micro": n_micro,
                    "seq_len": T,
                    "tokens_per_step": tok_step,
                    "total_steps": total_steps,
                    "step_cap": step_cap,
                    "ref_steps": eff_ref_steps,
                    "total_train_tokens": total_steps * tok_step,
                    "peak_lr": peak_lr,
                    "peak_adam_lr": peak_adam_lr,
                    "peak_mtp_lr": peak_mtp_lr,
                    "warmup_steps": warmup_steps,
                    "wsd_decay": 0.78,
                    "min_lr_frac": 0.015,
                    "seed": args.seed,
                    "lr_mult": args.lr_mult,
                    "kernel_set": kernel_set,
                    "sconv_bwd_choice": {str(k): v for k, v in sconv_bwd_choice.items()},
                    "dyn_sconv_fwd_choice": {str(k): v for k, v in dyn_fwd_choice.items()},
                    "dyn_sconv_bwd_choice": {str(k): v for k, v in dyn_bwd_choice.items()},
                    "budget_seconds": raw_budget_s,
                    "hard_wall_seconds": hard_wall_s,
                }
                with open(os.path.join(args.out, "plan.json"), "w", encoding="utf-8") as f:
                    json.dump(plan, f, indent=2)
                print("PLAN", json.dumps(plan), flush=True)
                logf = open(os.path.join(args.out, "train_log.jsonl"), "w", buffering=1, encoding="utf-8")
            except Exception:
                traceback.print_exc()

        loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
        model.train()
        step = 0
        stop_reason = "completed_frac"
        losses = []
        t_log = time.perf_counter()
        n_log = 0
        cand_ev_cap = min(step_cap, max(eff_ref_steps, 250)) if device.type == "cuda" else 0
        cand_ev = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(cand_ev_cap)
        ]
        cand_losses_all = []

        while step < step_cap:
            ids_bl, cats_bl = loader.next(device)
            clock.start()
            with KP.step(f"{raw_shape}_m1", "prof" if (step + 1 == 25 and device.type == "cuda") else None, rank):
                if step < cand_ev_cap:
                    e0, e1 = cand_ev[step]
                    e0.record()
                    loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
                    e1.record()
                    cand_losses_all.append(loss.detach().float())
                else:
                    loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
            go = clock.stop()
            step += 1
            losses.append(loss)
            n_log += 1

            if step % args.log_every == 0 or step <= 3 or step == step_cap or not go:
                ls = torch.stack(losses).float().mean().item()
                dt = (time.perf_counter() - t_log) / max(1, n_log)
                if rank == 0:
                    mem_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
                    rec = {
                        "step": step,
                        "total_steps": total_steps,
                        "tokens": step * tok_step,
                        "loss": round(ls, 6),
                        "args_nll": round(args_nll, 6),
                        "lr_factor": round(lr_fac, 6),
                        "step_ms": round(dt * 1000.0, 2),
                        "tok_s": round(tok_step / max(1e-6, dt), 1),
                        "clock_s": round(float(clock.total()), 2),
                        "wall_s": round(time.perf_counter() - t_proc0, 2),
                        "mem_gb": round(mem_gb, 2),
                        **{k: round(float(v.item()), 4) for k, v in st.items()},
                    }
                    print(json.dumps(rec), flush=True)
                    if logf is not None:
                        logf.write(json.dumps(rec) + "\n")
                if not math.isfinite(ls):
                    raise SystemExit(f"non-finite loss at step {step}")
                losses, t_log, n_log = [], time.perf_counter(), 0

            if not go:
                stop_reason = "clock_budget"
                break
            if step >= step_cap:
                stop_reason = "max_steps" if (eff_max_steps > 0 and step_cap < total_steps) else "completed_frac"
                break
            if step % 10 == 0:
                w_flag = torch.tensor(
                    [1 if (rank == 0 and (time.perf_counter() - t_proc0) >= wall_stop_s) else 0],
                    dtype=torch.int32,
                    device=device,
                )
                if world > 1:
                    dist.broadcast(w_flag, src=0)
                if bool(w_flag.item()):
                    stop_reason = "wall_guard"
                    break

        loader.stop()
        loader = None

        all_a4_summaries: dict = {}
        n_rec = min(step, cand_ev_cap)
        if device.type == "cuda" and n_rec > 0:
            torch.cuda.synchronize()
            cand_local_ms = [float(cand_ev[i][0].elapsed_time(cand_ev[i][1])) for i in range(n_rec)]
            cand_local_med = statistics.median(cand_local_ms[20:] if len(cand_local_ms) > 20 else cand_local_ms)
            cand_ms_t = torch.tensor(cand_local_ms, dtype=torch.float64, device=device)
            cand_med_t = torch.tensor([cand_local_med], dtype=torch.float64, device=device)
            cand_loss_t = torch.stack(cand_losses_all[:n_rec]).to(torch.float64)
            cand_mem_t = torch.tensor([torch.cuda.max_memory_allocated(device) / (2 ** 30), torch.cuda.max_memory_reserved(device) / (2 ** 30)], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(cand_ms_t, op=dist.ReduceOp.MAX)
                dist.all_reduce(cand_med_t, op=dist.ReduceOp.MAX)
                dist.all_reduce(cand_loss_t, op=dist.ReduceOp.AVG)
                dist.all_reduce(cand_mem_t, op=dist.ReduceOp.MAX)
            cand_step_max_ms = cand_ms_t.cpu().tolist()
            cand_rank_med_max_ms = float(cand_med_t.item())
            cand_losses_global = cand_loss_t.cpu().tolist()
            cand_peak_gb = float(cand_mem_t[0].item())
            cand_peak_rsv_gb = float(cand_mem_t[1].item())
            cand_tail = cand_step_max_ms[20:] if len(cand_step_max_ms) > 20 else cand_step_max_ms
            cand_med_ms = statistics.median(cand_tail)

            if rank == 0:
                a4_summary = {
                    "shape": raw_shape,
                    "steps_recorded": n_rec,
                    "warmup_skipped": 20 if n_rec > 20 else 0,
                    "cand_median_step_max_rank_ms": round(cand_med_ms, 3),
                    "cand_max_rank_median_ms": round(cand_rank_med_max_ms, 3),
                    "cand_p10_ms": round(float(np.percentile(cand_tail, 10)), 3),
                    "cand_p90_ms": round(float(np.percentile(cand_tail, 90)), 3),
                    "cand_peak_mem_gb": round(cand_peak_gb, 3),
                    "cand_peak_reserved_gb": round(cand_peak_rsv_gb, 3),
                    "cand_step1_loss": round(cand_losses_global[0], 6),
                    "cand_final_loss": round(cand_losses_global[-1], 6),
                }
                if ref_step_max_ms is not None and ref_losses_global is not None:
                    n_cmp = min(len(ref_losses_global), len(cand_losses_global))
                    ref_tail = ref_step_max_ms[20:n_cmp] if n_cmp > 20 else ref_step_max_ms[:n_cmp]
                    ref_med_ms = statistics.median(ref_tail)
                    cand_cmp_tail = cand_step_max_ms[20:n_cmp] if n_cmp > 20 else cand_step_max_ms[:n_cmp]
                    cand_cmp_med_ms = statistics.median(cand_cmp_tail)
                    diffs = [abs(cand_losses_global[i] - ref_losses_global[i]) for i in range(n_cmp)]
                    step1_dl = diffs[0]
                    max_dl = max(diffs)
                    max_dl_step = int(diffs.index(max_dl) + 1)
                    final_dl = diffs[-1]
                    tail10_dl = abs(
                        sum(cand_losses_global[max(0, n_cmp - 10):n_cmp]) / min(10, n_cmp)
                        - sum(ref_losses_global[max(0, n_cmp - 10):n_cmp]) / min(10, n_cmp)
                    )
                    speedup = ref_med_ms / max(1e-9, cand_cmp_med_ms)
                    delta_ms = ref_med_ms - cand_cmp_med_ms
                    a4_summary.update({
                        "ref_median_step_max_rank_ms": round(ref_med_ms, 3),
                        "ref_max_rank_median_ms": round(ref_rank_med_max_ms, 3),
                        "ref_p10_ms": round(float(np.percentile(ref_tail, 10)), 3),
                        "ref_p90_ms": round(float(np.percentile(ref_tail, 90)), 3),
                        "ref_peak_mem_gb": round(ref_peak_gb, 3),
                        "ref_peak_reserved_gb": round(ref_peak_rsv_gb, 3),
                        "delta_ms_per_step": round(delta_ms, 3),
                        "speedup_x": round(speedup, 5),
                        "ref_step1_loss": round(ref_losses_global[0], 6),
                        "ref_final_loss": round(ref_losses_global[n_cmp - 1], 6),
                        "step1_abs_dloss": float(f"{step1_dl:.6e}"),
                        "max_abs_dloss": float(f"{max_dl:.6e}"),
                        "max_abs_dloss_step": max_dl_step,
                        "final_abs_dloss": float(f"{final_dl:.6e}"),
                        "tail10_abs_dloss": float(f"{tail10_dl:.6e}"),
                        "pass_step1_1e4": bool(step1_dl <= 1e-4),
                        "pass_max_0p14": bool(max_dl <= 0.14),
                        "pass_final_0p01": bool(final_dl <= 0.01),
                        "pass_faster": bool(cand_cmp_med_ms < ref_med_ms),
                    })
                    t_line = (
                        f"[a4_timing] Area A4 Joint (Part A+B+C) SM90 Triton: {speedup:.4f}x faster at {raw_shape} "
                        f"| ref={ref_med_ms:.2f} ms/step -> cand={cand_cmp_med_ms:.2f} ms/step "
                        f"(delta={-delta_ms:+.2f} ms/step; max_rank_med: {ref_rank_med_max_ms:.2f} -> {cand_rank_med_max_ms:.2f} ms) "
                        f"| mem {ref_peak_gb:.2f} -> {cand_peak_gb:.2f} GiB"
                    )
                    p_line = (
                        f"[a4_parity] shape={raw_shape} steps={n_cmp} "
                        f"| step1 |dL|={step1_dl:.3e} (<=1e-4: {step1_dl <= 1e-4}) "
                        f"| max |dL|={max_dl:.5f}@{max_dl_step} (<=0.14: {max_dl <= 0.14}) "
                        f"| final |dL|={final_dl:.5f} (<=0.01: {final_dl <= 0.01}) "
                        f"| tail10 |dL|={tail10_dl:.5f}"
                    )
                    print(t_line, flush=True)
                    print(p_line, flush=True)
                    KP.note(t_line)
                    KP.note(p_line)
                    _record_a4_line(t_line)
                    _record_a4_line(p_line)
                else:
                    t_line = (
                        f"[a4_timing] shape={raw_shape} steps={n_rec} "
                        f"| cand_med(max_rank)={cand_med_ms:.2f} ms/step "
                        f"(max_rank_med={cand_rank_med_max_ms:.2f} ms) | mem={cand_peak_gb:.2f} GiB"
                    )
                    print(t_line, flush=True)
                    KP.note(t_line)
                    _record_a4_line(t_line)
                all_a4_summaries[raw_shape] = a4_summary
                try:
                    with open(os.path.join(args.out, "a4_parity_timing.json"), "w", encoding="utf-8") as f:
                        json.dump({"primary": raw_shape, "shapes": all_a4_summaries}, f, indent=2)
                except Exception:
                    traceback.print_exc()

        meta_end = {
            "variant": "v1_130m",
            "size": size_key,
            "seed": int(args.seed),
            "frac": float(args.frac),
            "step": int(step),
            "total_steps": int(total_steps),
            "tokens_seen": int(step * tok_step),
            "stream_sessions": int(stream.sessions),
            "stream_tokens": int(stream.tokens),
            "clock_seconds": round(float(clock.total()), 3),
            "wall_seconds": round(time.perf_counter() - t_proc0, 3),
            "stop_reason": stop_reason,
            "kernel_set": kernel_set,
            "ctok_path": os.path.basename(ctok_path),
        }
        save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end)

        extra_shapes_list = [
            s.strip().lower().replace(".", "_")
            for s in str(getattr(args, "extra_shapes", "")).split(",")
            if s.strip()
        ]
        extra_shapes_list = [s for s in extra_shapes_list if s in LADDER_CONFIGS and s != raw_shape]
        if is_full_seq_cuda and not is_smoke_lane and eff_ref_steps > 0 and extra_shapes_list:
            if loader is not None:
                loader.stop()
                loader = None
            model = None
            opt = None
            mtp_mod = None
            mtp_opt = None
            mtp_ws = None
            ce_ws = None
            gW_acc = None
            head_works.clear()
            del mtp_flat_buf, mtp_flat_views, mtp_params, mtp_zero_amask, args_stats_out
            gc.collect()
            torch.cuda.empty_cache()

            def _run_extra_shape_200(ex_sh: str):
                w_skip = torch.tensor(
                    [1 if (rank == 0 and (time.perf_counter() - t_proc0) >= wall_stop_s - 240.0) else 0],
                    dtype=torch.int32, device=device,
                )
                if world > 1:
                    dist.broadcast(w_skip, src=0)
                if bool(w_skip.item()):
                    if rank == 0:
                        print(f"[a4_extra] skipping {ex_sh} due to wall_guard", flush=True)
                    return None

                scfg = LADDER_CONFIGS[ex_sh]
                B_s = max(world, int(scfg["batch"]))
                if B_s % world != 0:
                    B_s = ((B_s + world - 1) // world) * world
                bl_s = B_s // world
                micro_s = min(bl_s, max(1, int(scfg["micro"])))
                while bl_s % micro_s != 0 and micro_s > 1:
                    micro_s -= 1
                n_micro_s = bl_s // micro_s
                N_micro_s = micro_s * T

                ks_s = M.configure_kernel_set(args.kernel_set, size=ex_sh)
                OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (ks_s == "gd_joint_opt")
                inkling_sconv.patch(M)
                inkling_static_sconv.patch(M)
                inkling_ckpt.patch(M)
                if sr71_sconv_res is not None:
                    sr71_sconv_res.patch(M)
                if sr24_dyn_sconv is not None:
                    sr24_dyn_sconv.patch(M)
                if hasattr(M, "inkling_attn_fused") and hasattr(M.inkling_attn_fused, "_GL_STATE"):
                    M.inkling_attn_fused._GL_STATE.clear()

                g2_level_s = 0
                if ks_s == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                    cs_s = sorted({int(scfg["hidden"]), int(scfg["kv_heads"]) * int(scfg["head_dim"])})
                    obj_s = [{}, [], ""]
                    if rank == 0:
                        try:
                            ch_s, ln_s = inkling_static_sconv.select_bwd_impl(device, cs_s, N=N_micro_s, iters=20)
                            obj_s = [ch_s, ln_s, ""]
                        except BaseException as e:
                            traceback.print_exc()
                            obj_s = [{}, [], f"[static_sconv] select_bwd_impl raised {type(e).__name__}: {e}"]
                    if world > 1:
                        dist.broadcast_object_list(obj_s, src=0)
                    if obj_s[2]:
                        raise RuntimeError(obj_s[2])
                    inkling_static_sconv.BWD_IMPL.clear()
                    inkling_static_sconv.BWD_IMPL.update(obj_s[0])
                    if rank == 0:
                        for ln_i in obj_s[1]:
                            print(ln_i, flush=True)
                    g2_level_s = _select_a4_part_ac_cuda(
                        device, rank, world, int(scfg["hidden"]), int(scfg["kv_heads"]) * int(scfg["head_dim"]), N_micro_s, _record_a4_line
                    )
                else:
                    inkling_static_sconv.BWD_IMPL.clear()

                cur_dyn_s = (int(N_micro_s), int(scfg["kv_heads"]), int(scfg["head_dim"]), int(scfg["hidden"]))
                cur_dyn_key_s = (int(N_micro_s), int(scfg["kv_heads"]), int(scfg["head_dim"]))
                if sr24_dyn_sconv is not None and hasattr(sr24_dyn_sconv, "select_impl") and cur_dyn_key_s not in sr24_dyn_sconv.FWD_IMPL:
                    d_obj_s = [{}, {}, [], ""]
                    if rank == 0:
                        try:
                            fc_s, bc_s, dl_s = sr24_dyn_sconv.select_impl(device, [cur_dyn_s], N=N_micro_s, iters=25)
                            d_obj_s = [fc_s, bc_s, dl_s, ""]
                        except BaseException as e:
                            traceback.print_exc()
                            d_obj_s = [{}, {}, [], f"[dyn_sconv] select_impl raised {type(e).__name__}: {e}"]
                    if world > 1:
                        dist.broadcast_object_list(d_obj_s, src=0)
                    if d_obj_s[3]:
                        raise RuntimeError(d_obj_s[3])
                    sr24_dyn_sconv.FWD_IMPL.update(d_obj_s[0])
                    sr24_dyn_sconv.BWD_IMPL.update(d_obj_s[1])
                    if rank == 0:
                        for ln_i in d_obj_s[2]:
                            print(ln_i, flush=True)
                            KP.note(ln_i)
                            _record_a4_line(ln_i)
                _set_a4_joint_mode(1 if ks_s != "v2_base" else 0, g2_level_s)

                gc.collect()
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                # Reset Dynamo between ladder shapes so 1.2B (`qk_l2_clip=22.627...` vs `16.0`) compiles
                # fresh static constants instead of triggering SymFloat cpp_pybinding fallback.
                torch._dynamo.reset()
                torch._dynamo.config.cache_size_limit = 256
                if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
                    torch._dynamo.config.accumulated_cache_size_limit = 512
                if args.compile:
                    M.compile_blocks()
                    OZ.compile_optim_helpers()

                ex_args = copy.copy(args)
                for k_s, v_s in scfg.items():
                    setattr(ex_args, k_s, v_s)
                total_steps_s = max(1, stream.n // B_s)
                mcfg_s = build_model_config(ex_args, ctok)
                model_s = M.Inkling2Mini(mcfg_s).to(device)
                model_s.init_weights(args.seed)
                model_s.surface_rows = surf_rows_all
                LEX.zero_non_owner_(model_s.embed.weight.data, surf_rows_all)
                model_s.head_surface_rows = surf_rows_all
                LEX.zero_non_owner_(model_s.lm_head.weight.data, surf_rows_all)
                CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg_s["hidden"], device)

                batch_mult_s = float(B_s) / 16.0
                sde_mult_s = (batch_mult_s ** 0.35) if batch_mult_s > 1.001 else 1.0
                base_scale_s = ((512.0 / float(mcfg_s["hidden"])) ** 0.5) * float(args.lr_mult) * sde_mult_s
                peak_lr_s = 0.02 * base_scale_s
                peak_adam_lr_s = 0.008 * base_scale_s
                peak_mtp_lr_s = 0.003 * base_scale_s
                warmup_steps_s = min(200, max(1, total_steps_s // 100))

                opt_s = OZ.ShardedInklingMuonH(
                    model_s, rank=rank, world=world, horizon_b2=True,
                    mom_warm_steps=min(200, max(2, total_steps_s // 20)),
                    emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15,
                )
                if args.compile:
                    opt_s.warmup_compiled_helpers()

                mtp_cap_micro_s = max(16, min(int(args.mtp_cap) // n_micro_s, N_micro_s))
                mtp_mod_s = ToolCallMTPAdapter(mcfg_s["hidden"], eps=mcfg_s["eps"]).to(device)
                mtp_mod_s.init_weights(args.seed)
                mtp_params_s = list(mtp_mod_s.parameters())
                mtp_flat_buf_s = torch.zeros(sum(p.numel() for p in mtp_params_s), dtype=torch.float32, device=device)
                mtp_flat_views_s = []
                off_s = 0
                for p_s in mtp_params_s:
                    nm_s = p_s.numel()
                    fv_s = mtp_flat_buf_s[off_s : off_s + nm_s].view_as(p_s)
                    mtp_flat_views_s.append(fv_s)
                    p_s.grad = fv_s
                    off_s += nm_s

                def _make_mtp_opt_s():
                    return torch.optim.AdamW(
                        mtp_params_s, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=True
                    )

                mtp_opt_s = _make_mtp_opt_s()
                mtp_ws_s = CK.DenseBF16CEWorkspace(
                    chunk=mtp_cap_micro_s, vocab=ctok.vocab_size, hidden=mcfg_s["hidden"],
                    device=device, world=1, alloc_wgrad=False,
                )
                mtp_zero_amask_s = torch.zeros(mtp_cap_micro_s, dtype=torch.float32, device=device)
                ce_ws_s = CK.DenseBF16CEWorkspace(
                    chunk=min(int(args.ce_chunk), N_micro_s), vocab=ctok.vocab_size, hidden=mcfg_s["hidden"],
                    device=device, world=world, surf_rows=model_s.head_surface_rows,
                )
                gW_acc_s = torch.zeros_like(ce_ws_s.gW_fp32_pad) if n_micro_s > 1 else None
                args_stats_s = [
                    torch.zeros((), dtype=torch.float32, device=device),
                    torch.zeros((), dtype=torch.float32, device=device),
                ]
                head_works_s: list = []

                def _run_step_s(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
                    t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule(
                        step_1idx=step_1idx, total_steps=total_steps_s, peak_lr=peak_lr_s,
                        warmup_steps=warmup_steps_s, anneal_min=anneal_min,
                    )
                    if zero_lr:
                        lr_cur = 0.0
                    adam_lr_cur = peak_adam_lr_s * (lr_cur / max(1e-12, peak_lr_s))
                    af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules(
                        t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
                    )
                    w_lut_cur = (
                        af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut
                        + w6_cur * w_synth_lut + w7_cur * w_copy_lut
                    )
                    mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
                    micro_inputs = []
                    w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
                    w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
                    w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)

                    for m_i in range(n_micro_s):
                        ids_2d = ids_bl[m_i * micro_s : (m_i + 1) * micro_s]
                        cats_2d = cats_bl[m_i * micro_s : (m_i + 1) * micro_s]
                        cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
                        tgt_2d = torch.roll(ids_2d, -1, dims=1)
                        cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
                        boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
                        boundary[:, -1] = True
                        valid = (~boundary).reshape(-1)
                        vf = valid.to(torch.float32)
                        ids_1d = ids_2d.reshape(-1)
                        tgt_1d = tgt_2d.reshape(-1)
                        cat_idx = cat_tgt_2d.reshape(-1).long()
                        w_m = w_lut_cur.index_select(0, cat_idx) * vf
                        a_mask_m = ((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf
                        w_tot_sum = w_tot_sum + w_m.sum()
                        if beta_conj_cur > 0.0:
                            raw_phi = phi_lut_gpu.index_select(0, tgt_1d)
                            use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                            conj_m = torch.where(use_conj, raw_phi, -1)
                        else:
                            conj_m = None
                        idx2 = idx3 = w2_sel = w3_sel = None
                        if mtp_active:
                            N_loc = valid.shape[0]
                            if lam2_cur > 0.0 and N_loc >= 2:
                                valid2 = valid[:-1] & valid[1:]
                                w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                                k2 = min(mtp_cap_micro_s, N_loc - 1)
                                jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                                _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                                w2_sel = w2_cand.index_select(0, idx2)
                                w2_tot_sum = w2_tot_sum + w2_sel.sum()
                            if lam3_cur > 0.0 and N_loc >= 3:
                                valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                                w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                                k3 = min(mtp_cap_micro_s, N_loc - 2)
                                jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                                _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                                w3_sel = w3_cand.index_select(0, idx3)
                                w3_tot_sum = w3_tot_sum + w3_sel.sum()
                        micro_inputs.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

                    w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])
                    w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

                    opt_s.zero_grads()
                    mtp_flat_buf_s.zero_()
                    for fv_i, p_i in zip(mtp_flat_views_s, mtp_params_s):
                        if p_i.grad is not fv_i:
                            p_i.grad = fv_i
                    head_works_s.clear()
                    if gW_acc_s is not None:
                        gW_acc_s.zero_()

                    loss_step = torch.zeros((), dtype=torch.float32, device=device)
                    args_nll_sum = torch.zeros((), dtype=torch.float32, device=device)
                    args_cnt_sum = torch.zeros((), dtype=torch.float32, device=device)

                    W_det = opt_s.head_act.detach() if mtp_active else None
                    emb_det = None
                    if mtp_active:
                        emb_det = model_s.embed.weight.detach()
                        if model_s.surface_rows is not None and model_s.surface_rows.numel() > 0:
                            emb_det = LEX.compose_vocab(emb_det, model_s.surface_rows)

                    for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
                        is_last = (m_i == n_micro_s - 1)
                        h = model_s.hidden(ids_1d, cu, mx)
                        if head_drop_cur > 0.0 and model_s.training:
                            h = F.dropout(h, p=head_drop_cur, training=True)
                        if n_micro_s == 1:
                            loss_m = CK.FusedDenseBF16CE.apply(
                                h, opt_s.head_act, tgt_1d, w_m, a_mask_m,
                                w_stats[0], w_work, 1.0, ce_ws_s, opt_s.g_head_sh, head_works_s, args_stats_s,
                                conj_m, beta_conj_cur, True, 0.0,
                            )
                        else:
                            loss_m = CK.FusedDenseBF16CE.apply(
                                h, opt_s.head_act, tgt_1d, w_m, a_mask_m,
                                w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws_s, None, None, args_stats_s,
                                conj_m, beta_conj_cur, True, 0.0,
                            )
                            gW_acc_s.add_(ce_ws_s.gW_fp32_pad)
                            if is_last:
                                if world > 1 and dist.get_backend() != "gloo":
                                    head_works_s.append(
                                        dist.reduce_scatter_tensor(opt_s.g_head_sh, gW_acc_s, op=dist.ReduceOp.AVG, async_op=True)
                                    )
                                elif world > 1:
                                    head_works_s.append(dist.all_reduce(gW_acc_s, op=dist.ReduceOp.AVG, async_op=True))
                                else:
                                    opt_s.g_head_sh.copy_(gW_acc_s[: opt_s.g_head_sh.shape[0]])

                        args_nll_sum = args_nll_sum + args_stats_s[0]
                        args_cnt_sum = args_cnt_sum + args_stats_s[1]
                        loss_step = loss_step + loss_m.detach()

                        tot_m = loss_m
                        if mtp_active:
                            if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                                m2 = idx2.numel()
                                h2_in = h.index_select(0, idx2)
                                e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                                z2 = mtp_mod_s.head2(h2_in, e1_2)
                                tgt2 = tgt_1d.index_select(0, idx2 + 1)
                                loss2 = CK.FusedDenseBF16CE.apply(
                                    z2, W_det, tgt2, w2_sel, mtp_zero_amask_s[:m2],
                                    w_stats[1], None, 8.0, mtp_ws_s, None, None, None,
                                    None, 0.0, False, 0.0,
                                )
                                tot_m = tot_m + lam2_cur * loss2
                            if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                                m3 = idx3.numel()
                                h3_in = h.index_select(0, idx3)
                                e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                                e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                                z3 = mtp_mod_s.head3(h3_in, e1_3, e2_3)
                                tgt3 = tgt_1d.index_select(0, idx3 + 2)
                                loss3 = CK.FusedDenseBF16CE.apply(
                                    z3, W_det, tgt3, w3_sel, mtp_zero_amask_s[:m3],
                                    w_stats[2], None, 8.0, mtp_ws_s, None, None, None,
                                    None, 0.0, False, 0.0,
                                )
                                tot_m = tot_m + lam3_cur * loss3
                        tot_m.backward()

                    mtp_work = None
                    if mtp_active and world > 1:
                        for fv_i, p_i in zip(mtp_flat_views_s, mtp_params_s):
                            if p_i.grad is not fv_i:
                                if p_i.grad is not None:
                                    fv_i.copy_(p_i.grad)
                                p_i.grad = fv_i
                        mtp_work = dist.all_reduce(mtp_flat_buf_s, op=dist.ReduceOp.AVG, async_op=True)

                    gW_src_s = gW_acc_s if (n_micro_s > 1) else ce_ws_s.gW_fp32_pad
                    opt_s.step(
                        lr_cur, adam_lr_cur, gW_src_s, head_works_s,
                        mom_cd_frac=mom_cd_cur, batch_mult=batch_mult_s, fball_radius_scale=1.0,
                    )
                    if mtp_active:
                        if mtp_work is not None:
                            mtp_work.wait()
                        if lr_cur > 0.0:
                            mtp_norm = mtp_flat_buf_s.norm()
                            mtp_flat_buf_s.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                            mtp_lr = peak_mtp_lr_s * (lr_cur / max(1e-12, peak_lr_s))
                            for grp in mtp_opt_s.param_groups:
                                grp["lr"] = mtp_lr
                            mtp_opt_s.step()
                    args_nll = float((args_nll_sum / args_cnt_sum.clamp(min=1.0)).item())
                    return loss_step, args_nll, lr_cur / max(1e-12, peak_lr_s)

                def _reset_s():
                    nonlocal mtp_opt_s
                    model_s.init_weights(args.seed)
                    LEX.zero_non_owner_(model_s.embed.weight.data, surf_rows_all)
                    LEX.zero_non_owner_(model_s.lm_head.weight.data, surf_rows_all)
                    mtp_mod_s.init_weights(args.seed)
                    mtp_opt_s = _make_mtp_opt_s()
                    mtp_flat_buf_s.zero_()
                    if gW_acc_s is not None:
                        gW_acc_s.zero_()
                    opt_s.reset_from_model()
                    opt_s.zero_grads()

                if args.compile:
                    wl_s = InklingLoader(stream, B_s, rank, world, 42 + args.seed, start_step=0, pin=True)
                    b_ids_s, b_cats_s = wl_s.next(device)
                    wl_s.stop()
                    _set_a4_joint_mode(0, g2_level_s)
                    _run_step_s(b_ids_s, b_cats_s, step_1idx=1, zero_lr=True)
                    torch.cuda.synchronize()
                    _reset_s()
                    _set_a4_joint_mode(1, g2_level_s)
                    _run_step_s(b_ids_s, b_cats_s, step_1idx=1, zero_lr=True)
                    torch.cuda.synchronize()
                    gc_info_s = _dyn_sconv_grad_check(model_s, b_ids_s, eos_id, device, g2_level_s)
                    if rank == 0:
                        gc_ln_s = f"[dyn_sconv_grad_check] shape={ex_sh} {gc_info_s}"
                        print(gc_ln_s, flush=True)
                        KP.note(gc_ln_s)
                        _record_a4_line(gc_ln_s)
                    _reset_s()

                def _run_pass_s(mode_val: int, max_s: int):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    _seed_train_rng()
                    _set_a4_joint_mode(mode_val, g2_level_s)
                    ld_s = InklingLoader(stream, B_s, rank, world, 42 + args.seed, start_step=0, pin=True)
                    model_s.train()
                    evs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(max_s)]
                    ls_all = []
                    ls_win = []
                    t_lg = time.perf_counter()
                    n_lg = 0
                    p_tag = "ref_mode0" if mode_val == 0 else "cand_mode1"
                    st_tag = f"{ex_sh}_m{mode_val}"
                    try:
                        for idx_i in range(max_s):
                            ids_i, cats_i = ld_s.next(device)
                            s_i = idx_i + 1
                            ev0, ev1 = evs[idx_i]
                            with KP.step(st_tag, "prof" if s_i == 25 else None, rank):
                                ev0.record()
                                ls_i, anll_i, lrf_i = _run_step_s(ids_i, cats_i, step_1idx=s_i, zero_lr=False)
                                ev1.record()
                            ls_all.append(ls_i.detach().float())
                            ls_win.append(ls_i)
                            n_lg += 1
                            if s_i % args.log_every == 0 or s_i <= 3 or s_i == max_s:
                                ls_m = torch.stack(ls_win).float().mean().item()
                                dt_m = (time.perf_counter() - t_lg) / max(1, n_lg)
                                if rank == 0:
                                    mem_m = torch.cuda.max_memory_allocated(device) / (2 ** 30)
                                    print(json.dumps({
                                        "pass": p_tag, "shape": ex_sh, "step": s_i,
                                        "loss": round(ls_m, 6), "args_nll": round(anll_i, 6),
                                        "lr_factor": round(lrf_i, 6), "step_ms": round(dt_m * 1000.0, 2),
                                        "mem_gb": round(mem_m, 2),
                                    }), flush=True)
                                if not math.isfinite(ls_m):
                                    raise SystemExit(f"non-finite {p_tag} loss on {ex_sh} at step {s_i}")
                                ls_win, t_lg, n_lg = [], time.perf_counter(), 0
                            if s_i % 10 == 0 and s_i < max_s:
                                wf = torch.tensor(
                                    [1 if (rank == 0 and (time.perf_counter() - t_proc0) >= wall_stop_s) else 0],
                                    dtype=torch.int32, device=device,
                                )
                                if world > 1:
                                    dist.broadcast(wf, src=0)
                                if bool(wf.item()):
                                    break
                    finally:
                        ld_s.stop()
                    torch.cuda.synchronize()
                    n_done = len(ls_all)
                    loc_ms = [float(evs[i][0].elapsed_time(evs[i][1])) for i in range(n_done)]
                    loc_med = statistics.median(loc_ms[20:] if n_done > 20 else loc_ms)
                    ms_t = torch.tensor(loc_ms, dtype=torch.float64, device=device)
                    med_t = torch.tensor([loc_med], dtype=torch.float64, device=device)
                    loss_t = torch.stack(ls_all).to(torch.float64)
                    mem_t = torch.tensor([torch.cuda.max_memory_allocated(device) / (2 ** 30), torch.cuda.max_memory_reserved(device) / (2 ** 30)], dtype=torch.float64, device=device)
                    if world > 1:
                        dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
                        dist.all_reduce(med_t, op=dist.ReduceOp.MAX)
                        dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
                        dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
                    return ms_t.cpu().tolist(), float(med_t.item()), loss_t.cpu().tolist(), float(mem_t[0].item()), float(mem_t[1].item())

                n_target_s = min(total_steps_s, eff_ref_steps)
                r_ms_s, r_rmed_s, r_ls_s, r_mem_s, r_rsv_s = _run_pass_s(0, n_target_s)
                _reset_s()
                c_ms_s, c_rmed_s, c_ls_s, c_mem_s, c_rsv_s = _run_pass_s(1, len(r_ls_s))
                n_cmp_s = min(len(r_ls_s), len(c_ls_s))

                need_abba = 0
                if rank == 0 and n_cmp_s > 0:
                    try:
                        diffs0 = [abs(c_ls_s[i] - r_ls_s[i]) for i in range(n_cmp_s)]
                        if (max(diffs0) > 0.14 or diffs0[-1] > 0.01) and (time.perf_counter() - t_proc0) < (wall_stop_s - 1800.0):
                            need_abba = 1
                    except Exception:
                        traceback.print_exc()
                        need_abba = 0
                abba_flag = torch.tensor([need_abba], dtype=torch.int32, device=device)
                if world > 1:
                    dist.broadcast(abba_flag, src=0)

                r2_ms_s = c2_ms_s = r2_ls_s = c2_ls_s = None
                r2_rmed_s = c2_rmed_s = None
                if bool(abba_flag.item()):
                    _reset_s()
                    c2_ms_s, c2_rmed_s, c2_ls_s, _, _ = _run_pass_s(1, n_cmp_s)
                    _reset_s()
                    r2_ms_s, r2_rmed_s, r2_ls_s, _, _ = _run_pass_s(0, n_cmp_s)
                gc.collect()
                _set_a4_joint_mode(1, g2_level_s)

                ex_sum = None
                if rank == 0 and n_cmp_s > 0:
                    try:
                        r_tail_s = r_ms_s[20:n_cmp_s] if n_cmp_s > 20 else r_ms_s[:n_cmp_s]
                        c_tail_s = c_ms_s[20:n_cmp_s] if n_cmp_s > 20 else c_ms_s[:n_cmp_s]
                        r_med_s = statistics.median(r_tail_s)
                        c_med_s = statistics.median(c_tail_s)
                        if r2_ms_s is not None and c2_ms_s is not None and len(r2_ms_s) >= n_cmp_s and len(c2_ms_s) >= n_cmp_s:
                            r2_tail_s = r2_ms_s[20:n_cmp_s] if n_cmp_s > 20 else r2_ms_s[:n_cmp_s]
                            c2_tail_s = c2_ms_s[20:n_cmp_s] if n_cmp_s > 20 else c2_ms_s[:n_cmp_s]
                            r_med_s = 0.5 * (r_med_s + statistics.median(r2_tail_s))
                            c_med_s = 0.5 * (c_med_s + statistics.median(c2_tail_s))
                            r_rmed_s = 0.5 * (r_rmed_s + float(r2_rmed_s))
                            c_rmed_s = 0.5 * (c_rmed_s + float(c2_rmed_s))
                        diffs_s = [abs(c_ls_s[i] - r_ls_s[i]) for i in range(n_cmp_s)]
                        s1_dl = diffs_s[0]
                        mx_dl = max(diffs_s)
                        mx_st = int(diffs_s.index(mx_dl) + 1)
                        fn_dl = diffs_s[-1]
                        t10_dl = abs(
                            sum(c_ls_s[max(0, n_cmp_s - 10):n_cmp_s]) / min(10, n_cmp_s)
                            - sum(r_ls_s[max(0, n_cmp_s - 10):n_cmp_s]) / min(10, n_cmp_s)
                        )
                        self_tag = ""
                        extra_abba = {}
                        if r2_ls_s is not None and c2_ls_s is not None and len(r2_ls_s) >= n_cmp_s and len(c2_ls_s) >= n_cmp_s:
                            sb_diffs = [abs(r2_ls_s[i] - r_ls_s[i]) for i in range(n_cmp_s)]
                            sc_diffs = [abs(c2_ls_s[i] - c_ls_s[i]) for i in range(n_cmp_s)]
                            sb_mx, sb_fn = max(sb_diffs), sb_diffs[-1]
                            sc_mx, sc_fn = max(sc_diffs), sc_diffs[-1]
                            d_12 = [abs(c_ls_s[i] - r2_ls_s[i]) for i in range(n_cmp_s)]
                            d_21 = [abs(c2_ls_s[i] - r_ls_s[i]) for i in range(n_cmp_s)]
                            d_22 = [abs(c2_ls_s[i] - r2_ls_s[i]) for i in range(n_cmp_s)]
                            cp_mx = [mx_dl, max(d_12), max(d_21), max(d_22)]
                            cp_fn = [fn_dl, d_12[-1], d_21[-1], d_22[-1]]
                            mc_mx, mc_fn = min(cp_mx), min(cp_fn)
                            extra_abba = {
                                "abba_4arm": True,
                                "self_base_max_abs_dloss": float(f"{sb_mx:.6e}"),
                                "self_base_final_abs_dloss": float(f"{sb_fn:.6e}"),
                                "self_cand_max_abs_dloss": float(f"{sc_mx:.6e}"),
                                "self_cand_final_abs_dloss": float(f"{sc_fn:.6e}"),
                                "min_cross_max_abs_dloss": float(f"{mc_mx:.6e}"),
                                "min_cross_final_abs_dloss": float(f"{mc_fn:.6e}"),
                                "cross_max_4pairs": [round(v, 6) for v in cp_mx],
                                "cross_final_4pairs": [round(v, 6) for v in cp_fn],
                            }
                            self_tag = (
                                f" | self_band base(max={sb_mx:.4f},fin={sb_fn:.4f}) cand(max={sc_mx:.4f},fin={sc_fn:.4f})"
                                f" | min_cross(max={mc_mx:.4f},fin={mc_fn:.4f})"
                                f" pairs=[{cp_mx[0]:.3f}/{cp_fn[0]:.3f},{cp_mx[1]:.3f}/{cp_fn[1]:.3f},{cp_mx[2]:.3f}/{cp_fn[2]:.3f},{cp_mx[3]:.3f}/{cp_fn[3]:.3f}]"
                            )
                        sp_s = r_med_s / max(1e-9, c_med_s)
                        dm_s = r_med_s - c_med_s
                        ex_sum = {
                            "shape": ex_sh,
                            "steps_recorded": n_cmp_s,
                            "warmup_skipped": 20 if n_cmp_s > 20 else 0,
                            "ref_median_step_max_rank_ms": round(r_med_s, 3),
                            "cand_median_step_max_rank_ms": round(c_med_s, 3),
                            "ref_max_rank_median_ms": round(r_rmed_s, 3),
                            "cand_max_rank_median_ms": round(c_rmed_s, 3),
                            "ref_p10_ms": round(float(np.percentile(r_tail_s, 10)), 3),
                            "ref_p90_ms": round(float(np.percentile(r_tail_s, 90)), 3),
                            "cand_p10_ms": round(float(np.percentile(c_tail_s, 10)), 3),
                            "cand_p90_ms": round(float(np.percentile(c_tail_s, 90)), 3),
                            "ref_peak_mem_gb": round(r_mem_s, 3),
                            "cand_peak_mem_gb": round(c_mem_s, 3),
                            "ref_peak_reserved_gb": round(r_rsv_s, 3),
                            "cand_peak_reserved_gb": round(c_rsv_s, 3),
                            "delta_ms_per_step": round(dm_s, 3),
                            "speedup_x": round(sp_s, 5),
                            "ref_step1_loss": round(r_ls_s[0], 6),
                            "cand_step1_loss": round(c_ls_s[0], 6),
                            "ref_final_loss": round(r_ls_s[n_cmp_s - 1], 6),
                            "cand_final_loss": round(c_ls_s[n_cmp_s - 1], 6),
                            "step1_abs_dloss": float(f"{s1_dl:.6e}"),
                            "max_abs_dloss": float(f"{mx_dl:.6e}"),
                            "max_abs_dloss_step": mx_st,
                            "final_abs_dloss": float(f"{fn_dl:.6e}"),
                            "tail10_abs_dloss": float(f"{t10_dl:.6e}"),
                            "pass_step1_1e4": bool(s1_dl <= 1e-4),
                            "pass_max_0p14": bool(mx_dl <= 0.14),
                            "pass_final_0p01": bool(fn_dl <= 0.01),
                            "pass_faster": bool(c_med_s < r_med_s),
                            **extra_abba,
                        }
                        t_ln_s = (
                            f"[a4_timing] Area A4 Joint (Part A+B+C) SM90 Triton: {sp_s:.4f}x faster at {ex_sh} "
                            f"| ref={r_med_s:.2f} ms/step -> cand={c_med_s:.2f} ms/step "
                            f"(delta={-dm_s:+.2f} ms/step; max_rank_med: {r_rmed_s:.2f} -> {c_rmed_s:.2f} ms) "
                            f"| mem {r_mem_s:.2f} -> {c_mem_s:.2f} GiB"
                        )
                        p_ln_s = (
                            f"[a4_parity] shape={ex_sh} steps={n_cmp_s} "
                            f"| step1 |dL|={s1_dl:.3e} (<=1e-4: {s1_dl <= 1e-4}) "
                            f"| max |dL|={mx_dl:.5f}@{mx_st} (<=0.14: {mx_dl <= 0.14}) "
                            f"| final |dL|={fn_dl:.5f} (<=0.01: {fn_dl <= 0.01}) "
                            f"| tail10 |dL|={t10_dl:.5f}{self_tag}"
                        )
                        print(t_ln_s, flush=True)
                        print(p_ln_s, flush=True)
                        KP.note(t_ln_s)
                        KP.note(p_ln_s)
                        _record_a4_line(t_ln_s)
                        _record_a4_line(p_ln_s)
                    except Exception:
                        traceback.print_exc()
                        ex_sum = None
                del model_s, opt_s, mtp_mod_s, mtp_opt_s, mtp_ws_s, ce_ws_s, gW_acc_s, mtp_flat_buf_s, mtp_flat_views_s
                return ex_sum

            for ex_sh in extra_shapes_list:
                ex_res = _run_extra_shape_200(ex_sh)
                gc.collect()
                torch.cuda.empty_cache()
                if rank == 0 and ex_res is not None:
                    all_a4_summaries[ex_sh] = ex_res
                    try:
                        with open(os.path.join(args.out, "a4_parity_timing.json"), "w", encoding="utf-8") as f:
                            json.dump({"primary": raw_shape, "shapes": all_a4_summaries}, f, indent=2)
                    except Exception:
                        traceback.print_exc()

        if rank == 0:
            try:
                if hasattr(M, "inkling_attn_fused") and hasattr(M.inkling_attn_fused, "_gl_atexit"):
                    M.inkling_attn_fused._gl_atexit()
                    if hasattr(M.inkling_attn_fused, "_GL_REPORT"):
                        M.inkling_attn_fused._GL_REPORT.clear()
                print("TRAIN_DONE", json.dumps(meta_end), flush=True)
                KP.report()
                _emit_a4_final_summary(force=True)
            except Exception:
                traceback.print_exc()
        if loader is not None:
            loader.stop()
            loader = None
        if stream is not None:
            stream.toks.clear()
            stream.cats.clear()
            stream = None
        if use_ddp and dist.is_initialized():
            dist.barrier()
        if rank == 0 and tmp_store_dir and os.path.isdir(tmp_store_dir):
            shutil.rmtree(tmp_store_dir, ignore_errors=True)
            tmp_store_dir = None
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
    finally:
        if loader is not None:
            loader.stop()
        if logf is not None:
            logf.close()
        if stream is not None:
            stream.toks.clear()
            stream.cats.clear()
            stream = None
        if rank == 0 and tmp_store_dir and os.path.isdir(tmp_store_dir):
            shutil.rmtree(tmp_store_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
