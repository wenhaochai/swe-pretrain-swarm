"""Area A9 (`sr-36` Part C v3.1 + Unified A9 v9.4 = `Part A v4 + Part B v7.4 + Part C v3.1`)
Live-`1.2B` `gd_a2` + Stripped Fixed-Mode `sac_full` 40-Step Live-Checkpoint `ABBA`,
Bidirectional Segment-Boundary Hot-Swap, `<= 72.0 GiB` Reserved-HBM Audit, and RS Bucket Sweep.

Designed directly for `@nanotb-host`'s live `1.2B` stack after step `29,986` (`#8ed854e #32` + `#aad67c1 #33`)
targeting the next `1.2B` boundary at step `35,983` (`<= 72.0 GiB` peak reserved cap):
  1. `run_gpu_sm90_unit_and_ckpt_tests` (runs in `< 4 s` in BOTH smoke & full runs):
     - 8-rank NCCL SM90 pure-FP32 (`allow_tf32=False`) fwd+bwd+step+SWA/EMA unit parity (`<= 1e-5`)
       across Stock `OFF`, standalone `Part C v3.1`, and `Unified A9 v9.4`.
     - Direct SM90 Triton 2-group FP64 norm + fused clipped AdamW verification + 64B zero-copy `non_2d` check.
     - 3-way `rank_state_dict() <-> load_rank_state_dict()` cross-layout (`Stock <-> Part A v4`) handoff.
     - 8-rank CUDA SM90 **Host-Stripped `sac_full`** stream-safety + callback-trace (`['blk0_entry',
       'blk0_pre_mlp', 'blk1_entry', 'head_wait']`) + NaN-shard-poison check (`poison_nan == False`),
       with `sr43_sac_ckpt._fire_a9_pre_mlp_cb` stripped to no-op, `sac_mm_linear_swiglu` unwrapped, and
       `M.grad_ckpt` wired directly to `sac_full_block` (`#aad67c1 #33` item 5).
  2. `run_1p2b_gda2_sac_abba_and_sweep` (runs on 8xH100 SM90 in full benchmark mode):
     - Configures `1.2B` (`18, 2048, 5696, 16/4, 128; B=32, micro=1, T=32,768`) with `gd_a2`
       (`inkling_attn_fused.set_a2_attn_mode("gd_a2")`) + host-stripped fixed-mode `sac_full`.
     - Advances `Stock OFF` for 20 real-data steps (`steps 1..20`) so Muon/Adam/SWA/EMA states are realistic
       non-zero post-warmup states, and snapshots `(snap_model_sd, snap_rank_sd, snap_shared_sd)` to CPU.
     - Verifies on real `1.2B` stripped `sac_full` that `Unified A9 v9.4` step-1 trace is
       `['blk0_entry', 'blk0_pre_mlp', 'blk1_entry', 'head_wait']`.
     - Runs 4-arm **Live-Checkpoint 40-Step `ABBA` (`OFF_0`, `A9_V94_0`, `A9_V94_1`, `OFF_1`)** from step 20
       (`steps 21..60`, median of `steps 11..40` per arm — exact `#8ed854e #32` / `#aad67c1 #33` protocol),
       instantiating a fresh `ShardedInklingMuonH` + `empty_cache()` + `reset_peak_memory_stats()` per arm
       so both `alloc_gb` and `reserved_gb` (`<= 72.0 GiB` gate) reflect true standalone production footprint.
     - Verifies **reverse boundary hot-swap (`Unified A9 v9.4` step-60 `rank_state_dict()` -> `Stock OFF`
       `load_rank_state_dict()` -> step 61)** (`reverse_hotswap_step61_abs_dloss <= 1e-4`).
     - Benchmarks fresh-allocator 20-step (`10` warm + `10` timed) arms from step 20 for standalone
       `Part C v3.1` (`rs=0, ag=0, z1=1`), `Part B v7.4 + Part C v3.1` (`rs=0, ag=1, z1=1`), and the Rule-13
       RS `(lpb, tail_l0)` bucket sweep (`[(3, True), (4, True), (5, True), (6, True), (9, True), (5, False)]`).
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import os
import statistics
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_raw_ckpt

import cuda_kernels as CK
import inkling_attn_fused
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr27_comm_ag
import sr35_static_sconv_kv
import sr36_zero1_adam as Z1
import sr43_sac_ckpt
import sr54_comm_rs


BUCKET_SWEEP_1P2B = [
    (3, True),
    (4, True),
    (5, True),
    (6, True),
    (9, True),
    (5, False),
]
LAYER_MB_1P2B = 201.33
AUTO_LPB_1P2B = 5
RESERVED_CAP_GIB = 72.0


def summarize_ms(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "median": 0.0, "p10": 0.0, "p90": 0.0, "mean": 0.0}
    sv = sorted(float(x) for x in vals)
    n = len(sv)
    return {
        "n": n,
        "median": round(float(statistics.median(sv)), 3),
        "p10": round(sv[max(0, int(0.10 * (n - 1)))], 3),
        "p90": round(sv[min(n - 1, int(0.90 * (n - 1)))], 3),
        "mean": round(float(sum(sv) / n), 3),
    }


def _rms_diff(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))


def install_host_stripped_sac_full(model_mod, *, compile_helpers: bool) -> dict:
    """Configure `M.grad_ckpt` to match `@nanotb-host`'s `#aad67c1 #33` item 5 stripped fixed-mode `sac_full` port:
      - Zero `inkling_ckpt.dispatch_block` / `INKLING_CKPT_MODE` / auto planner / VRAM cap / CUDA-graph detection.
      - Zero A9 hooks inside `sr43_sac_ckpt` (`_fire_a9_pre_mlp_cb` replaced with no-op and `sac_mm_linear_swiglu`
        unwrapped to raw `_SacMmLinearSwigluFn` / inner fn), proving `Part B v7.4` works purely through outer
        `M.grad_ckpt` + `M._BLOCK_AR` / `M._IAR2.block_attn_res_rms_norm` (`blk0.mlp_res_query`).
    Returns saved state dict for clean restoration.
    """
    saved = {
        "grad_ckpt": getattr(model_mod, "grad_ckpt", None),
        "fire_cb": getattr(sr43_sac_ckpt, "_fire_a9_pre_mlp_cb", None),
        "sac_mm_fn": getattr(sr43_sac_ckpt, "sac_mm_linear_swiglu", None),
    }
    if compile_helpers and torch.cuda.is_available():
        sr43_sac_ckpt.compile_sac_helpers()

    sr43_sac_ckpt._fire_a9_pre_mlp_cb = lambda _wg: None
    cur_sac_mm = getattr(sr43_sac_ckpt, "sac_mm_linear_swiglu", None)
    if getattr(cur_sac_mm, "_sr27_is_mlp_wrapper", False):
        sr43_sac_ckpt.sac_mm_linear_swiglu = cur_sac_mm._sr27_inner_fn

    def _host_stripped_grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if isinstance(fn, model_mod.Block) and not kw:
            return sr43_sac_ckpt.sac_full_block(model_mod, fn, *args)
        if not torch.is_grad_enabled():
            return fn(*args, **kw)
        return _torch_raw_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)

    model_mod.grad_ckpt = _host_stripped_grad_ckpt
    return saved


def restore_from_stripped_sac_full(model_mod, saved: dict) -> None:
    if saved.get("fire_cb") is not None:
        sr43_sac_ckpt._fire_a9_pre_mlp_cb = saved["fire_cb"]
    if saved.get("sac_mm_fn") is not None:
        sr43_sac_ckpt.sac_mm_linear_swiglu = saved["sac_mm_fn"]
    if saved.get("grad_ckpt") is not None:
        model_mod.grad_ckpt = saved["grad_ckpt"]


def _save_a4_state(model_mod) -> dict:
    return {
        "g2_epilogue": getattr(model_mod, "G2_EPILOGUE", False),
        "g2_kernel": getattr(model_mod, "G2_KERNEL", False),
        "g2_bwd2": getattr(model_mod, "G2_BWD2", 0),
        "g2_boundary": getattr(model_mod, "G2_BOUNDARY", False),
        "g8_accum": getattr(model_mod, "G8_ACCUM", False),
        "use_kv_sconv": getattr(model_mod, "USE_KV_SCONV", False),
        "sconv_mode": getattr(inkling_sconv, "MODE", 0),
        "sconv_fwd_impl": dict(getattr(inkling_sconv, "FWD_IMPL", {})),
        "sconv_bwd_impl": dict(getattr(inkling_sconv, "BWD_IMPL", {})),
        "static_bwd_impl": dict(getattr(inkling_static_sconv, "BWD_IMPL", {})),
        "res_bwd_impl": dict(getattr(inkling_static_sconv, "RES_BWD_IMPL", {})),
        "res3_bwd_impl": dict(getattr(inkling_static_sconv, "RES3_BWD_IMPL", {})),
        "a2_mode": getattr(inkling_attn_fused, "_A2_ATTN_MODE", "gd_g1"),
    }


def _restore_a4_state(model_mod, st: dict) -> None:
    inkling_attn_fused.set_a2_attn_mode(str(st.get("a2_mode", "gd_g1")))
    if hasattr(model_mod, "set_a4_enabled"):
        model_mod.set_a4_enabled(bool(st.get("g2_kernel", False)))
    model_mod.G2_EPILOGUE = bool(st.get("g2_epilogue", False))
    model_mod.G2_KERNEL = bool(st.get("g2_kernel", False))
    model_mod.G2_BWD2 = int(st.get("g2_bwd2", 0))
    model_mod.G2_BOUNDARY = bool(st.get("g2_boundary", False))
    model_mod.G8_ACCUM = bool(st.get("g8_accum", False))
    if hasattr(model_mod, "set_kv_sconv_mode"):
        model_mod.set_kv_sconv_mode(bool(st.get("use_kv_sconv", False)))
    if hasattr(inkling_sconv, "set_mode"):
        inkling_sconv.set_mode(int(st.get("sconv_mode", 0)))
    inkling_sconv.FWD_IMPL.clear()
    inkling_sconv.FWD_IMPL.update(st.get("sconv_fwd_impl", {}))
    inkling_sconv.BWD_IMPL.clear()
    inkling_sconv.BWD_IMPL.update(st.get("sconv_bwd_impl", {}))
    inkling_static_sconv.BWD_IMPL.clear()
    inkling_static_sconv.BWD_IMPL.update(st.get("static_bwd_impl", {}))
    if hasattr(inkling_static_sconv, "RES_BWD_IMPL"):
        inkling_static_sconv.RES_BWD_IMPL.clear()
        inkling_static_sconv.RES_BWD_IMPL.update(st.get("res_bwd_impl", {}))
    if hasattr(inkling_static_sconv, "RES3_BWD_IMPL"):
        inkling_static_sconv.RES3_BWD_IMPL.clear()
        inkling_static_sconv.RES3_BWD_IMPL.update(st.get("res3_bwd_impl", {}))


def configure_live_a4_deterministic(
    *,
    device: torch.device,
    rank: int,
    world: int,
    hid_c: int,
    kv_heads: int,
    hd: int,
    N_micro: int,
    run_selectors: bool,
) -> dict:
    """Enable `@sr-24` Area A4 (`ea0ce6adb`: Part A `static_sconv_res`/`static_sconv_scale`, Part B
    `dynamic_sconv_kv_proj`, Part C `sr35_static_sconv_kv`) on `@nanotb-host`'s live `1.2B` `gd_a2 + sac_full` stack
    (`#aad67c1 #37/#38`), pinning Part B's backward to `@nanotb-host`'s exact deterministic non-atomic launch config
    `"scan_r32_u1_w1"` (`ATOMIC_DSW == 0`, `#dbc99fe #25` Note 4).
    """
    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    kv_c = int(kv_heads) * int(hd)
    cs_list = sorted({int(hid_c), kv_c})
    g2_lv = 4
    kv_fwd_impl = getattr(sr35_static_sconv_kv, "FWD_KV_IMPL", "default")
    kv_bwd_impl = getattr(sr35_static_sconv_kv, "BWD_KV_IMPL", "default")

    if run_selectors and device.type == "cuda":
        if hasattr(inkling_static_sconv, "select_bwd_impl"):
            obj = [{c: "sr54" for c in cs_list}]
            if rank == 0:
                try:
                    ch, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=int(N_micro), iters=15)
                    obj = [ch]
                except Exception:
                    traceback.print_exc()
                    sys.stderr.flush()
            if world > 1:
                dist.broadcast_object_list(obj, src=0)
            inkling_static_sconv.BWD_IMPL.clear()
            inkling_static_sconv.BWD_IMPL.update(obj[0])

        g2_lv = 0
        if hasattr(inkling_static_sconv, "select_res_bwd_impl"):
            o2 = [{}]
            if rank == 0:
                try:
                    c2, _ = inkling_static_sconv.select_res_bwd_impl(device, [int(hid_c)], N=int(N_micro), iters=15)
                    o2 = [c2]
                except Exception:
                    traceback.print_exc()
                    sys.stderr.flush()
            if world > 1:
                dist.broadcast_object_list(o2, src=0)
            inkling_static_sconv.RES_BWD_IMPL.clear()
            inkling_static_sconv.RES_BWD_IMPL.update(o2[0])
            if o2[0]:
                g2_lv = 1
        if hasattr(inkling_static_sconv, "select_res3_bwd_impl"):
            o3 = [{}]
            if rank == 0:
                try:
                    c3, _ = inkling_static_sconv.select_res3_bwd_impl(device, [int(hid_c)], N=int(N_micro), iters=15)
                    o3 = [c3]
                except Exception:
                    traceback.print_exc()
                    sys.stderr.flush()
            if world > 1:
                dist.broadcast_object_list(o3, src=0)
            inkling_static_sconv.RES3_BWD_IMPL.clear()
            inkling_static_sconv.RES3_BWD_IMPL.update(o3[0])
            if o3[0]:
                g2_lv = 2
        if g2_lv >= 2 and hasattr(inkling_static_sconv, "check_res4_bwd"):
            o4 = [[]]
            if rank == 0:
                try:
                    ok4, _ = inkling_static_sconv.check_res4_bwd(device, [int(hid_c)], N=int(N_micro))
                    o4 = [list(ok4 or [])]
                except Exception:
                    traceback.print_exc()
                    sys.stderr.flush()
            if world > 1:
                dist.broadcast_object_list(o4, src=0)
            if int(hid_c) in (o4[0] or []):
                g2_lv = 3
        if g2_lv >= 3 and hasattr(inkling_static_sconv, "check_scale3"):
            o5 = [[]]
            if rank == 0:
                try:
                    ok5, _ = inkling_static_sconv.check_scale3(device, [int(hid_c)], N=int(N_micro))
                    o5 = [list(ok5 or [])]
                except Exception:
                    traceback.print_exc()
                    sys.stderr.flush()
            if world > 1:
                dist.broadcast_object_list(o5, src=0)
            if int(hid_c) in (o5[0] or []):
                g2_lv = 4

        if hasattr(sr35_static_sconv_kv, "select_kv_impl"):
            kv_o = [sr35_static_sconv_kv.FWD_KV_IMPL, sr35_static_sconv_kv.BWD_KV_IMPL]
            if rank == 0:
                try:
                    fk, bk, _ = sr35_static_sconv_kv.select_kv_impl(int(N_micro), kv_c, device=device, warmup=5, iters=15)
                    kv_o = [fk, bk]
                except Exception:
                    traceback.print_exc()
                    sys.stderr.flush()
            if world > 1:
                dist.broadcast_object_list(kv_o, src=0)
            kv_fwd_impl, kv_bwd_impl = kv_o[0], kv_o[1]
            sr35_static_sconv_kv.FWD_KV_IMPL = kv_fwd_impl
            sr35_static_sconv_kv.BWD_KV_IMPL = kv_bwd_impl
            sr35_static_sconv_kv.FWD_KV_BY_C[kv_c] = kv_fwd_impl
            sr35_static_sconv_kv.BWD_KV_BY_C[kv_c] = kv_bwd_impl

        if hasattr(inkling_sconv, "select_impl"):
            cur_dyn_shape = (int(N_micro), int(kv_heads), int(hd), int(hid_c))
            d_obj = [{}, {}]
            if rank == 0:
                try:
                    f_ch, b_ch, _ = inkling_sconv.select_impl(device, [cur_dyn_shape], N=int(N_micro), iters=15)
                    d_obj = [f_ch, b_ch]
                except Exception:
                    traceback.print_exc()
                    sys.stderr.flush()
            if world > 1:
                dist.broadcast_object_list(d_obj, src=0)
            inkling_sconv.FWD_IMPL.clear()
            inkling_sconv.FWD_IMPL.update(d_obj[0])
            inkling_sconv.BWD_IMPL.clear()
            inkling_sconv.BWD_IMPL.update(d_obj[1])

    M.set_a4_enabled(True)
    M.G2_EPILOGUE = True
    M.G2_KERNEL = True
    M.G2_BWD2 = min(g2_lv, 3)
    M.G2_BOUNDARY = bool(g2_lv >= 4)
    M.set_kv_sconv_mode(True)
    inkling_sconv.set_mode(1)

    # Pin Part B `dynamic_sconv` backward to `@nanotb-host`'s exact deterministic non-atomic `"scan_r32_u1_w1"`
    # (`ATOMIC_DSW == 0`, `#dbc99fe #25` Note 4 & `#aad67c1 #38`), scrubbing any `_at` atomic entries.
    bwd_vars = getattr(inkling_sconv, "BWD_VARIANTS", {})
    for k_existing, v_existing in list(inkling_sconv.BWD_IMPL.items()):
        cfg_tup = bwd_vars.get(v_existing)
        if cfg_tup is None or int(cfg_tup[5]) != 0:
            inkling_sconv.BWD_IMPL[k_existing] = "scan_r32_u1_w1"
    for k_pin in (
        ("kv", int(N_micro), int(kv_heads), int(hd)),
        ("kv", int(kv_heads), int(hd)),
        (int(N_micro), int(kv_heads), int(hd)),
        (int(kv_heads), int(hd)),
    ):
        inkling_sconv.BWD_IMPL[k_pin] = "scan_r32_u1_w1"

    if device.type == "cuda":
        torch.cuda.empty_cache()

    packed_on = bool(inkling_sconv.use_packed_kv_proj(int(N_micro), int(kv_heads), int(hd)))
    return {
        "a4_commit": "ea0ce6adb",
        "g2_epilogue": bool(M.G2_EPILOGUE),
        "g2_kernel": bool(M.G2_KERNEL),
        "g2_bwd2": int(M.G2_BWD2),
        "g2_boundary": bool(M.G2_BOUNDARY),
        "res3_bwd_impl": dict(getattr(inkling_static_sconv, "RES3_BWD_IMPL", {})),
        "use_kv_sconv": bool(M.USE_KV_SCONV),
        "kv_sconv_fwd": str(kv_fwd_impl),
        "kv_sconv_bwd": str(kv_bwd_impl),
        "dyn_sconv_mode": int(getattr(inkling_sconv, "MODE", 0)),
        "dyn_sconv_packed_kv_proj": packed_on,
        "dyn_sconv_bwd_pinned": inkling_sconv.BWD_IMPL.get(("kv", int(N_micro), int(kv_heads), int(hd))),
        "dyn_sconv_bwd_atomic_dsw": int(
            bwd_vars[inkling_sconv.BWD_IMPL[("kv", int(N_micro), int(kv_heads), int(hd))]][5]
        ),
    }


def _verify_sr36_triton_2group_cuda(device: torch.device) -> dict:
    """Direct SM90 unit check of the 3 Triton kernels in `sr36_zero1_adam.py`."""
    g = torch.Generator(device="cpu")
    g.manual_seed(20261205)
    is_cpu = (device.type == "cpu")
    emb_rows, D = (37, 32) if is_cpu else (507, 128)
    emb_pad_rows = 40 if is_cpu else 512
    n2d_valid = 307 if is_cpu else 9003
    n2d_pad = 312 if is_cpu else 9008
    tile = 256 if is_cpu else Z1.ZeRO1AdamController.SQ_TILE
    blk = 128 if is_cpu else Z1.ZeRO1AdamController.SQ_BLOCK
    ublk = 128 if is_cpu else Z1.ZeRO1AdamController.UPD_BLOCK

    g0 = (torch.randn((emb_pad_rows, D), generator=g, dtype=torch.float32) * 3.5).to(device)
    g0[emb_rows:].fill_(999.0)
    g1 = (torch.randn((n2d_pad,), generator=g, dtype=torch.float32) * 0.7).to(device)
    g1[n2d_valid:].fill_(-777.0)

    n_tiles_emb = (emb_rows * D + tile - 1) // tile
    n_tiles_n2d = (n2d_valid + tile - 1) // tile
    partials = torch.zeros(n_tiles_emb + n_tiles_n2d, dtype=torch.float64, device=device)
    sq_pair = torch.zeros(2, dtype=torch.float64, device=device)

    Z1._sr36_partial_sq_2group_kernel[(n_tiles_emb + n_tiles_n2d,)](
        g0, g1, partials, emb_rows * D, n2d_valid,
        N_TILES_EMB=n_tiles_emb, TILE=tile, BLOCK=blk, num_warps=4,
    )
    Z1._sr36_reduce_partials_2group_kernel[(2,)](
        partials, sq_pair, n_tiles_emb, n_tiles_n2d, BLOCK_RED=512, num_warps=4,
    )
    ref_sq0 = g0[:emb_rows].double().square().sum()
    ref_sq1 = g1[:n2d_valid].double().square().sum()
    max_sq_diff = max(
        abs(float((sq_pair[0] - ref_sq0).item())),
        abs(float((sq_pair[1] - ref_sq1).item())),
    )

    p0_init = (torch.randn((emb_pad_rows, D), generator=g, dtype=torch.float32) * 0.02).to(device)
    p1_init = (torch.randn((n2d_pad,), generator=g, dtype=torch.float32) * 0.02).to(device)
    p0_ref = nn.Parameter(p0_init.clone())
    p1_ref = nn.Parameter(p1_init.clone())
    p0_tri = p0_init.clone()
    p1_tri = p1_init.clone()
    m0_tri = torch.zeros_like(p0_tri)
    v0_tri = torch.zeros_like(p0_tri)
    m1_tri = torch.zeros_like(p1_tri)
    v1_tri = torch.zeros_like(p1_tri)
    gnorm_out = torch.zeros(2, dtype=torch.float32, device=device)
    st0 = torch.zeros((), dtype=torch.float32, device=device)
    st1 = torch.zeros((), dtype=torch.float32, device=device)

    b1, b2, eps, mgn, emb_wd, lr = 0.9, 0.98, 1e-8, 1.0, 0.04, 0.0072
    adam_ref = torch.optim.AdamW(
        [
            {"params": [p0_ref], "lr": lr, "weight_decay": emb_wd},
            {"params": [p1_ref], "lr": lr, "weight_decay": 0.0},
        ],
        betas=(b1, b2),
        eps=eps,
        fused=(device.type == "cuda"),
    )

    max_adam_diff = 0.0
    grad_unmutated = True
    for step_t in (1, 2, 3):
        g0_s = (torch.randn((emb_pad_rows, D), generator=g, dtype=torch.float32) * (4.0 if step_t == 1 else 0.1)).to(device)
        g0_s[emb_rows:].zero_()
        g1_s = (torch.randn((n2d_pad,), generator=g, dtype=torch.float32) * (0.2 if step_t == 1 else 2.5)).to(device)
        g1_s[n2d_valid:].zero_()

        Z1._sr36_partial_sq_2group_kernel[(n_tiles_emb + n_tiles_n2d,)](
            g0_s, g1_s, partials, emb_rows * D, n2d_valid,
            N_TILES_EMB=n_tiles_emb, TILE=tile, BLOCK=blk, num_warps=4,
        )
        Z1._sr36_reduce_partials_2group_kernel[(2,)](
            partials, sq_pair, n_tiles_emb, n_tiles_n2d, BLOCK_RED=512, num_warps=4,
        )
        gn0 = sq_pair[0].clamp(min=0.0).sqrt().float()
        gn1 = sq_pair[1].clamp(min=0.0).sqrt().float()
        p0_ref.grad = g0_s.clone() * torch.clamp(mgn / gn0.clamp(min=1e-12), max=1.0)
        p1_ref.grad = g1_s.clone() * torch.clamp(mgn / gn1.clamp(min=1e-12), max=1.0)
        adam_ref.step()

        g0_orig = g0_s.clone()
        bc1 = 1.0 - (b1 ** step_t)
        bc2_sqrt = math.sqrt(1.0 - (b2 ** step_t))
        n_upd_0 = (p0_tri.numel() + ublk - 1) // ublk
        n_upd_1 = (p1_tri.numel() + ublk - 1) // ublk
        Z1._sr36_clipped_adamw_2group_kernel[(n_upd_0 + n_upd_1,)](
            sq_pair, gnorm_out, st0, st1, float(step_t), float(step_t),
            p0_tri, g0_s, m0_tri, v0_tri, p0_tri.numel(), 1.0 - lr * emb_wd, lr / bc1, bc2_sqrt,
            p1_tri, g1_s, m1_tri, v1_tri, p1_tri.numel(), lr / bc1, bc2_sqrt,
            mgn, b1, 1.0 - b1, b2, 1.0 - b2, eps,
            N_UPD_EMB=n_upd_0, HAS_N2D=True, WRITE_STEP_GPU=(device.type == "cuda"), BLOCK_UPD=ublk, num_warps=4,
        )
        grad_unmutated = grad_unmutated and bool(torch.equal(g0_s, g0_orig))
        max_adam_diff = max(
            max_adam_diff,
            float((p0_tri - p0_ref.detach()).abs().max().item()),
            float((p1_tri - p1_ref.detach()).abs().max().item()),
            float((m0_tri - adam_ref.state[p0_ref]["exp_avg"]).abs().max().item()),
            float((v0_tri - adam_ref.state[p0_ref]["exp_avg_sq"]).abs().max().item()),
        )
    if not (max_sq_diff <= 1e-7 and max_adam_diff <= 1e-6 and grad_unmutated):
        raise RuntimeError(
            f"SR36 Triton 2-group check failed: sq_diff={max_sq_diff}, adam_diff={max_adam_diff}, unmutated={grad_unmutated}"
        )
    return {
        "max_sq_f64_diff": round(max_sq_diff, 12),
        "max_adamw_fp32_diff": round(max_adam_diff, 10),
        "grad_unmutated": grad_unmutated,
    }


class _GpuUnitLayer(nn.Module):
    """7-Muon-matrix layer exercising `bucket0`, `bucket1`, and 5-group `bucket2` (`w_act_b2_slab`)."""
    def __init__(self, d: int, inter: int):
        super().__init__()
        kv = d // 2
        self.ln1 = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.gate_3d = nn.Parameter(torch.randn(2, 2, d // 4, dtype=torch.float32) * 0.02)
        self.q_proj = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.k_proj = nn.Linear(d, kv, bias=False, dtype=torch.float32)
        self.v_proj = nn.Linear(d, kv + 16, bias=False, dtype=torch.float32)
        self.o_proj = nn.Linear(kv + 16, d, bias=False, dtype=torch.float32)
        self.up_proj = nn.Linear(d, inter, bias=False, dtype=torch.float32)
        self.down_proj = nn.Linear(inter, d, bias=False, dtype=torch.float32)
        self.aux_proj = nn.Linear(d, d // 2 + 8, bias=False, dtype=torch.float32)
        self.aux_out = nn.Linear(d // 2 + 8, d, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = x.float() * self.ln1 + self.gate_3d.mean()
        q = F.linear(xn, self.q_proj.weight.float())
        k = F.linear(xn, self.k_proj.weight.float())
        v = F.linear(xn, self.v_proj.weight.float())
        att = F.linear(F.silu(v) + k.mean(dim=-1, keepdim=True) + q.mean(dim=-1, keepdim=True), self.o_proj.weight.float())
        mlp = F.linear(F.silu(F.linear(xn, self.up_proj.weight.float())), self.down_proj.weight.float())
        aux = F.linear(F.silu(F.linear(xn, self.aux_proj.weight.float())), self.aux_out.weight.float())
        return (x + att + mlp + aux).float()


class _GpuUnitHybridModel(nn.Module):
    def __init__(self, vocab: int = 512, hidden: int = 128, inter: int = 256, n_layers: int = 6):
        super().__init__()
        self.vocab_size = vocab
        self.hidden_dim = hidden
        self.c = {"n_layers": n_layers, "hidden": hidden, "inter": inter}
        self.embed = nn.Embedding(vocab, hidden, dtype=torch.float32)
        self.embed.weight.data.normal_(0.0, 0.02)
        self.layers = nn.ModuleList([_GpuUnitLayer(hidden, inter) for _ in range(n_layers)])
        self.final_ln = nn.Parameter(torch.ones(hidden, dtype=torch.float32))
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=torch.float32)
        self.lm_head.weight.data.normal_(0.0, 0.02)
        self._ws_dirty = True
        sr = torch.arange(vocab, dtype=torch.long).unsqueeze(1).repeat(1, 3)
        for v in range(min(32, vocab)):
            sr[v, 0] = (v * 3 + 1) % vocab
            sr[v, 1] = (v * 5 + 2) % vocab
            sr[v, 2] = (v * 7 + 3) % vocab
        self.register_buffer("surface_rows", sr)
        self.register_buffer("head_surface_rows", sr.clone())

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        h = LEX.embed(ids, self.embed.weight, self.surface_rows).float()
        for blk in self.layers:
            h = blk(h)
        return h * self.final_ln


def _unit_step(model, opt, rank: int, world: int, step_idx: int, n_micro: int, device: torch.device):
    V = model.vocab_size
    opt.zero_grads()
    gW_acc = torch.zeros((opt.head_vocab_pad, model.hidden_dim), dtype=torch.float32, device=device)
    for m_i in range(n_micro):
        g = torch.Generator(device="cpu")
        g.manual_seed(50000 * step_idx + 500 * m_i + rank)
        ids = torch.randint(0, V, (4, 32), generator=g).to(device)
        tgt = torch.randint(0, V, (4 * 32,), generator=g).to(device)
        h = model.hidden(ids).reshape(-1, model.hidden_dim)
        w_head = opt.head_act.float()
        logits = h.float() @ w_head.t()
        loss = F.cross_entropy(logits, tgt) / float(n_micro)
        g_logits = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        g_h = g_logits @ w_head
        g_w = g_logits.t() @ h.float()
        gW_acc[:V].add_(g_w)
        if m_i == n_micro - 1:
            opt.begin_backward_comm()
        h.backward(g_h)

    head_works = []
    if world > 1 and dist.get_backend() != "gloo":
        head_works.append(dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True))
    elif world > 1:
        head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
    else:
        opt.g_head_sh.copy_(gW_acc[:V])
    aux_buf = torch.full((16,), float(rank + step_idx), dtype=torch.float32, device=device)
    st = opt.step(
        lr=0.018, adam_lr=0.0072, gW_full_or_pad=gW_acc, head_works_list=head_works,
        mom_cd_frac=0.05, batch_mult=1.0, aux_ar_buf=aux_buf,
    )
    opt.sync_fp32_to_model()
    return st


def _verify_stripped_sac_full_on_sm90(rank: int, world: int, device: torch.device) -> dict:
    """8-rank CUDA SM90 verification of `@nanotb-host` live `gd_a2` + stripped `sac_full` + `A4` (`ea0ce6adb`
    deterministic `scan_r32_u1_w1`, `#aad67c1 #37/#38`) + `Unified A9 v10.3`:
    Verifies both `patch_before_opt` and `patch_after_opt` orderings, exact callback trace
    `['blk0_entry', 'blk0_pre_mlp', 'blk1_entry', 'head_wait']`, NaN shard-poison stream safety (`poison_nan == False`),
    and 3-step BF16 loss parity vs `Stock OFF` (`gd_a2 + stripped sac_full + A4`) on `hd=128` (CUDA) / `hd=64` (CPU).
    """
    saved_a4 = _save_a4_state(M)
    prev_a2_mode = getattr(inkling_attn_fused, "A2_ATTN_MODE", "gd_g1")
    saved_sac = install_host_stripped_sac_full(M, compile_helpers=False)
    try:
        if device.type == "cuda":
            V, D, I, L, H, KV, hd, T = 512, 512, 768, 6, 4, 2, 128, 512
        else:
            V, D, I, L, H, KV, hd, T = 512, 256, 384, 6, 4, 2, 64, 128
        inkling_attn_fused.set_a2_attn_mode("gd_a2")
        a4_sm90_cfg = configure_live_a4_deterministic(
            device=device, rank=rank, world=world, hid_c=D, kv_heads=KV, hd=hd, N_micro=T, run_selectors=False
        )
        eos_id = V - 1
        cfg = dict(
            M.CONFIG,
            vocab=V,
            bos_id=V - 2,
            eos_id=eos_id,
            eot_id=-1,
            layers=L,
            hidden=D,
            inter=I,
            heads=H,
            kv_heads=KV,
            head_dim=hd,
            sliding_window_size=128,
            d_rel=16,
            rel_extent=128,
            sconv_kernel_size=4,
            n_layers_per_attn_res_block=3,
            loop_start=0,
            loop_end=L,
            loop_num_passes=1,
            checkpoint_loop=True,
            seq_len=T,
            full_attn_every=3,
            full_attn_offset=2,
        )
        m_ref = M.Inkling2Mini(cfg).to(device)
        m_ref.init_weights(1234)
        init_sd = {k: v.detach().clone() for k, v in m_ref.state_dict().items()}

        opt_ref = OZ.ShardedInklingMuonH(
            m_ref, rank=rank, world=world, rs_overlap=False, ag_overlap=False, zero1_adam=False, rs_bucket_balance=False
        )

        m_a9 = M.Inkling2Mini(cfg).to(device)
        m_a9.load_state_dict(init_sd)
        opt_a9 = OZ.ShardedInklingMuonH(
            m_a9, rank=rank, world=world, rs_overlap=True, ag_overlap=True, zero1_adam=True, rs_layers_per_bucket=2
        )
        # Re-apply stripped `M.grad_ckpt` AFTER `ShardedInklingMuonH` init to verify `Part B v7.4` auto-rewrap too!
        restore_from_stripped_sac_full(M, saved_sac)
        saved_sac = install_host_stripped_sac_full(M, compile_helpers=False)

        eng = opt_a9._ag_engine
        # Force `1.2B` `Attention-First + EDF Head-Last` schedule on this compact 6-layer test model (`< 180 MiB`)
        eng._shape_prefers_attn_first = bool(eng._has_split_b0 and eng._defer_mlp_ag)
        async_ag_active = bool(
            eng.use_cuda and eng.enable_async_overlap and world > 1 and dist.get_backend() != "gloo"
        )
        observed_trace: list[str] = []

        def _mini_step(
            mdl,
            opt_x,
            step_i: int,
            *,
            capture_trace: bool = False,
            poison_before_step: bool = False,
        ) -> float:
            opt_x.zero_grads()
            g = torch.Generator(device="cpu")
            g.manual_seed(91000 + 100 * step_i + rank)
            ids_2d = torch.randint(0, V - 4, (1, T), generator=g).to(device)
            ids_2d[:, T // 2] = eos_id
            tgt_1d = torch.randint(0, V - 4, (T,), generator=g).to(device)
            cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
            h = mdl.hidden(ids_2d.reshape(-1), cu, mx)
            opt_x.wait_head_ready()
            w_h = opt_x.head_act
            if capture_trace and getattr(opt_x, "_ag_engine", None) is not None:
                observed_trace[:] = list(opt_x._ag_engine.last_hook_trace)
            logits = h.float() @ w_h.float().t()
            loss = F.cross_entropy(logits, tgt_1d)
            g_logits = torch.autograd.grad(loss, logits, retain_graph=True)[0]
            g_h = (g_logits @ w_h.float()).to(h.dtype)
            gW_pad = torch.zeros((opt_x.head_vocab_pad, D), dtype=torch.float32, device=device)
            gW_pad[:V].copy_(g_logits.t() @ h.float())
            h_works = []
            if world > 1 and dist.get_backend() != "gloo":
                h_works.append(dist.reduce_scatter_tensor(opt_x.g_head_sh, gW_pad, op=dist.ReduceOp.AVG, async_op=True))
            elif world > 1:
                h_works.append(dist.all_reduce(gW_pad, op=dist.ReduceOp.AVG, async_op=True))
            else:
                opt_x.g_head_sh.copy_(gW_pad[:V])
            opt_x.begin_backward_comm()
            h.backward(g_h)
            if poison_before_step:
                # Poison Layer-0 MLP (`b0_l0`) and Layer-1 Attn (`b1/b2`) `.data` AFTER backward is done reading
                # them and BEFORE `opt_x.step()` launches `_unpack_stream` — race-free proof that AG unpack + hooks
                # refresh `.data` before Step `step_i + 1` forward reads them!
                with torch.no_grad():
                    mdl.layers[0].gate_proj.weight.data.fill_(float("nan"))
                    mdl.layers[1].q_proj.weight.data.fill_(float("nan"))
            opt_x.step(0.01, 0.004, gW_pad, h_works, mom_cd_frac=0.0, batch_mult=1.0)
            loss_det = loss.detach().float().clone()
            if world > 1:
                dist.all_reduce(loss_det, op=dist.ReduceOp.AVG)
            return float(loss_det.item())

        max_dloss = 0.0
        for s_i in (1, 2, 3):
            lr_val = _mini_step(m_ref, opt_ref, s_i)
            la_val = _mini_step(
                m_a9,
                opt_a9,
                s_i,
                capture_trace=(s_i >= 2),
                poison_before_step=(s_i == 1),
            )
            if not math.isfinite(la_val):
                raise RuntimeError(f"Stripped sac_full NaN-poison check failed at step {s_i}: trace={observed_trace}")
            max_dloss = max(max_dloss, abs(la_val - lr_val))

        expected_trace = ["blk0_entry", "blk0_pre_mlp", "blk1_entry", "head_wait"]
        trace_ok = (observed_trace == expected_trace) if async_ag_active else bool(eng._has_split_b0 and eng._defer_mlp_ag)

        opt_ref.close()
        opt_a9.close()
        del m_ref, m_a9, opt_ref, opt_a9
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        chk_t = torch.tensor([max_dloss, 1.0 if trace_ok else 0.0], dtype=torch.float64, device=device)
        if world > 1:
            mx_d = chk_t[:1].clone()
            mn_t = chk_t[1:].clone()
            dist.all_reduce(mx_d, op=dist.ReduceOp.MAX)
            dist.all_reduce(mn_t, op=dist.ReduceOp.MIN)
            max_dloss = float(mx_d.item())
            trace_ok = bool(mn_t.item() > 0.5)

        if not (trace_ok and max_dloss <= 5e-4):
            raise RuntimeError(
                f"Stripped sac_full SM90 check failed: trace={observed_trace}, trace_ok={trace_ok}, max_dloss={max_dloss}"
            )
        return {
            "status": "PASS",
            "trace": list(observed_trace),
            "poison_nan": False,
            "max_3step_abs_dloss": round(max_dloss, 8),
            "a4_sm90_cfg": a4_sm90_cfg,
        }
    finally:
        restore_from_stripped_sac_full(M, saved_sac)
        _restore_a4_state(M, saved_a4)
        inkling_attn_fused.set_a2_attn_mode(prev_a2_mode)


def run_gpu_sm90_unit_and_ckpt_tests(rank: int, world: int, device: torch.device) -> dict:
    """Runs 8-rank NCCL SM90 pure-FP32 forward+backward+step+SWA/EMA + 3-way checkpoint handoff + stripped-`sac_full` tests."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        r0_err = [None]
        triton_check = {}
        if rank == 0:
            try:
                if device.type == "cuda" or os.environ.get("TRITON_INTERPRET") == "1":
                    sr54_comm_rs.verify_bucket_pack_cuda(device)
                    sr27_comm_ag.verify_sr27_cuda(device)
                    triton_check = _verify_sr36_triton_2group_cuda(device)
            except Exception as exc:
                traceback.print_exc()
                sys.stderr.flush()
                r0_err = [repr(exc)]
        if world > 1:
            dist.broadcast_object_list(r0_err, src=0)
        if r0_err[0] is not None:
            raise RuntimeError(f"Rank-0 SM90 kernel self-test failed: {r0_err[0]}")

        torch.manual_seed(20261204)
        base_cpu = _GpuUnitHybridModel(vocab=512, hidden=128, inter=256, n_layers=6)
        init_sd = {k: v.detach().clone() for k, v in base_cpu.state_dict().items()}

        def _fresh_model():
            m = _GpuUnitHybridModel(vocab=512, hidden=128, inter=256, n_layers=6).to(device)
            m.load_state_dict(init_sd)
            return m

        m_ref = _fresh_model()
        opt_ref = OZ.ShardedInklingMuonH(
            m_ref, rank=rank, world=world, act_dtype=torch.float32,
            max_grad_norm=1.0, emb_wd=0.04, head_row_eq=0.15,
            rs_overlap=False, ag_overlap=False, zero1_adam=False, rs_bucket_balance=False,
        )
        m_c3 = _fresh_model()
        opt_c3 = OZ.ShardedInklingMuonH(
            m_c3, rank=rank, world=world, act_dtype=torch.float32,
            max_grad_norm=1.0, emb_wd=0.04, head_row_eq=0.15,
            rs_overlap=False, ag_overlap=False, zero1_adam=True,
        )
        m_abc = _fresh_model()
        opt_abc = OZ.ShardedInklingMuonH(
            m_abc, rank=rank, world=world, act_dtype=torch.float32,
            max_grad_norm=1.0, emb_wd=0.04, head_row_eq=0.15,
            rs_overlap=True, ag_overlap=True, zero1_adam=True, rs_layers_per_bucket=2,
        )

        z1c = opt_c3.zero1_adam
        assert z1c is not None and len(z1c._non2d_copy_dsts) == 0, "Expected zero-copy non_2d binding!"
        for p_n2d, src_v in zip(z1c.non_2d, z1c._non2d_srcs):
            assert p_n2d.data.data_ptr() == src_v.data_ptr(), "non_2d param is not bound to slab view!"
            if p_n2d.numel() % 16 == 0 and device.type == "cuda":
                assert p_n2d.data.data_ptr() % 64 == 0, f"Unaligned non_2d data_ptr: {p_n2d.shape}"
                assert p_n2d.grad.data_ptr() % 64 == 0, f"Unaligned non_2d grad data_ptr: {p_n2d.shape}"

        max_c3_fp32_diff = 0.0
        max_abc_fp32_diff = 0.0
        max_stat_diff = 0.0
        for s in range(1, 5):
            sr = _unit_step(m_ref, opt_ref, rank, world, s, n_micro=2, device=device)
            sc = _unit_step(m_c3, opt_c3, rank, world, s, n_micro=2, device=device)
            sa = _unit_step(m_abc, opt_abc, rank, world, s, n_micro=2, device=device)
            for k in ("gnorm_emb", "gnorm_adam", "gnorm_head", "gnorm_muon"):
                max_stat_diff = max(
                    max_stat_diff,
                    abs(float(sr[k].item()) - float(sc[k].item())),
                    abs(float(sr[k].item()) - float(sa[k].item())),
                )
            for (_, p_r), (_, p_c), (_, p_a) in zip(
                m_ref.named_parameters(), m_c3.named_parameters(), m_abc.named_parameters()
            ):
                max_c3_fp32_diff = max(max_c3_fp32_diff, float((p_r.detach() - p_c.detach()).abs().max().item()))
                max_abc_fp32_diff = max(max_abc_fp32_diff, float((p_r.detach() - p_a.detach()).abs().max().item()))
            for o in (opt_ref, opt_c3, opt_abc):
                o.update_swa(include_late=(s >= 3))
                o.update_ema(pema_gamma=1.5)

        opt_c3.close()
        del m_c3, opt_c3

        rsd_ref = opt_ref.rank_state_dict()
        rsd_abc = opt_abc.rank_state_dict()
        keys_match = (set(rsd_ref.keys()) == set(rsd_abc.keys()))
        objs = [copy.deepcopy(rsd_ref) if rank == 0 else None, copy.deepcopy(rsd_abc) if rank == 0 else None]
        if world > 1:
            dist.broadcast_object_list(objs, src=0)
        sh_ref, sh_abc = objs[0], objs[1]

        snap_ref_sd = {k: v.detach().cpu().clone() for k, v in m_ref.state_dict().items()}
        snap_abc_sd = {k: v.detach().cpu().clone() for k, v in m_abc.state_dict().items()}

        for s in (5, 6):
            _unit_step(m_ref, opt_ref, rank, world, s, n_micro=2, device=device)
            opt_ref.update_swa(include_late=True)
            opt_ref.update_ema(pema_gamma=1.5)

        handoff_max_diff = 0.0
        for _tag, src_sd, r_sd, s_sd, use_abc in [
            ("v1->abc_v94", snap_ref_sd, rsd_ref, sh_ref, True),
            ("abc_v94->v1", snap_abc_sd, rsd_abc, sh_abc, False),
            ("abc_v94->abc_v94", snap_abc_sd, rsd_abc, sh_abc, True),
        ]:
            mx = _fresh_model()
            mx.load_state_dict(src_sd)
            ox = OZ.ShardedInklingMuonH(
                mx, rank=rank, world=world, act_dtype=torch.float32,
                max_grad_norm=1.0, emb_wd=0.04, head_row_eq=0.15,
                rs_overlap=use_abc, ag_overlap=use_abc, zero1_adam=use_abc,
                rs_layers_per_bucket=3, rs_bucket_balance=use_abc,
            )
            ox.load_rank_state_dict(copy.deepcopy(r_sd), copy.deepcopy(s_sd))
            for s in (5, 6):
                _unit_step(mx, ox, rank, world, s, n_micro=2, device=device)
                ox.update_swa(include_late=True)
                ox.update_ema(pema_gamma=1.5)
            for (_, p1), (_, p2) in zip(m_ref.named_parameters(), mx.named_parameters()):
                handoff_max_diff = max(handoff_max_diff, float((p1.detach() - p2.detach()).abs().max().item()))
            for b_kind in ("swa_sph05", "ema_slow_sph075"):
                opt_ref.sync_avg_to_model(b_kind)
                ox.sync_avg_to_model(b_kind)
                for (_, p1), (_, p2) in zip(m_ref.named_parameters(), mx.named_parameters()):
                    handoff_max_diff = max(handoff_max_diff, float((p1.detach() - p2.detach()).abs().max().item()))
                opt_ref.restore_final_to_model()
                ox.restore_final_to_model()
            ox.close()
            del mx, ox

        opt_ref.close()
        opt_abc.close()
        del m_ref, m_abc, opt_ref, opt_abc, rsd_ref, rsd_abc, sh_ref, sh_abc, snap_ref_sd, snap_abc_sd
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        worst = torch.tensor(
            [max_c3_fp32_diff, max_abc_fp32_diff, max_stat_diff, handoff_max_diff, 1.0 if keys_match else 0.0],
            dtype=torch.float64,
            device=device,
        )
        if world > 1:
            mx_t = worst[:4].clone()
            mn_t = worst[4:].clone()
            dist.all_reduce(mx_t, op=dist.ReduceOp.MAX)
            dist.all_reduce(mn_t, op=dist.ReduceOp.MIN)
            max_c3_fp32_diff = float(mx_t[0].item())
            max_abc_fp32_diff = float(mx_t[1].item())
            max_stat_diff = float(mx_t[2].item())
            handoff_max_diff = float(mx_t[3].item())
            keys_match = bool(mn_t[0].item() > 0.5)

        ok = bool(
            keys_match
            and max_c3_fp32_diff <= 1e-5
            and max_abc_fp32_diff <= 1e-5
            and max_stat_diff <= 1e-5
            and handoff_max_diff <= 1e-5
        )
        if not ok:
            raise RuntimeError(
                f"SM90 unit/handoff check failed: keys={keys_match}, c3_diff={max_c3_fp32_diff}, "
                f"abc_diff={max_abc_fp32_diff}, stat_diff={max_stat_diff}, handoff_diff={handoff_max_diff}"
            )
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    sac_check = {}
    if device.type == "cuda" or os.environ.get("SR36_TEST_SAC_CPU") == "1":
        sac_check = _verify_stripped_sac_full_on_sm90(rank=rank, world=world, device=device)

    return {
        "status": "PASS",
        "world": world,
        "keys_unchanged": keys_match,
        "max_part_c_v3_fp32_diff": round(max_c3_fp32_diff, 9),
        "max_unified_a9_v94_fp32_diff": round(max_abc_fp32_diff, 9),
        "max_stat_diff": round(max_stat_diff, 9),
        "max_3way_handoff_diff": round(handoff_max_diff, 9),
        "triton_2group": triton_check,
        "stripped_sac_full_sm90": sac_check,
    }


def _cpu_state_dict(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().cpu().clone()
        elif isinstance(v, dict):
            out[k] = _cpu_state_dict(v)
        elif isinstance(v, list):
            out[k] = [x.detach().cpu().clone() if isinstance(x, torch.Tensor) else copy.deepcopy(x) for x in v]
        else:
            out[k] = copy.deepcopy(v)
    return out


def run_1p2b_gda2_sac_abba_and_sweep(
    *,
    base_args,
    ctok,
    stream,
    surf_rows_all: torch.Tensor,
    phi_lut_gpu: torch.Tensor,
    has_conj_vocab: bool,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    build_model_config_fn,
    loader_cls,
    mtp_cls,
    step_wsd_fn,
    aux_sched_fn,
) -> dict:
    """Full 8xH100 SM90 `1.2B` (`18, 2048, 5696, 16/4, 128; B=32, micro=1, T=32,768`) benchmark on
    `@nanotb-host`'s live `gd_a2` + stripped fixed-mode `sac_full` stack (`#8ed854e #32` + `#aad67c1 #33`).
    """
    t0 = time.perf_counter()
    L, D, I, H, KV, hd, B_nom, micro_nom, ckpt, qk_clip = 18, 2048, 5696, 16, 4, 128, 32, 1, 1, 16.0
    T = int(base_args.seq_len)
    micro = int(micro_nom)
    B = max(world * micro, (int(B_nom) // (world * micro)) * (world * micro))
    bl = B // world
    n_micro = bl // micro
    N_micro = micro * T

    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    saved_a4 = _save_a4_state(M)
    prev_a2_mode = getattr(inkling_attn_fused, "A2_ATTN_MODE", "gd_g1")
    inkling_attn_fused.set_a2_attn_mode("gd_a2")
    saved_sac = None
    try:
        ns = argparse.Namespace(**vars(base_args))
        ns.layers = L
        ns.hidden = D
        ns.inter = I
        ns.heads = H
        ns.kv_heads = KV
        ns.head_dim = hd
        ns.batch = B
        ns.micro = micro
        ns.act_ckpt = ckpt
        ns.qk_l2_clip = qk_clip

        a4_cfg = configure_live_a4_deterministic(
            device=device,
            rank=rank,
            world=world,
            hid_c=D,
            kv_heads=KV,
            hd=hd,
            N_micro=N_micro,
            run_selectors=True,
        )
        if rank == 0:
            print("SR36_1P2B_A4_CONFIG", a4_cfg, flush=True)
        saved_sac = install_host_stripped_sac_full(M, compile_helpers=bool(base_args.compile))

        if base_args.compile:
            M.compile_blocks()
            OZ.compile_optim_helpers()

        LIVE_W7880_TOTAL_STEPS = 59971
        LIVE_W7880_SWITCH_STEP = 41980  # exact 70.00% live w7880 switch window (t_frac=0.7000, mtp_active=False, beta_conj=0.0)
        total_steps = max(LIVE_W7880_TOTAL_STEPS, stream.n // B)
        mcfg = build_model_config_fn(ns, ctok)
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(ns.seed)
        model.surface_rows = surf_rows_all
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        model.head_surface_rows = surf_rows_all
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

        CK.verify_dense_bf16_ce(ctok.vocab_size, D, device)

        batch_mult = float(B) / 16.0
        sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
        base_scale = ((512.0 / float(D)) ** 0.5) * float(ns.lr_mult) * sde_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        warmup_steps = min(200, max(1, total_steps // 100))
        mom_warm = min(200, max(2, total_steps // 20))

        mtp_cap_micro = max(16, min(int(ns.mtp_cap) // n_micro, N_micro))
        mtp_mod = mtp_cls(D, eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(ns.seed)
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
            return torch.optim.AdamW(mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=True)

        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=D, device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)
        ce_chunk_eff = min(int(ns.ce_chunk), N_micro)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=D, device=device, world=world,
            surf_rows=model.head_surface_rows,
        )
        gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]
        head_works: list = []

        anneal_min = 0.15
        w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)

        def _run_1p2b_step(
            opt_cur,
            mtp_opt_cur,
            ids_bl: torch.Tensor,
            cats_bl: torch.Tensor,
            step_1idx: int,
            zero_lr: bool = False,
            trace_out: list | None = None,
        ):
            t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_fn(
                step_1idx=step_1idx, total_steps=total_steps, peak_lr=peak_lr, warmup_steps=warmup_steps, anneal_min=anneal_min
            )
            if zero_lr:
                lr_cur = 0.0
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = aux_sched_fn(
                t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
            )
            w_lut_cur = (
                af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut + w6_cur * w_synth_lut + w7_cur * w_copy_lut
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
            w_work = (
                dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, group=opt_cur.pg_ctrl, async_op=True)
                if world > 1
                else None
            )

            opt_cur.zero_grads()
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
            head_works.clear()
            if gW_acc is not None:
                gW_acc.zero_()

            loss_step = torch.zeros((), dtype=torch.float32, device=device)
            W_det = None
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

                opt_cur.wait_head_ready()
                w_head_cur = opt_cur.head_act
                if trace_out is not None and m_i == 0 and getattr(opt_cur, "_ag_engine", None) is not None:
                    trace_out[:] = list(opt_cur._ag_engine.last_hook_trace)
                if mtp_active and W_det is None:
                    W_det = w_head_cur.detach()

                if n_micro == 1:
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, w_head_cur, tgt_1d, w_m, a_mask_m,
                        w_stats[0], w_work, 1.0, ce_ws, opt_cur.g_head_sh, head_works, args_stats_out,
                        conj_m, beta_conj_cur, True, 0.0,
                    )
                else:
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, w_head_cur, tgt_1d, w_m, a_mask_m,
                        w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_stats_out,
                        conj_m, beta_conj_cur, True, 0.0,
                    )
                    gW_acc.add_(ce_ws.gW_fp32_pad)
                    if is_last:
                        head_works.append(
                            dist.reduce_scatter_tensor(opt_cur.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True)
                        )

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

                if is_last:
                    opt_cur.begin_backward_comm()
                tot_m.backward()

            mtp_work = None
            aux_ar_buf = None
            if mtp_active and world > 1:
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        if p.grad is not None:
                            fv.copy_(p.grad)
                        p.grad = fv
                if getattr(opt_cur, "pg_ctrl", None) is not None:
                    mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, group=opt_cur.pg_ctrl, async_op=True)
                elif getattr(opt_cur, "use_rs_overlap", False):
                    aux_ar_buf = mtp_flat_buf
                else:
                    mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

            gW_src = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
            opt_cur.step(
                lr_cur, adam_lr_cur, gW_src, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
                aux_ar_buf=aux_ar_buf,
            )
            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    for grp in mtp_opt_cur.param_groups:
                        grp["lr"] = mtp_lr
                    mtp_opt_cur.step()
            return loss_step

        # Cache 61 deterministic real-data pinned CPU batches (`steps 1..61`) so:
        #   - Steps 1..20 build the post-warmup `Stock OFF` checkpoint (`snap_step = 20`)
        #   - Steps 21..60 are the 40-step Live-Checkpoint `ABBA` window (`0.0` data-loader jitter, async pinned H2D)
        #   - Step 61 verifies reverse boundary hot-swap (`Unified A9 v9.4` -> `Stock OFF`)!
        n_total_batches = 61
        loader = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
        batches_61: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(n_total_batches):
            bi_cpu, bc_cpu = loader.next(torch.device("cpu"))
            batches_61.append((bi_cpu.clone().contiguous().pin_memory(), bc_cpu.clone().contiguous().pin_memory()))
        loader.stop()
        del loader

        model.train()

        # 1. Compile warmup across Stock OFF and Unified A9 v9.4 (`lr=0`), then restore exact init
        for w_rs, w_ag, w_z1 in ((False, False, False), (True, True, True)):
            model.init_weights(ns.seed)
            LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
            LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
            mtp_mod.init_weights(ns.seed)
            mtp_o_tmp = _make_mtp_opt()
            opt_tmp = OZ.ShardedInklingMuonH(
                model, rank=rank, world=world, horizon_b2=True, mom_warm_steps=mom_warm,
                emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15,
                rs_overlap=w_rs, ag_overlap=w_ag, zero1_adam=w_z1, rs_bucket_balance=w_rs,
            )
            if base_args.compile:
                opt_tmp.warmup_compiled_helpers()
            b0_i = batches_61[0][0].to(device, non_blocking=True)
            b0_c = batches_61[0][1].to(device, non_blocking=True)
            _run_1p2b_step(opt_tmp, mtp_o_tmp, b0_i, b0_c, step_1idx=1, zero_lr=True)
            _run_1p2b_step(opt_tmp, mtp_o_tmp, b0_i, b0_c, step_1idx=LIVE_W7880_SWITCH_STEP, zero_lr=True)
            del b0_i, b0_c
            opt_tmp.close()
            del opt_tmp, mtp_o_tmp
            gc.collect()
            torch.cuda.empty_cache()

        # 2. Build realistic 20-step post-warmup `Stock OFF` (`gd_a2` + stripped `sac_full`) live checkpoint
        model.init_weights(ns.seed)
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
        mtp_mod.init_weights(ns.seed)
        mtp_opt_warm = _make_mtp_opt()
        opt_warm = OZ.ShardedInklingMuonH(
            model, rank=rank, world=world, horizon_b2=True, mom_warm_steps=mom_warm,
            emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15,
            rs_overlap=False, ag_overlap=False, zero1_adam=False, rs_bucket_balance=False,
        )
        torch.manual_seed(133700 + ns.seed * 100 + rank)
        np.random.seed(133700 + ns.seed * 100 + rank)
        torch.cuda.manual_seed(133700 + ns.seed * 100 + rank)
        for s_w in range(1, 21):
            bi_w = batches_61[s_w - 1][0].to(device, non_blocking=True)
            bc_w = batches_61[s_w - 1][1].to(device, non_blocking=True)
            # Steps 1..10 exercise MTP + conj_kl; steps 11..20 warm up exact 70% live w7880 regime (41970..41979, mtp_active=False)
            sched_step_w = s_w if s_w <= 10 else (LIVE_W7880_SWITCH_STEP - (20 - s_w) - 1)
            _run_1p2b_step(opt_warm, mtp_opt_warm, bi_w, bc_w, step_1idx=sched_step_w, zero_lr=False)
            del bi_w, bc_w
            if s_w % 5 == 0:
                opt_warm.update_swa(include_late=(s_w >= 15))
                opt_warm.update_ema(pema_gamma=4.0)
        opt_warm.sync_fp32_to_model()
        torch.cuda.synchronize(device)

        snap_model_sd = _cpu_state_dict(model.state_dict())
        snap_mtp_sd = _cpu_state_dict(mtp_mod.state_dict())
        snap_mtp_opt_sd = _cpu_state_dict(mtp_opt_warm.state_dict())
        snap_rank_sd = _cpu_state_dict(opt_warm.rank_state_dict())
        bcast_sh = [copy.deepcopy(snap_rank_sd) if rank == 0 else None]
        if world > 1:
            dist.broadcast_object_list(bcast_sh, src=0)
        snap_shared_sd = bcast_sh[0]

        opt_warm.close()
        del opt_warm, mtp_opt_warm
        gc.collect()
        torch.cuda.empty_cache()

        def _run_from_snap20(
            *,
            arm_name: str,
            rs_overlap: bool,
            ag_overlap: bool,
            zero1_adam: bool,
            rs_lpb: int | None = None,
            rs_tail_l0: bool = True,
            n_steps: int = 40,
            timed_start_1idx: int = 11,
            capture_trace_step2: bool = False,
            check_reverse_hotswap_step61: bool = False,
        ) -> dict:
            os.environ["OTINK_RS_TAIL_L0"] = "1" if rs_tail_l0 else "0"
            if world > 1:
                dist.barrier()
            torch.cuda.synchronize(device)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

            model.load_state_dict(snap_model_sd)
            mtp_mod.load_state_dict(snap_mtp_sd)
            mtp_opt_arm = _make_mtp_opt()
            mtp_opt_arm.load_state_dict(copy.deepcopy(snap_mtp_opt_sd))
            mtp_flat_buf.zero_()

            opt_arm = OZ.ShardedInklingMuonH(
                model, rank=rank, world=world, horizon_b2=True, mom_warm_steps=mom_warm,
                emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15,
                rs_overlap=rs_overlap, ag_overlap=ag_overlap, zero1_adam=zero1_adam,
                rs_bucket_balance=rs_overlap, rs_layers_per_bucket=rs_lpb,
            )
            if getattr(sr43_sac_ckpt.sac_mm_linear_swiglu, "_sr27_is_mlp_wrapper", False):
                sr43_sac_ckpt.sac_mm_linear_swiglu = sr43_sac_ckpt.sac_mm_linear_swiglu._sr27_inner_fn
            opt_arm.load_rank_state_dict(copy.deepcopy(snap_rank_sd), copy.deepcopy(snap_shared_sd))
            opt_arm.zero_grads()

            # Reset peak stats right before stepping from the loaded checkpoint (all persistent slabs are live!)
            if world > 1:
                dist.barrier()
            torch.cuda.synchronize(device)
            post_load_alloc_loc = torch.cuda.memory_allocated(device) / (2 ** 30)
            torch.cuda.reset_peak_memory_stats(device)

            torch.manual_seed(20261205 + rank)
            np.random.seed(20261205 + rank)
            torch.cuda.manual_seed(20261205 + rank)

            trace_step2: list[str] = []
            n_timed = max(0, n_steps - timed_start_1idx + 1)
            ev_marks = [torch.cuda.Event(enable_timing=True) for _ in range(n_timed + 1)] if n_timed > 0 else []
            main_stream = torch.cuda.current_stream(device)
            losses_t: list[torch.Tensor] = []

            for k_idx in range(1, n_steps + 1):
                batch_step_1idx = 20 + k_idx
                sched_step_1idx = LIVE_W7880_SWITCH_STEP + k_idx - 1
                bi_k = batches_61[batch_step_1idx - 1][0].to(device, non_blocking=True)
                bc_k = batches_61[batch_step_1idx - 1][1].to(device, non_blocking=True)
                t_out = trace_step2 if (capture_trace_step2 and k_idx == 2) else None
                if n_timed > 0 and k_idx == timed_start_1idx:
                    ev_marks[0].record(main_stream)
                ls = _run_1p2b_step(
                    opt_arm, mtp_opt_arm, bi_k, bc_k, step_1idx=sched_step_1idx, zero_lr=False, trace_out=t_out
                )
                if n_timed > 0 and k_idx >= timed_start_1idx:
                    ev_marks[k_idx - timed_start_1idx + 1].record(main_stream)
                del bi_k, bc_k
                losses_t.append(ls.detach().float())

            torch.cuda.synchronize(device)
            alloc_gb_loc = torch.cuda.max_memory_allocated(device) / (2 ** 30)
            reserved_gb_loc = torch.cuda.max_memory_reserved(device) / (2 ** 30)
            mem_vec = torch.tensor([post_load_alloc_loc, alloc_gb_loc, reserved_gb_loc], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(mem_vec, op=dist.ReduceOp.MAX)
            persistent_alloc_gb = round(float(mem_vec[0].item()), 3)
            alloc_gb = round(float(mem_vec[1].item()), 3)
            reserved_gb = round(float(mem_vec[2].item()), 3)

            losses_vec = torch.stack(losses_t)
            if world > 1:
                dist.all_reduce(losses_vec, op=dist.ReduceOp.AVG)
            losses_glob = [float(x) for x in losses_vec.cpu().tolist()]

            ms_list: list[float] = []
            if n_timed > 0:
                dt_vec = torch.tensor(
                    [float(ev_marks[j].elapsed_time(ev_marks[j + 1])) for j in range(n_timed)],
                    dtype=torch.float64,
                    device=device,
                )
                if world > 1:
                    dist.all_reduce(dt_vec, op=dist.ReduceOp.MAX)
                ms_list = [float(x) for x in dt_vec.cpu().tolist()]

            rs_slab_gb = round(opt_arm._rs_mgr.total_slab_tot_bytes / (1024 ** 3), 3) if opt_arm._rs_mgr is not None else 0.0
            num_rs_buckets = int(opt_arm._rs_mgr.num_buckets) if opt_arm._rs_mgr is not None else 0

            rev_hotswap_dloss = None
            if check_reverse_hotswap_step61:
                opt_arm.sync_fp32_to_model()
                s60_model_sd = _cpu_state_dict(model.state_dict())
                s60_mtp_sd = _cpu_state_dict(mtp_mod.state_dict())
                s60_mtp_opt_sd = _cpu_state_dict(mtp_opt_arm.state_dict())
                s60_rank_sd = _cpu_state_dict(opt_arm.rank_state_dict())
                b_s60 = [copy.deepcopy(s60_rank_sd) if rank == 0 else None]
                if world > 1:
                    dist.broadcast_object_list(b_s60, src=0)
                s60_shared_sd = b_s60[0]

                # Continue 1 step (`step 42,020` / batch 61) in A9_V94
                rev_sched_step = LIVE_W7880_SWITCH_STEP + n_steps
                torch.manual_seed(999111 + rank)
                np.random.seed(999111 + rank)
                torch.cuda.manual_seed(999111 + rank)
                bi_61 = batches_61[60][0].to(device, non_blocking=True)
                bc_61 = batches_61[60][1].to(device, non_blocking=True)
                ls_a9_61 = _run_1p2b_step(opt_arm, mtp_opt_arm, bi_61, bc_61, step_1idx=rev_sched_step, zero_lr=False).detach().float()
                if world > 1:
                    dist.all_reduce(ls_a9_61, op=dist.ReduceOp.AVG)
                del bi_61, bc_61

                opt_arm.close()
                del opt_arm, mtp_opt_arm
                gc.collect()
                torch.cuda.empty_cache()

                # Reverse hot-swap (`A9_V94 -> Stock OFF`) on step 42,020 (batch 61)!
                model.load_state_dict(s60_model_sd)
                mtp_mod.load_state_dict(s60_mtp_sd)
                mtp_opt_rev = _make_mtp_opt()
                mtp_opt_rev.load_state_dict(copy.deepcopy(s60_mtp_opt_sd))
                opt_rev = OZ.ShardedInklingMuonH(
                    model, rank=rank, world=world, horizon_b2=True, mom_warm_steps=mom_warm,
                    emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15,
                    rs_overlap=False, ag_overlap=False, zero1_adam=False, rs_bucket_balance=False,
                )
                opt_rev.load_rank_state_dict(copy.deepcopy(s60_rank_sd), copy.deepcopy(s60_shared_sd))
                torch.manual_seed(999111 + rank)
                np.random.seed(999111 + rank)
                torch.cuda.manual_seed(999111 + rank)
                bi_61r = batches_61[60][0].to(device, non_blocking=True)
                bc_61r = batches_61[60][1].to(device, non_blocking=True)
                ls_rev_61 = _run_1p2b_step(opt_rev, mtp_opt_rev, bi_61r, bc_61r, step_1idx=rev_sched_step, zero_lr=False).detach().float()
                if world > 1:
                    dist.all_reduce(ls_rev_61, op=dist.ReduceOp.AVG)
                del bi_61r, bc_61r
                rev_hotswap_dloss = round(abs(float(ls_a9_61.item()) - float(ls_rev_61.item())), 8)
                opt_rev.close()
                del opt_rev, mtp_opt_rev, s60_model_sd, s60_mtp_sd, s60_mtp_opt_sd, s60_rank_sd, s60_shared_sd
            else:
                opt_arm.close()
                del opt_arm, mtp_opt_arm

            gc.collect()
            torch.cuda.empty_cache()

            res_arm = {
                "arm": arm_name,
                "n_steps": n_steps,
                "timed_steps": f"{timed_start_1idx}..{n_steps}",
                "ms_summary": summarize_ms(ms_list),
                "persistent_alloc_gb": persistent_alloc_gb,
                "alloc_gb": alloc_gb,
                "reserved_gb": reserved_gb,
                "reserved_le_72gb": bool(reserved_gb <= RESERVED_CAP_GIB),
                "rs_slab_tot_gb": rs_slab_gb,
                "num_rs_buckets": num_rs_buckets,
                "step1_loss": round(losses_glob[0], 6),
                "final_loss": round(losses_glob[-1], 6),
                "losses": [round(x, 6) for x in losses_glob],
            }
            if capture_trace_step2:
                res_arm["step2_stripped_sac_trace"] = trace_step2
            if rev_hotswap_dloss is not None:
                res_arm["reverse_hotswap_step61_abs_dloss"] = rev_hotswap_dloss
            if rank == 0:
                print(
                    "SR36_1P2B_GDA2_SAC_ARM",
                    arm_name,
                    {k: v for k, v in res_arm.items() if k != "losses"},
                    flush=True,
                )
            return res_arm

        # 3. 4-Arm Live-Checkpoint 40-Step `ABBA` (`OFF_0`, `A9_V94_0`, `A9_V94_1`, `OFF_1`)
        off0 = _run_from_snap20(
            arm_name="OFF_0", rs_overlap=False, ag_overlap=False, zero1_adam=False,
            n_steps=40, timed_start_1idx=11,
        )
        a9_0 = _run_from_snap20(
            arm_name="A9_V94_0", rs_overlap=True, ag_overlap=True, zero1_adam=True,
            rs_lpb=None, rs_tail_l0=True, n_steps=40, timed_start_1idx=11,
            capture_trace_step2=True, check_reverse_hotswap_step61=True,
        )
        a9_1 = _run_from_snap20(
            arm_name="A9_V94_1", rs_overlap=True, ag_overlap=True, zero1_adam=True,
            rs_lpb=None, rs_tail_l0=True, n_steps=40, timed_start_1idx=11,
        )
        off1 = _run_from_snap20(
            arm_name="OFF_1", rs_overlap=False, ag_overlap=False, zero1_adam=False,
            n_steps=40, timed_start_1idx=11,
        )

        def _pair_stats(la: list[float], lb: list[float]) -> dict:
            diffs = [abs(x - y) for x, y in zip(la, lb)]
            return {
                "step1_abs_dloss": round(diffs[0], 8),
                "max_abs_dloss_40": round(max(diffs), 6),
                "final_abs_dloss_40": round(diffs[-1], 6),
                "rms_dloss_40": round(_rms_diff(la, lb), 6),
            }

        off_rerun = _pair_stats(off0["losses"], off1["losses"])
        a9_rerun = _pair_stats(a9_0["losses"], a9_1["losses"])
        cross_pairs = {
            "A9_0_vs_OFF_0": _pair_stats(a9_0["losses"], off0["losses"]),
            "A9_0_vs_OFF_1": _pair_stats(a9_0["losses"], off1["losses"]),
            "A9_1_vs_OFF_0": _pair_stats(a9_1["losses"], off0["losses"]),
            "A9_1_vs_OFF_1": _pair_stats(a9_1["losses"], off1["losses"]),
        }

        # 4. Standalone `Part C v3.1` (`rs=0, ag=0, z1=1`) & `Part B v7.4 + Part C v3.1` (`rs=0, ag=1, z1=1`)
        part_c_only = _run_from_snap20(
            arm_name="PART_C_V31", rs_overlap=False, ag_overlap=False, zero1_adam=True,
            n_steps=20, timed_start_1idx=11,
        )
        part_bc_only = _run_from_snap20(
            arm_name="PART_BC_V94", rs_overlap=False, ag_overlap=True, zero1_adam=True,
            n_steps=20, timed_start_1idx=11,
        )

        # 5. Rule 13 RS Bucket-Size Sweep on `1.2B` (`gd_a2` + stripped `sac_full`)
        bucket_sweep = []
        best_cfg = (AUTO_LPB_1P2B, True)
        best_med = 0.5 * (a9_0["ms_summary"]["median"] + a9_1["ms_summary"]["median"])
        for lpb_val, tail_val in BUCKET_SWEEP_1P2B:
            approx_mb = round(float(lpb_val) * LAYER_MB_1P2B, 1)
            if lpb_val == AUTO_LPB_1P2B and tail_val:
                bucket_sweep.append({
                    "lpb": lpb_val,
                    "tail_l0": tail_val,
                    "bucket_fp32_mb": approx_mb,
                    "rs_slab_tot_gb": a9_0["rs_slab_tot_gb"],
                    "num_rs_buckets": a9_0["num_rs_buckets"],
                    "ms_summary": {
                        "n": 60,
                        "median": round(best_med, 3),
                        "arm0_median": a9_0["ms_summary"]["median"],
                        "arm1_median": a9_1["ms_summary"]["median"],
                    },
                    "alloc_gb": max(a9_0["alloc_gb"], a9_1["alloc_gb"]),
                    "reserved_gb": max(a9_0["reserved_gb"], a9_1["reserved_gb"]),
                    "reserved_le_72gb": bool(max(a9_0["reserved_gb"], a9_1["reserved_gb"]) <= RESERVED_CAP_GIB),
                    "is_auto": True,
                })
                continue

            sw = _run_from_snap20(
                arm_name=f"SWEEP_lpb{lpb_val}_tail{int(tail_val)}",
                rs_overlap=True, ag_overlap=True, zero1_adam=True,
                rs_lpb=lpb_val, rs_tail_l0=tail_val, n_steps=16, timed_start_1idx=7,
            )
            bucket_sweep.append({
                "lpb": lpb_val,
                "tail_l0": tail_val,
                "bucket_fp32_mb": approx_mb,
                "rs_slab_tot_gb": sw["rs_slab_tot_gb"],
                "num_rs_buckets": sw["num_rs_buckets"],
                "ms_summary": sw["ms_summary"],
                "alloc_gb": sw["alloc_gb"],
                "reserved_gb": sw["reserved_gb"],
                "reserved_le_72gb": sw["reserved_le_72gb"],
                "is_auto": False,
            })
            if sw["reserved_le_72gb"] and sw["ms_summary"]["median"] < best_med - 1.0:
                best_med = sw["ms_summary"]["median"]
                best_cfg = (lpb_val, tail_val)

        confirmed_best_bucket = None
        if best_cfg != (AUTO_LPB_1P2B, True):
            win_lpb, win_tail = best_cfg
            confirmed_best_bucket = _run_from_snap20(
                arm_name=f"CONFIRMED_BEST_lpb{win_lpb}_tail{int(win_tail)}",
                rs_overlap=True, ag_overlap=True, zero1_adam=True,
                rs_lpb=win_lpb, rs_tail_l0=win_tail, n_steps=40, timed_start_1idx=11,
            )

        off_abba_med = round(0.5 * (off0["ms_summary"]["median"] + off1["ms_summary"]["median"]), 3)
        a9_abba_med = round(0.5 * (a9_0["ms_summary"]["median"] + a9_1["ms_summary"]["median"]), 3)
        max_cross_dloss = max(v["max_abs_dloss_40"] for v in cross_pairs.values())
        max_step1_dloss = max(v["step1_abs_dloss"] for v in cross_pairs.values())
        a9_peak_reserved = max(a9_0["reserved_gb"], a9_1["reserved_gb"])
        off_peak_reserved = max(off0["reserved_gb"], off1["reserved_gb"])

        del model, mtp_mod, mtp_ws, ce_ws, gW_acc, mtp_flat_buf, mtp_flat_views
        del batches_61, snap_model_sd, snap_mtp_sd, snap_mtp_opt_sd, snap_rank_sd, snap_shared_sd
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "shape": "1.2B_gd_a2_stripped_sac_full_a4",
            "spec": (
                f"({L}, {D}, {I}, {H}/{KV}, {hd}; B={B}, micro={micro}, T={T}, "
                "gd_a2 + host_stripped_sac_full + A4[ea0ce6adb, scan_r32_u1_w1] @ w7880 70% step 41980/59971)"
            ),
            "live_switch_window": {
                "switch_step_1idx": LIVE_W7880_SWITCH_STEP,
                "total_steps_sched": total_steps,
                "abba_sched_steps": f"{LIVE_W7880_SWITCH_STEP}..{LIVE_W7880_SWITCH_STEP + 39}",
                "t_frac_start": round((float(LIVE_W7880_SWITCH_STEP) - 0.5) / float(total_steps), 6),
                "mtp_active": False,
                "beta_conj": 0.0,
                "pema_gamma": 4.0,
            },
            "a4_config": a4_cfg,
            "abba_arms": {
                "OFF_0": off0,
                "A9_V94_0": a9_0,
                "A9_V94_1": a9_1,
                "OFF_1": off1,
            },
            "abba_summary": {
                "off_median_ms_mean": off_abba_med,
                "a9_v94_median_ms_mean": a9_abba_med,
                "delta_ms_per_step": round(a9_abba_med - off_abba_med, 3),
                "speedup_x": round(off_abba_med / max(1e-6, a9_abba_med), 4),
                "both_abba_arms_faster": bool(
                    a9_0["ms_summary"]["median"] < off0["ms_summary"]["median"]
                    and a9_1["ms_summary"]["median"] < off1["ms_summary"]["median"]
                ),
                "off_persistent_alloc_gb": max(off0["persistent_alloc_gb"], off1["persistent_alloc_gb"]),
                "a9_v94_persistent_alloc_gb": max(a9_0["persistent_alloc_gb"], a9_1["persistent_alloc_gb"]),
                "persistent_alloc_delta_gb": round(
                    max(a9_0["persistent_alloc_gb"], a9_1["persistent_alloc_gb"])
                    - max(off0["persistent_alloc_gb"], off1["persistent_alloc_gb"]),
                    3,
                ),
                "off_peak_alloc_gb": max(off0["alloc_gb"], off1["alloc_gb"]),
                "off_peak_reserved_gb": off_peak_reserved,
                "a9_v94_peak_alloc_gb": max(a9_0["alloc_gb"], a9_1["alloc_gb"]),
                "a9_v94_peak_reserved_gb": a9_peak_reserved,
                "reserved_delta_gb": round(a9_peak_reserved - off_peak_reserved, 3),
                "reserved_le_72gb_pass": bool(a9_peak_reserved <= RESERVED_CAP_GIB),
                "step2_stripped_sac_trace": a9_0.get("step2_stripped_sac_trace"),
                "reverse_hotswap_step61_abs_dloss": a9_0.get("reverse_hotswap_step61_abs_dloss"),
            },
            "live_ckpt_40step_parity": {
                "off_rerun": off_rerun,
                "a9_v94_rerun": a9_rerun,
                "cross_pairs": cross_pairs,
                "max_step1_abs_dloss": max_step1_dloss,
                "max_cross_abs_dloss_40": max_cross_dloss,
                "a9_rerun_le_host_spread_1p94e4": bool(a9_rerun["max_abs_dloss_40"] <= max(1.94e-4, off_rerun["max_abs_dloss_40"])),
                "passes_live_ckpt_gate_5e3": bool(max_step1_dloss <= 1e-4 and max_cross_dloss <= 5e-3),
            },
            "ablations_from_snap20": {
                "part_c_v31_only": {
                    k: v for k, v in part_c_only.items() if k != "losses"
                },
                "part_c_v31_parity_20": {
                    "step1_abs_dloss": round(abs(part_c_only["losses"][0] - off0["losses"][0]), 8),
                    "max_abs_dloss_20": round(max(abs(a - b) for a, b in zip(part_c_only["losses"], off0["losses"][:20])), 6),
                },
                "part_bc_v94_no_rs": {
                    k: v for k, v in part_bc_only.items() if k != "losses"
                },
                "part_bc_v94_parity_20": {
                    "step1_abs_dloss": round(abs(part_bc_only["losses"][0] - off0["losses"][0]), 8),
                    "max_abs_dloss_20": round(max(abs(a - b) for a, b in zip(part_bc_only["losses"], off0["losses"][:20])), 6),
                },
            },
            "rs_bucket_sweep": bucket_sweep,
            "confirmed_best_bucket": (
                {k: v for k, v in confirmed_best_bucket.items() if k != "losses"}
                if confirmed_best_bucket is not None
                else None
            ),
            "wall_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        os.environ["OTINK_RS_TAIL_L0"] = "1"
        if saved_sac is not None:
            restore_from_stripped_sac_full(M, saved_sac)
        _restore_a4_state(M, saved_a4)
        inkling_attn_fused.set_a2_attn_mode(prev_a2_mode)
