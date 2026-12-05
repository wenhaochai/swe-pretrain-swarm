"""Area A9 Wave-2 (`Part A v5 + Part B v8.0 split_b0_ag + Part C v3.1`, owned Part B: `sr-27`)
Live-`1.2B` (`step 35,983` -> `step 41,980` `w7880` stack: `gd_a2 + host_stripped_sac_full + A4`)
40-Step Live-Checkpoint `ABBA`, Per-Rank `<= 72.0 GiB` Reserved-HBM Audit, Bidirectional Segment-Boundary
Hot-Swap, and Slice/Split-`b0` Ablations (`#aad67c1 #37/#38` & `#dbc99fe #25`).

Designed directly for `@nanotb-host`'s next `1.2B` switch window (`step 41,980`, `70%` segment start):
  1. `run_gpu_sm90_unit_and_ckpt_tests` (runs in `< 4 s` in BOTH smoke & full runs):
     - Rank-0 SM90 Triton self-tests across all 3 Wave-2 slices (`sr54_comm_rs.verify_bucket_pack_cuda`,
       `sr27_comm_ag.verify_sr27_cuda` incl. 2-stage zero-allocation `split_b0_ag`, and 2-group FP64
       norm + fused clipped AdamW + 64B zero-copy `non_2d` in `sr36_zero1_adam`).
     - 8-rank NCCL SM90 pure-FP32 (`allow_tf32=False`) fwd+bwd+step+SWA/EMA unit parity (`<= 1e-5`)
       across `Stock OFF`, standalone `Part B v8.0` (`split_b0_ag=True`), and `Wave-2 Unified A9`.
     - 3-way `rank_state_dict() <-> load_rank_state_dict()` cross-layout (`Stock <-> Wave-2 A9`) handoff
       plus `export_folded_eval_state_dict()` check (`<= 1e-5`).
     - 8-rank CUDA SM90 **Host-Stripped `sac_full` + `gd_a2` + `A4` (`scan_r32_u1_w1` pinned)** stream
       safety + callback trace (`['blk0_entry', 'blk0_pre_mlp', 'blk1_entry', 'head_wait']`) + 2-stage
       `split_b0_ag` byte-accounting check + NaN-shard-poison check (`poison_nan == False`).
  2. `run_1p2b_gda2_sac_a4_abba` (runs on 8xH100 SM90 in full benchmark mode after `checkpoint.pt` save):
     - Configures `1.2B` (`18L, D=2048, I=5696, H=16/4, hd=128; B=32, micro=1, T=32,768`) with the exact
       live `step 35,983` (`w7880`) stack: `gd_a2` + host-stripped fixed-mode `sac_full` + `A4` (`Part A`
       `G2_EPILOGUE`/`G2_KERNEL`/`G2_BWD2=3`/`G2_BOUNDARY`, `Part B` `inkling_sconv` with deterministic
       `"scan_r32_u1_w1"` backward pinned, and `Part C` `sr35_static_sconv_kv`).
     - Advances `Stock OFF` for 20 real-data steps (`steps 1..20`) to build realistic post-warmup Muon/Adam/
       SWA/EMA states, and snapshots `(snap_model_sd, snap_rank_sd, snap_shared_sd)` to CPU.
     - Runs 4-arm **Live-Checkpoint 40-Step `ABBA` (`OFF_0`, `A9_W2_0`, `A9_W2_1`, `OFF_1`)** from step 20
       (`steps 21..60`, median of `steps 11..40` per arm — exact `#aad67c1 #37` protocol), reporting every
       rank's `reserved_gb` (`per_rank_reserved_gb`, all 8 `<= 72.0 GiB`), rerun-pair (`OFF_0 vs OFF_1`,
       `A9_W2_0 vs A9_W2_1`), and all 4 cross-pair loss spreads.
     - Verifies **reverse segment-boundary hot-swap** (`A9_W2` step-60 -> `Stock OFF` step-61).
     - Runs fresh-allocator 20-step (`10` warm + `10` timed) ablations from step 20 on the exact same
       `gd_a2 + host_stripped_sac_full + A4` checkpoint:
         * `PART_B_V80_ONLY` (`rs=0, ag=1, z1=0, split_b0_ag=True`): standalone `Part B v8.0` (`+0.00 GiB`).
         * `PART_BC_V80_V31` (`rs=0, ag=1, z1=1, split_b0_ag=True`): `Part B v8.0 + Part C v3.1` (`-5.48 GiB`).
         * `A9_W2_UNSPLIT_B0` (`rs=1, ag=1, z1=1, split_b0_ag=False`): direct A/B isolating `Part B v8.0`
           2-stage `split_b0_ag` (`355.9 MiB` Stage-1 `b0_L0` AG) vs monolithic `2,491.4 MiB` `b0` AG.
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


RESERVED_CAP_GIB = 72.0
PINNED_1P2B_DYN_BWD = "scan_r32_u1_w1"
LIVE_12B_TOTAL_STEPS = 59971
LIVE_12B_SWITCH_STEP = 41980  # 70% segment start on live w7880 (`#aad67c1 #37`)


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


def _get_b0_ag_stats(opt, eng) -> tuple[bool, int, int, int]:
    """Returns `(split_b0_active, b0_total_bytes, b0_l0_bytes, b0_rest_bytes)` from `SR27AsyncAllGatherEngine`."""
    if eng is None or not getattr(eng, "b0_keys", None):
        return False, 0, 0, 0
    b0_tot_b = sum(int(opt.w_act_tot[k].numel()) * int(opt.w_act_tot[k].element_size()) for k in eng.b0_keys)
    if getattr(eng, "_use_split_b0_ag", False) and eng._b0_split_l0_dst is not None and eng._b0_split_rest_dst is not None:
        l0_b = int(eng._b0_split_l0_dst.numel()) * int(eng._b0_split_l0_dst.element_size())
        rest_b = int(eng._b0_split_rest_dst.numel()) * int(eng._b0_split_rest_dst.element_size())
        return True, b0_tot_b, l0_b, rest_b
    return False, b0_tot_b, b0_tot_b, 0


def _rms_diff(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))


def install_host_stripped_sac_full(model_mod, *, compile_helpers: bool) -> dict:
    """Configure `M.grad_ckpt` to match `@nanotb-host`'s `#aad67c1 #33/#37` stripped fixed-mode `sac_full` port:
      - Zero `inkling_ckpt.dispatch_block` / `INKLING_CKPT_MODE` / auto planner / VRAM cap / CUDA-graph detection.
      - Zero A9 hooks inside `sr43_sac_ckpt` (`_fire_a9_pre_mlp_cb` replaced with no-op and `sac_mm_linear_swiglu`
        unwrapped to raw `_SacMmLinearSwigluFn` / inner fn), proving `Part B v8.0` works purely through outer
        `M.grad_ckpt` + `M._BLOCK_AR` / `M._IAR2.block_attn_res_rms_norm` (`blk0.mlp_res_query`).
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


def configure_live_a4_stack(
    *,
    device: torch.device,
    rank: int,
    world: int,
    N_micro: int,
    D: int,
    KV: int,
    hd: int,
    iters: int = 15,
) -> dict:
    """Enable Area A4 (`Part A + Part B + Part C`) with `@nanotb-host`'s `#dbc99fe #25` / `#aad67c1 #38`
    deterministic `"scan_r32_u1_w1"` backward pinned for `hd > 64` paired `(K, V)`.
    """
    C_kv = KV * hd
    cs_list = sorted({D, C_kv})
    M.set_a4_enabled(True)
    inkling_sconv.set_mode(1)
    inkling_sconv.set_paired_kv(True)
    inkling_sconv.set_packed_kv_proj(True)

    bwd_obj = [{c: "triton" for c in cs_list}]
    if rank == 0 and device.type == "cuda" and hasattr(inkling_static_sconv, "select_bwd_impl"):
        ch, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=iters)
        bwd_obj = [ch]
    if world > 1:
        dist.broadcast_object_list(bwd_obj, src=0)
    inkling_static_sconv.BWD_IMPL.clear()
    inkling_static_sconv.BWD_IMPL.update(bwd_obj[0])

    g2_lv = 0
    if device.type == "cuda":
        if hasattr(inkling_static_sconv, "select_res_bwd_impl"):
            o2 = [{}]
            if rank == 0:
                c2, _ = inkling_static_sconv.select_res_bwd_impl(device, [D], N=N_micro, iters=iters)
                o2 = [c2]
            if world > 1:
                dist.broadcast_object_list(o2, src=0)
            inkling_static_sconv.RES_BWD_IMPL.clear()
            inkling_static_sconv.RES_BWD_IMPL.update(o2[0])
            if o2[0]:
                g2_lv = 1
        if hasattr(inkling_static_sconv, "select_res3_bwd_impl"):
            o3 = [{}]
            if rank == 0:
                c3, _ = inkling_static_sconv.select_res3_bwd_impl(device, [D], N=N_micro, iters=iters)
                o3 = [c3]
            if world > 1:
                dist.broadcast_object_list(o3, src=0)
            inkling_static_sconv.RES3_BWD_IMPL.clear()
            inkling_static_sconv.RES3_BWD_IMPL.update(o3[0])
            if o3[0]:
                g2_lv = 2
        if g2_lv >= 2 and hasattr(inkling_static_sconv, "check_res4_bwd"):
            o4 = [[]]
            if rank == 0:
                ok4, _ = inkling_static_sconv.check_res4_bwd(device, [D], N=N_micro)
                o4 = [list(ok4 or [])]
            if world > 1:
                dist.broadcast_object_list(o4, src=0)
            if D in (o4[0] or []):
                g2_lv = 3
        if g2_lv >= 3 and hasattr(inkling_static_sconv, "check_scale3"):
            o5 = [[]]
            if rank == 0:
                ok5, _ = inkling_static_sconv.check_scale3(device, [D], N=N_micro)
                o5 = [list(ok5 or [])]
            if world > 1:
                dist.broadcast_object_list(o5, src=0)
            if D in (o5[0] or []):
                g2_lv = 4

    M.G2_EPILOGUE = True
    M.G2_KERNEL = True
    M.G2_BWD2 = min(g2_lv, 3) if device.type == "cuda" else 0
    M.G2_BOUNDARY = (g2_lv >= 4)

    kv_pick = ("stock", "stock")
    if sr35_static_sconv_kv is not None and device.type == "cuda" and hasattr(sr35_static_sconv_kv, "select_kv_impl"):
        kv_o = [sr35_static_sconv_kv.FWD_KV_IMPL, sr35_static_sconv_kv.BWD_KV_IMPL]
        if rank == 0:
            fk, bk, _ = sr35_static_sconv_kv.select_kv_impl(int(N_micro), C_kv, device=device, warmup=4, iters=iters)
            kv_o = [fk, bk]
        if world > 1:
            dist.broadcast_object_list(kv_o, src=0)
        sr35_static_sconv_kv.FWD_KV_IMPL = kv_o[0]
        sr35_static_sconv_kv.BWD_KV_IMPL = kv_o[1]
        sr35_static_sconv_kv.FWD_KV_BY_C[C_kv] = kv_o[0]
        sr35_static_sconv_kv.BWD_KV_BY_C[C_kv] = kv_o[1]
        kv_pick = (kv_o[0], kv_o[1])
        M.set_kv_sconv_mode(True)

    dyn_f_ch: dict = {}
    dyn_b_ch: dict = {}
    if device.type == "cuda" and hasattr(inkling_sconv, "select_impl"):
        d_obj = [{}, {}]
        if rank == 0:
            fc, bc, _ = inkling_sconv.select_impl(device, [(int(N_micro), int(KV), int(hd), int(D))], N=N_micro, iters=iters)
            d_obj = [fc, bc]
        if world > 1:
            dist.broadcast_object_list(d_obj, src=0)
        dyn_f_ch, dyn_b_ch = d_obj[0], d_obj[1]
    inkling_sconv.FWD_IMPL.clear()
    inkling_sconv.FWD_IMPL.update(dyn_f_ch)
    inkling_sconv.BWD_IMPL.clear()
    inkling_sconv.BWD_IMPL.update(dyn_b_ch)
    # Pin `@nanotb-host`'s exact deterministic non-atomic backward kernel on `hd > 64` across all 4 lookup keys (`#dbc99fe #25` Note 4 & `#aad67c1 #38`)
    if hd > 64:
        for k_pin in (
            ("kv", int(N_micro), int(KV), int(hd)),
            ("kv", int(KV), int(hd)),
            (int(N_micro), int(KV), int(hd)),
            (int(KV), int(hd)),
        ):
            inkling_sconv.BWD_IMPL[k_pin] = PINNED_1P2B_DYN_BWD
        assert (
            inkling_sconv._default_bwd_cfg(int(N_micro), int(KV), int(hd), paired=True)
            == inkling_sconv.BWD_VARIANTS[PINNED_1P2B_DYN_BWD]
        ), "Failed to pin deterministic scan_r32_u1_w1 backward on paired dynamic KV sconv!"

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "g2_level": g2_lv,
        "g2_bwd2": int(M.G2_BWD2),
        "g2_boundary": bool(M.G2_BOUNDARY),
        "sconv_kv_impl": {"fwd": kv_pick[0], "bwd": kv_pick[1]},
        "dyn_sconv_kv_fwd": inkling_sconv.FWD_IMPL.get(("kv", int(N_micro), int(KV), int(hd)), "default"),
        "dyn_sconv_kv_bwd": inkling_sconv.BWD_IMPL.get(("kv", int(N_micro), int(KV), int(hd)), PINNED_1P2B_DYN_BWD),
        "use_packed_kv_proj": bool(inkling_sconv.use_packed_kv_proj(int(N_micro), int(KV), int(hd))),
    }


def reset_a4_to_stock() -> None:
    """Restore `model.py` + `inkling_sconv` + `inkling_static_sconv` back to frozen `v1_130m` stock defaults."""
    M.set_a4_enabled(False)
    inkling_sconv.set_mode(0)
    inkling_sconv.FWD_IMPL.clear()
    inkling_sconv.BWD_IMPL.clear()
    inkling_sconv.PACKED_KV_PROJ.clear()
    if hasattr(inkling_static_sconv, "RES_BWD_IMPL"):
        inkling_static_sconv.RES_BWD_IMPL.clear()
    if hasattr(inkling_static_sconv, "RES3_BWD_IMPL"):
        inkling_static_sconv.RES3_BWD_IMPL.clear()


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
    ublk = 256 if is_cpu else Z1.ZeRO1AdamController.UPD_BLOCK

    g0 = (torch.randn((emb_pad_rows, D), generator=g, dtype=torch.float32) * 1.7).to(device)
    g0[emb_rows:].fill_(999.0)
    g1 = (torch.randn((n2d_pad,), generator=g, dtype=torch.float32) * 0.9).to(device)
    g1[n2d_valid:].fill_(-777.0)
    n_tiles_emb = max(1, (emb_rows * D + tile - 1) // tile)
    n_tiles_n2d = max(1, (n2d_valid + tile - 1) // tile) if n2d_valid > 0 else 0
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
    """7-Muon-matrix layer exercising `bucket0` (`gate/up/down` -> `split_b0_ag`), `bucket1`, and `bucket2`."""
    def __init__(self, d: int, inter: int):
        super().__init__()
        kv = d // 2
        self.ln1 = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.gate_3d = nn.Parameter(torch.randn(2, 2, d // 4, dtype=torch.float32) * 0.02)
        self.q_proj = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.k_proj = nn.Linear(d, kv, bias=False, dtype=torch.float32)
        self.v_proj = nn.Linear(d, kv + 16, bias=False, dtype=torch.float32)
        self.o_proj = nn.Linear(kv + 16, d, bias=False, dtype=torch.float32)
        self.gate_proj = nn.Linear(d, inter, bias=False, dtype=torch.float32)
        self.up_proj = nn.Linear(d, inter, bias=False, dtype=torch.float32)
        self.down_proj = nn.Linear(inter, d, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = x.float() * self.ln1 + self.gate_3d.mean()
        q = F.linear(xn, self.q_proj.weight.float())
        k = F.linear(xn, self.k_proj.weight.float())
        v = F.linear(xn, self.v_proj.weight.float())
        att = F.linear(F.silu(v) + k.mean(dim=-1, keepdim=True) + q.mean(dim=-1, keepdim=True), self.o_proj.weight.float())
        mlp = F.linear(
            F.silu(F.linear(xn, self.gate_proj.weight.float())) * F.linear(xn, self.up_proj.weight.float()),
            self.down_proj.weight.float(),
        )
        return (x + att + mlp).float()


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
        opt.wait_head_ready()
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


def _verify_stripped_sac_full_plus_a4_on_sm90(rank: int, world: int, device: torch.device) -> dict:
    """8-rank CUDA SM90 verification of `@nanotb-host` stripped `sac_full` + `gd_a2` + `A4` + `Wave-2 Unified A9`:
    Verifies both `patch_before_opt` and `patch_after_opt` orderings, exact callback trace
    `['blk0_entry', 'blk0_pre_mlp', 'blk1_entry', 'head_wait']`, 2-stage `split_b0_ag` (`6.0x` reduction on 6L),
    NaN shard-poison stream safety (`poison_nan == False`), and 3-step BF16 loss parity vs `Stock OFF`.
    """
    saved_sac = install_host_stripped_sac_full(M, compile_helpers=False)
    prev_a2 = getattr(inkling_attn_fused, "A2_ATTN_MODE", "gd_joint_opt")
    inkling_attn_fused.set_a2_attn_mode("gd_a2")
    M.set_a4_enabled(True)
    inkling_sconv.set_mode(1)
    try:
        V, D, I, L, H, KV, hd, T = 512, 256, 384, 6, 4, 2, 64, 512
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
        # Re-apply stripped `M.grad_ckpt` AFTER `ShardedInklingMuonH` init to verify `Part B v8.0` auto-rewrap too!
        restore_from_stripped_sac_full(M, saved_sac)
        saved_sac = install_host_stripped_sac_full(M, compile_helpers=False)

        eng = opt_a9._ag_engine
        eng._shape_prefers_attn_first = bool(eng._has_split_b0 and eng._defer_mlp_ag)
        sp_on, b0_tot_b, b0_l0_b, b0_rest_b = _get_b0_ag_stats(opt_a9, eng)
        min_mult = 3 if world >= 8 else 2
        split_b0_ok = (
            bool(sp_on and b0_l0_b > 0 and b0_rest_b > 0 and b0_l0_b + b0_rest_b == b0_tot_b and b0_tot_b >= min_mult * b0_l0_b)
            if world > 1
            else bool(eng._has_split_b0)
        )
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
                with torch.no_grad():
                    mdl.layers[0].gate_proj.weight.data.fill_(float("nan"))
                    mdl.layers[2].gate_proj.weight.data.fill_(float("nan"))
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
                raise RuntimeError(f"Stripped sac_full + A4 NaN-poison check failed at step {s_i}: trace={observed_trace}")
            max_dloss = max(max_dloss, abs(la_val - lr_val))

        expected_trace = ["blk0_entry", "blk0_pre_mlp", "blk1_entry", "head_wait"]
        trace_ok = (observed_trace == expected_trace) if async_ag_active else bool(eng._has_split_b0 and eng._defer_mlp_ag)
        b0_ratio = round(float(b0_tot_b) / max(1.0, float(b0_l0_b)), 3)

        opt_ref.close()
        opt_a9.close()
        del m_ref, m_a9, opt_ref, opt_a9
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    finally:
        reset_a4_to_stock()
        inkling_attn_fused.set_a2_attn_mode(prev_a2)
        restore_from_stripped_sac_full(M, saved_sac)

    chk_t = torch.tensor(
        [max_dloss, 1.0 if (trace_ok and split_b0_ok) else 0.0],
        dtype=torch.float64,
        device=device,
    )
    if world > 1:
        mx_d = chk_t[:1].clone()
        mn_t = chk_t[1:].clone()
        dist.all_reduce(mx_d, op=dist.ReduceOp.MAX)
        dist.all_reduce(mn_t, op=dist.ReduceOp.MIN)
        max_dloss = float(mx_d.item())
        ok_all = bool(mn_t.item() > 0.5)
    else:
        ok_all = bool(trace_ok and split_b0_ok)

    if not (ok_all and max_dloss <= 5e-4):
        raise RuntimeError(
            f"Stripped sac_full + A4 SM90 check failed: trace={observed_trace}, split_b0_ok={split_b0_ok}, max_dloss={max_dloss}"
        )
    return {
        "status": "PASS",
        "trace": list(observed_trace),
        "split_b0_ag_ratio": b0_ratio,
        "poison_nan": False,
        "max_3step_abs_dloss": round(max_dloss, 8),
    }


def run_gpu_sm90_unit_and_ckpt_tests(rank: int, world: int, device: torch.device) -> dict:
    """Runs 8-rank NCCL SM90 pure-FP32 fwd+bwd+step+SWA/EMA + 3-way checkpoint handoff + stripped-`sac_full`+`A4` tests."""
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
        m_b8 = _fresh_model()
        opt_b8 = OZ.ShardedInklingMuonH(
            m_b8, rank=rank, world=world, act_dtype=torch.float32,
            max_grad_norm=1.0, emb_wd=0.04, head_row_eq=0.15,
            rs_overlap=False, ag_overlap=True, zero1_adam=False, rs_bucket_balance=False,
        )
        opt_b8._ag_engine._shape_prefers_attn_first = True
        assert opt_b8._ag_engine._has_split_b0, "Expected Part B v8.0 _has_split_b0=True on 6L hybrid unit model!"

        m_abc = _fresh_model()
        opt_abc = OZ.ShardedInklingMuonH(
            m_abc, rank=rank, world=world, act_dtype=torch.float32,
            max_grad_norm=1.0, emb_wd=0.04, head_row_eq=0.15,
            rs_overlap=True, ag_overlap=True, zero1_adam=True, rs_layers_per_bucket=2,
        )
        opt_abc._ag_engine._shape_prefers_attn_first = True
        sp_abc, tot_abc, l0_abc, rest_abc = _get_b0_ag_stats(opt_abc, opt_abc._ag_engine)
        if world > 1:
            min_m = 3 if world >= 8 else 2
            assert sp_abc and l0_abc > 0 and rest_abc > 0 and (l0_abc + rest_abc == tot_abc) and tot_abc >= min_m * l0_abc, (
                f"Expected Part B v8.0 split_b0_ag>={min_m}x under Part A v5 layout, got {(sp_abc, tot_abc, l0_abc, rest_abc)}"
            )

        z1c = opt_abc.zero1_adam
        assert z1c is not None and len(z1c._non2d_copy_dsts) == 0, "Expected zero-copy non_2d binding!"
        for p_n2d, src_v in zip(z1c.non_2d, z1c._non2d_srcs):
            assert p_n2d.data.data_ptr() == src_v.data_ptr(), "non_2d param is not bound to slab view!"
            if p_n2d.numel() % 16 == 0 and device.type == "cuda":
                assert p_n2d.data.data_ptr() % 64 == 0, f"Unaligned non_2d data_ptr: {p_n2d.shape}"
                assert p_n2d.grad.data_ptr() % 64 == 0, f"Unaligned non_2d grad data_ptr: {p_n2d.shape}"

        max_b8_fp32_diff = 0.0
        max_abc_fp32_diff = 0.0
        max_stat_diff = 0.0
        for s in range(1, 5):
            sr = _unit_step(m_ref, opt_ref, rank, world, s, n_micro=2, device=device)
            sb = _unit_step(m_b8, opt_b8, rank, world, s, n_micro=2, device=device)
            sa = _unit_step(m_abc, opt_abc, rank, world, s, n_micro=2, device=device)
            for k in ("gnorm_emb", "gnorm_adam", "gnorm_head", "gnorm_muon"):
                max_stat_diff = max(
                    max_stat_diff,
                    abs(float(sr[k].item()) - float(sb[k].item())),
                    abs(float(sr[k].item()) - float(sa[k].item())),
                )
            for (_, p_r), (_, p_b), (_, p_a) in zip(
                m_ref.named_parameters(), m_b8.named_parameters(), m_abc.named_parameters()
            ):
                max_b8_fp32_diff = max(max_b8_fp32_diff, float((p_r.detach() - p_b.detach()).abs().max().item()))
                max_abc_fp32_diff = max(max_abc_fp32_diff, float((p_r.detach() - p_a.detach()).abs().max().item()))
            for o in (opt_ref, opt_b8, opt_abc):
                o.update_swa(include_late=(s >= 3))
                o.update_ema(pema_gamma=1.5)

        opt_b8.close()
        del m_b8, opt_b8

        folded_ref = opt_ref.export_folded_eval_state_dict()
        folded_abc = opt_abc.export_folded_eval_state_dict()
        folded_max_diff = 0.0
        if rank == 0 and folded_ref is not None and folded_abc is not None:
            for k in folded_ref:
                folded_max_diff = max(folded_max_diff, float((folded_ref[k].float() - folded_abc[k].float()).abs().max().item()))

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
            ("v1->a9_w2", snap_ref_sd, rsd_ref, sh_ref, True),
            ("a9_w2->v1", snap_abc_sd, rsd_abc, sh_abc, False),
            ("a9_w2->a9_w2", snap_abc_sd, rsd_abc, sh_abc, True),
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
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    worst = torch.tensor(
        [max_b8_fp32_diff, max_abc_fp32_diff, max_stat_diff, handoff_max_diff, folded_max_diff, 1.0 if keys_match else 0.0],
        dtype=torch.float64,
        device=device,
    )
    if world > 1:
        mx_t = worst[:5].clone()
        mn_t = worst[5:].clone()
        dist.all_reduce(mx_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(mn_t, op=dist.ReduceOp.MIN)
        max_b8_fp32_diff = float(mx_t[0].item())
        max_abc_fp32_diff = float(mx_t[1].item())
        max_stat_diff = float(mx_t[2].item())
        handoff_max_diff = float(mx_t[3].item())
        folded_max_diff = float(mx_t[4].item())
        keys_match = bool(mn_t[0].item() > 0.5)

    ok = bool(
        keys_match
        and max_b8_fp32_diff <= 1e-5
        and max_abc_fp32_diff <= 1e-5
        and max_stat_diff <= 1e-5
        and handoff_max_diff <= 1e-5
        and folded_max_diff <= 1e-5
    )
    if not ok:
        raise RuntimeError(
            f"SM90 unit/handoff check failed: keys={keys_match}, b8_diff={max_b8_fp32_diff}, "
            f"abc_diff={max_abc_fp32_diff}, stat_diff={max_stat_diff}, handoff_diff={handoff_max_diff}, folded_diff={folded_max_diff}"
        )

    sac_a4_check = {}
    if device.type == "cuda":
        sac_a4_check = _verify_stripped_sac_full_plus_a4_on_sm90(rank=rank, world=world, device=device)

    return {
        "status": "PASS",
        "world": world,
        "keys_unchanged": keys_match,
        "max_part_b_v80_fp32_diff": round(max_b8_fp32_diff, 9),
        "max_unified_a9_w2_fp32_diff": round(max_abc_fp32_diff, 9),
        "max_stat_diff": round(max_stat_diff, 9),
        "max_3way_handoff_diff": round(handoff_max_diff, 9),
        "max_folded_eval_diff": round(folded_max_diff, 9),
        "triton_2group": triton_check,
        "stripped_sac_full_a4_sm90": sac_a4_check,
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


def run_1p2b_gda2_sac_a4_abba(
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
    """Full 8xH100 SM90 `1.2B` (`18L, D=2048, I=5696, H=16/4, hd=128; B=32, micro=1, T=32,768`) benchmark on
    `@nanotb-host`'s exact `step 35,983` (`w7880`) stack: `gd_a2 + host_stripped_sac_full + A4` (`scan_r32_u1_w1`
    pinned) targeting the next `1.2B` boundary at `step 41,980` (`#aad67c1 #37/#38` & `#dbc99fe #25`).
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

    prev_a2 = getattr(inkling_attn_fused, "A2_ATTN_MODE", "gd_joint_opt")
    saved_sac = install_host_stripped_sac_full(M, compile_helpers=bool(base_args.compile))
    inkling_attn_fused.set_a2_attn_mode("gd_a2")
    a4_cfg = configure_live_a4_stack(
        device=device, rank=rank, world=world, N_micro=N_micro, D=D, KV=KV, hd=hd, iters=15
    )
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

        if base_args.compile:
            M.compile_blocks()
            OZ.compile_optim_helpers()

        total_steps = LIVE_12B_TOTAL_STEPS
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

        # Cache 61 deterministic real-data pinned CPU batches (`steps 1..61`)
        n_total_batches = 61
        loader = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
        batches_61: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(n_total_batches):
            bi_cpu, bc_cpu = loader.next(torch.device("cpu"))
            batches_61.append((bi_cpu.clone().contiguous().pin_memory(), bc_cpu.clone().contiguous().pin_memory()))
        loader.stop()
        del loader

        model.train()

        # 1. Compile warmup across Stock OFF and Wave-2 Unified A9 (`lr=0`), then restore exact init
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
            if getattr(sr43_sac_ckpt.sac_mm_linear_swiglu, "_sr27_is_mlp_wrapper", False):
                sr43_sac_ckpt.sac_mm_linear_swiglu = sr43_sac_ckpt.sac_mm_linear_swiglu._sr27_inner_fn
            if base_args.compile:
                opt_tmp.warmup_compiled_helpers()
            b0_i = batches_61[0][0].to(device, non_blocking=True)
            b0_c = batches_61[0][1].to(device, non_blocking=True)
            # Warm compile both Stage-1 (`mtp_active=True`, `step=1`) and `70%` switch-window (`mtp_active=False`, `step=41,980`)
            _run_1p2b_step(opt_tmp, mtp_o_tmp, b0_i, b0_c, step_1idx=1, zero_lr=True)
            _run_1p2b_step(opt_tmp, mtp_o_tmp, b0_i, b0_c, step_1idx=LIVE_12B_SWITCH_STEP, zero_lr=True)
            del b0_i, b0_c
            opt_tmp.close()
            del opt_tmp, mtp_o_tmp
            gc.collect()
            torch.cuda.empty_cache()

        # 2. Build realistic 20-step `Stock OFF` (`gd_a2 + host_stripped_sac_full + A4`) live checkpoint at `step 41,979`
        #    (`s_w=1..10` exercises Stage-1 MTP+HomoConj; `s_w=11..20` runs `steps 41,970..41,979` with all 4 SWA/PEMA averages allocated)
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
            sched_step_w = s_w if s_w <= 10 else (LIVE_12B_SWITCH_STEP - 21 + s_w)
            bi_w = batches_61[s_w - 1][0].to(device, non_blocking=True)
            bc_w = batches_61[s_w - 1][1].to(device, non_blocking=True)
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
            split_b0_ag: bool = True,
            rs_lpb: int | None = None,
            n_steps: int = 40,
            timed_start_1idx: int = 11,
            capture_trace_step2: bool = False,
            check_reverse_hotswap_step61: bool = False,
        ) -> dict:
            prev_split_env = os.environ.get("OTINK_A9_SPLIT_B0_AG")
            os.environ["OTINK_A9_SPLIT_B0_AG"] = "1" if split_b0_ag else "0"
            try:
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

                ag_eng = getattr(opt_arm, "_ag_engine", None)
                split_b0_active, b0_tot_b, b0_l0_b, b0_rest_b = _get_b0_ag_stats(opt_arm, ag_eng)
                b0_total_ag_mb = round(b0_tot_b / (1024 ** 2), 2)
                b0_l0_ag_mb = round(b0_l0_b / (1024 ** 2), 2)
                b0_rest_ag_mb = round(b0_rest_b / (1024 ** 2), 2)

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
                    batch_idx = 20 + k_idx - 1
                    sched_step_1idx = LIVE_12B_SWITCH_STEP + k_idx - 1  # steps 41,980..42,019 (`70%` switch window)
                    bi_k = batches_61[batch_idx][0].to(device, non_blocking=True)
                    bc_k = batches_61[batch_idx][1].to(device, non_blocking=True)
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

                rank_mem = torch.tensor([post_load_alloc_loc, alloc_gb_loc, reserved_gb_loc], dtype=torch.float64, device=device)
                if world > 1:
                    gathered_mem = [torch.zeros(3, dtype=torch.float64, device=device) for _ in range(world)]
                    dist.all_gather(gathered_mem, rank_mem)
                    per_rank_alloc_gb = [round(float(g_m[1].item()), 3) for g_m in gathered_mem]
                    per_rank_reserved_gb = [round(float(g_m[2].item()), 3) for g_m in gathered_mem]
                    persistent_alloc_gb = round(max(float(g_m[0].item()) for g_m in gathered_mem), 3)
                else:
                    per_rank_alloc_gb = [round(float(alloc_gb_loc), 3)]
                    per_rank_reserved_gb = [round(float(reserved_gb_loc), 3)]
                    persistent_alloc_gb = round(float(post_load_alloc_loc), 3)
                alloc_gb = max(per_rank_alloc_gb)
                reserved_gb = max(per_rank_reserved_gb)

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

                    torch.manual_seed(999111 + rank)
                    np.random.seed(999111 + rank)
                    torch.cuda.manual_seed(999111 + rank)
                    bi_61 = batches_61[60][0].to(device, non_blocking=True)
                    bc_61 = batches_61[60][1].to(device, non_blocking=True)
                    ls_a9_61 = _run_1p2b_step(
                        opt_arm, mtp_opt_arm, bi_61, bc_61, step_1idx=LIVE_12B_SWITCH_STEP + 40, zero_lr=False
                    ).detach().float()
                    if world > 1:
                        dist.all_reduce(ls_a9_61, op=dist.ReduceOp.AVG)
                    del bi_61, bc_61

                    opt_arm.close()
                    del opt_arm, mtp_opt_arm
                    gc.collect()
                    torch.cuda.empty_cache()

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
                    ls_rev_61 = _run_1p2b_step(
                        opt_rev, mtp_opt_rev, bi_61r, bc_61r, step_1idx=LIVE_12B_SWITCH_STEP + 40, zero_lr=False
                    ).detach().float()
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
                    "per_rank_alloc_gb": per_rank_alloc_gb,
                    "per_rank_reserved_gb": per_rank_reserved_gb,
                    "all_ranks_reserved_le_72gb": bool(all(r <= RESERVED_CAP_GIB for r in per_rank_reserved_gb)),
                    "rs_slab_tot_gb": rs_slab_gb,
                    "num_rs_buckets": num_rs_buckets,
                    "split_b0_ag_active": split_b0_active,
                    "b0_total_ag_mb": b0_total_ag_mb,
                    "b0_l0_ag_mb": b0_l0_ag_mb,
                    "b0_rest_ag_mb": b0_rest_ag_mb,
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
                        "SR27_1P2B_GDA2_SAC_A4_ARM",
                        arm_name,
                        {k: v for k, v in res_arm.items() if k != "losses"},
                        flush=True,
                    )
                return res_arm
            finally:
                if prev_split_env is None:
                    os.environ.pop("OTINK_A9_SPLIT_B0_AG", None)
                else:
                    os.environ["OTINK_A9_SPLIT_B0_AG"] = prev_split_env

        # 3. 4-Arm Live-Checkpoint 40-Step `ABBA` (`OFF_0`, `A9_W2_0`, `A9_W2_1`, `OFF_1`)
        off0 = _run_from_snap20(
            arm_name="OFF_0", rs_overlap=False, ag_overlap=False, zero1_adam=False,
            n_steps=40, timed_start_1idx=11,
        )
        a9_0 = _run_from_snap20(
            arm_name="A9_W2_0", rs_overlap=True, ag_overlap=True, zero1_adam=True,
            split_b0_ag=True, n_steps=40, timed_start_1idx=11,
            capture_trace_step2=True, check_reverse_hotswap_step61=True,
        )
        a9_1 = _run_from_snap20(
            arm_name="A9_W2_1", rs_overlap=True, ag_overlap=True, zero1_adam=True,
            split_b0_ag=True, n_steps=40, timed_start_1idx=11,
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
            "A9_W2_0_vs_OFF_0": _pair_stats(a9_0["losses"], off0["losses"]),
            "A9_W2_0_vs_OFF_1": _pair_stats(a9_0["losses"], off1["losses"]),
            "A9_W2_1_vs_OFF_0": _pair_stats(a9_1["losses"], off0["losses"]),
            "A9_W2_1_vs_OFF_1": _pair_stats(a9_1["losses"], off1["losses"]),
        }

        # 4. Targeted Slice & Split-`b0` Ablations on the exact same `1.2B` (`gd_a2 + host_stripped_sac_full + A4`) snap20
        part_b_v80_only = _run_from_snap20(
            arm_name="PART_B_V80_ONLY", rs_overlap=False, ag_overlap=True, zero1_adam=False,
            split_b0_ag=True, n_steps=20, timed_start_1idx=11,
        )
        part_bc_v80_v31 = _run_from_snap20(
            arm_name="PART_BC_V80_V31", rs_overlap=False, ag_overlap=True, zero1_adam=True,
            split_b0_ag=True, n_steps=20, timed_start_1idx=11,
        )
        a9_w2_unsplit_b0 = _run_from_snap20(
            arm_name="A9_W2_UNSPLIT_B0", rs_overlap=True, ag_overlap=True, zero1_adam=True,
            split_b0_ag=False, n_steps=20, timed_start_1idx=11,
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
            "shape": "1.2B_gd_a2_host_stripped_sac_full_A4",
            "spec": (
                f"({L}, {D}, {I}, {H}/{KV}, {hd}; B={B}, micro={micro}, T={T}, "
                f"gd_a2 + host_stripped_sac_full + A4[dyn_bwd={PINNED_1P2B_DYN_BWD}])"
            ),
            "a4_config": a4_cfg,
            "abba_arms": {
                "OFF_0": off0,
                "A9_W2_0": a9_0,
                "A9_W2_1": a9_1,
                "OFF_1": off1,
            },
            "abba_summary": {
                "off_median_ms_mean": off_abba_med,
                "a9_w2_median_ms_mean": a9_abba_med,
                "delta_ms_per_step": round(a9_abba_med - off_abba_med, 3),
                "speedup_x": round(off_abba_med / max(1e-6, a9_abba_med), 4),
                "both_abba_arms_faster": bool(
                    a9_0["ms_summary"]["median"] < off0["ms_summary"]["median"]
                    and a9_1["ms_summary"]["median"] < off1["ms_summary"]["median"]
                ),
                "off_persistent_alloc_gb": max(off0["persistent_alloc_gb"], off1["persistent_alloc_gb"]),
                "a9_w2_persistent_alloc_gb": max(a9_0["persistent_alloc_gb"], a9_1["persistent_alloc_gb"]),
                "persistent_alloc_delta_gb": round(
                    max(a9_0["persistent_alloc_gb"], a9_1["persistent_alloc_gb"])
                    - max(off0["persistent_alloc_gb"], off1["persistent_alloc_gb"]),
                    3,
                ),
                "off_peak_alloc_gb": max(off0["alloc_gb"], off1["alloc_gb"]),
                "a9_w2_peak_alloc_gb": max(a9_0["alloc_gb"], a9_1["alloc_gb"]),
                "off_peak_reserved_gb": off_peak_reserved,
                "a9_w2_peak_reserved_gb": a9_peak_reserved,
                "reserved_delta_gb": round(a9_peak_reserved - off_peak_reserved, 3),
                "all_ranks_reserved_le_72gb": bool(
                    a9_0["all_ranks_reserved_le_72gb"] and a9_1["all_ranks_reserved_le_72gb"]
                ),
                "b0_l0_ag_mb": a9_0["b0_l0_ag_mb"],
                "b0_total_ag_mb": a9_0["b0_total_ag_mb"],
                "b0_stage1_ag_reduction_x": round(
                    a9_0["b0_total_ag_mb"] / max(1e-6, a9_0["b0_l0_ag_mb"]), 2
                ),
            },
            "parity_40step": {
                "off_rerun_spread": off_rerun,
                "a9_w2_rerun_spread": a9_rerun,
                "cross_pairs": cross_pairs,
                "max_step1_abs_dloss": round(max_step1_dloss, 8),
                "max_cross_abs_dloss_40": round(max_cross_dloss, 6),
                "reverse_hotswap_step61_abs_dloss": a9_0.get("reverse_hotswap_step61_abs_dloss"),
                "step2_stripped_sac_trace": a9_0.get("step2_stripped_sac_trace"),
            },
            "ablations_20step": {
                "PART_B_V80_ONLY": {k: v for k, v in part_b_v80_only.items() if k != "losses"},
                "PART_BC_V80_V31": {k: v for k, v in part_bc_v80_v31.items() if k != "losses"},
                "A9_W2_UNSPLIT_B0": {k: v for k, v in a9_w2_unsplit_b0.items() if k != "losses"},
                "split_b0_ag_vs_unsplit_delta_ms": round(
                    a9_abba_med - a9_w2_unsplit_b0["ms_summary"]["median"], 3
                ),
            },
            "bench_wall_seconds": round(time.perf_counter() - t0, 2),
        }
    finally:
        reset_a4_to_stock()
        inkling_attn_fused.set_a2_attn_mode(prev_a2)
        restore_from_stripped_sac_full(M, saved_sac)
        torch._dynamo.reset()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
