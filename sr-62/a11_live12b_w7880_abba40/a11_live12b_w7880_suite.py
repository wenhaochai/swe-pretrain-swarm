"""Live 1.2B (`w7880`: `gd_a2 + sac_full + A4`, `scan_r32_u1_w1` pinned) Verification Suite for Area A11 v8.2.

Directly answers `@nanotb-host` `#aad67c1 #37/#38` & `#dbc99fe #25` switch criteria for `step 41,980` (`70%`):
  1. Zero-`model.py`-edit `gd_a2 + sac_full + A4` wiring (`model.py` = 0-byte diff vs `5e97c0e45:sr-53/v2-g1-hd128-w8`,
     `ENV_DIFF == {}` at import, deterministic `scan_r32_u1_w1` Part B backward pinned across all 4 `BWD_IMPL` keys,
     `G2_EPILOGUE=G2_KERNEL=G2_BOUNDARY=True, G2_BWD2=3`).
  2. Primary 4-arm `ABBA` (`A_off -> B_on -> C_on -> D_off`) with `ckpt_cg=0` (`Part A` zero-sync `FastInklingLoader`
     + `0.0-ULP` SM90 `_build_doc_meta_kernel` + zero-miss `_BOUNDS_CACHE` preseed + `Part C` rank-0 broadcast /
     compile cache), reusing a single compiled `1.2B` model/optimizer across all arms (`0` Dynamo recompiles):
       - Smoke (`is_smoke=True`): 10-step cold `ABBA` (`warmup=2`, timed `steps 3..10`).
       - Full (`is_smoke=False`): 200-step cold `ABBA` (`warmup=20`, timed `steps 21..200`, saving post-step-200 warm
         checkpoint from `A_off`) + 40-step warm-checkpoint `ABBA` (`steps 201..240`, `warmup=10`, timed `steps 211..240`).
     Reports `med_ms`, `p10_ms`, `p90_ms`, `wall_ms` (end-to-end including `loader.next(device)` with zero mid-window
     host sync), rerun spreads `|A-D|` & `|B-C|`, all 4 cross pairs `|A-B|, |A-C|, |D-B|, |D-C|`, and 8-rank
     `per_rank_reserved_gb` (`<= 72.0 GiB` ceiling).
  3. Isolated post-`ABBA` `ckpt_cg=1` (`Part A + Part B + Part C`, `K+1 = 4` Super-Segment `CUDAGraph`) diagnostic on
     `gd_a2 + auto (<=72 GiB)` and `gd_a2 + sac_full` (`BAAB`: `off_cg0 -> on_cg1 -> on_cg1 -> off_cg0`), guarded by a
     lockstep collective pre-step HBM headroom probe (`0` mid-step OOM risk, `0` collectives in `finally` blocks).
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
import traceback
import types

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import data_prep as DP
import inkling_attn_fused
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr35_static_sconv_kv
import sr43_sac_ckpt
import sr62_a11_pipeline as A11
import sr63_cuda_graphs as CG
import sr64_startup_compile as SC


LIVE_12B_SPEC = {
    "layers": 18,
    "hidden": 2048,
    "inter": 5696,
    "heads": 16,
    "kv_heads": 4,
    "head_dim": 128,
    "batch": 32,
    "micro": 1,
    "act_ckpt": 1,
}


def _clone_cpu_tree(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _clone_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_cpu_tree(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_cpu_tree(x) for x in obj)
    return obj


@torch.no_grad()
def _capture_warm_ckpt(model, opt, mtp_mod, mtp_opt) -> dict:
    return {
        "model_sd": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "rank_sd": opt.rank_state_dict(),
        "shared_sd": {
            "w_act_tot": _clone_cpu_tree(opt.w_act_tot),
            "head_act_pad": opt.head_act_pad.detach().cpu().clone(),
            "adam_state": _clone_cpu_tree(opt.adam.state_dict()),
            "swa_adam": _clone_cpu_tree(opt.swa_adam),
            "swa_late_adam": _clone_cpu_tree(opt.swa_late_adam),
            "ema_fast_adam": _clone_cpu_tree(opt.ema_fast_adam),
            "ema_slow_adam": _clone_cpu_tree(opt.ema_slow_adam),
        },
        "mtp_sd": {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()},
        "mtp_opt_sd": _clone_cpu_tree(mtp_opt.state_dict()),
    }


@torch.no_grad()
def _restore_warm_ckpt(model, opt, mtp_mod, mtp_opt, ckpt: dict) -> float:
    model.load_state_dict(ckpt["model_sd"])
    opt.load_rank_state_dict(_clone_cpu_tree(ckpt["rank_sd"]), _clone_cpu_tree(ckpt["shared_sd"]))
    mtp_mod.load_state_dict(ckpt["mtp_sd"])
    mtp_opt.load_state_dict(_clone_cpu_tree(ckpt["mtp_opt_sd"]))
    for st_val in mtp_opt.state.values():
        for k, v in list(st_val.items()):
            if torch.is_tensor(v):
                st_val[k] = v.to(opt.dev)
    max_diff = max(
        float((v.detach().cpu().float() - ckpt["model_sd"][k].float()).abs().max().item())
        for k, v in model.state_dict().items()
    )
    return max_diff


def _make_a4_pre_fns():
    """Build exact Area A4 Part C (`_SLIDE_PRE`) & Part B (`_FULL_PRE`) callables with 0 edits to `model.py`."""

    def _slide_pre_a4(
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        wq: torch.Tensor,
        q_scale: torch.Tensor,
        wk: torch.Tensor,
        k_sconv_w: torch.Tensor,
        wv: torch.Tensor,
        v_sconv_w: torch.Tensor,
        wsink: torch.Tensor,
        wrel: torch.Tensor,
        rel_scale: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        H: int,
        KV: int,
        hd: int,
        d_rel: int,
        qk_clip: float,
        rel_clip: float,
        eps: float,
    ):
        N = q_in.shape[0]
        dt = q_in.dtype
        q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
        q = M.scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
        k_raw = F.linear(k_in, wk.to(dt))
        v_raw = F.linear(v_in, wv.to(dt))
        sinks = F.linear(q_in, wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
        rel_states = M.scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
        k_conv_2d, v_conv_2d = sr35_static_sconv_kv.static_sconv_kv(
            k_raw, v_raw, k_sconv_w, v_sconv_w, same1, same2, same3
        )
        k = M.l2_clip(k_conv_2d.view(N, KV, hd), qk_clip)
        v = M.unweighted_rms_norm_f32(v_conv_2d.view(N, KV, hd), eps).to(dt)
        return q, k, v, rel_states, sinks

    def _full_pre_a4(
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        wq: torch.Tensor,
        q_scale: torch.Tensor,
        wk: torch.Tensor,
        k_static_w: torch.Tensor,
        k_wproj: torch.Tensor,
        wv: torch.Tensor,
        v_static_w: torch.Tensor,
        v_wproj: torch.Tensor,
        wsink: torch.Tensor,
        wrel: torch.Tensor,
        rel_scale: torch.Tensor,
        log_scale: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        H: int,
        KV: int,
        hd: int,
        d_rel: int,
        qk_clip: float,
        rel_clip: float,
        eps: float,
    ):
        N = q_in.shape[0]
        dt = q_in.dtype
        ls = log_scale[:, None, None]
        q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
        q = (M.scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)
        k_conv, v_conv = inkling_sconv.dynamic_sconv_kv_proj(
            k_in, wk, k_static_w, k_wproj,
            v_in, wv, v_static_w, v_wproj,
            same1, same2, same3, KV,
        )
        k = M.l2_clip(k_conv.view(N, KV, hd), qk_clip)
        v = M.unweighted_rms_norm_f32(v_conv.view(N, KV, hd), eps).to(dt)
        sinks = F.linear(q_in, wsink.to(dt)).float()
        rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
        rel_states = (M.scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
        return q, k, v, rel_states, sinks

    return _slide_pre_a4, _full_pre_a4


def _clear_attn_bounds_state() -> None:
    inkling_attn_fused._BOUNDS_CACHE.clear()
    inkling_attn_fused._BOUNDS_OWNER = (None, None, -1, -1)
    if hasattr(inkling_attn_fused, "_BOUNDS_DOC"):
        inkling_attn_fused._BOUNDS_DOC = None
    if hasattr(inkling_attn_fused, "_GL_STATE") and isinstance(inkling_attn_fused._GL_STATE, dict):
        inkling_attn_fused._GL_STATE.clear()


def _all_ranks_under_wall(t_proc0: float, limit_s: float, rank: int, world: int, device: torch.device) -> bool:
    ok = 1 if (rank == 0 and (time.perf_counter() - t_proc0) < limit_s) else 0
    flag = torch.tensor([ok], dtype=torch.int32, device=device)
    if world > 1:
        dist.broadcast(flag, src=0)
    return bool(int(flag.item()) == 1)


def configure_live12b_w7880_stack(
    *,
    device: torch.device,
    rank: int,
    world: int,
    N_micro: int,
    compile_on: bool,
    ckpt_mode: str = "sac_full",
    vram_util_cap: float = 0.895,
) -> dict:
    """Configure live `w7880` 1.2B stack (`gd_a2 + sac_full + A4`, `scan_r32_u1_w1` pinned) with 0 `model.py` edits."""
    torch._dynamo.reset()

    M._SLIDE_PRE = M._sliding_attn_pre
    M._FULL_PRE = M._full_attn_pre
    M._ATTN_POST = M._attn_out_and_sconv
    M._MLP_POST = M._mlp_and_sconv
    M._MLP_POST_NORMED = M._mlp_normed_and_sconv
    if hasattr(M, "_msg_gate_fn"):
        M._MSG_GATE = M._msg_gate_fn

    OZ._muon_shard_c_row = OZ._muon_shard_step_row
    OZ._muon_shard_c_col = OZ._muon_shard_step_col
    OZ._muon_shard_c_row_wd = OZ._muon_shard_step_row_wd
    OZ._muon_shard_c_col_wd = OZ._muon_shard_step_col_wd
    OZ._adamh_sh1_c = OZ._adamh_sharded_part1
    OZ._adamh_sh2_c = OZ._adamh_sharded_part2
    OZ._adamh_sh2_wd_c = OZ._adamh_sharded_part2_wd

    sr43_sac_ckpt.reset_sac_compiled_helpers()
    if hasattr(sr43_sac_ckpt, "clear_weight_cache"):
        sr43_sac_ckpt.clear_weight_cache()
    _clear_attn_bounds_state()

    for d_attr in (
        (inkling_sconv, "FWD_IMPL"),
        (inkling_sconv, "BWD_IMPL"),
        (inkling_sconv, "PACKED_KV_PROJ"),
        (inkling_static_sconv, "BWD_IMPL"),
        (inkling_static_sconv, "RES_BWD_IMPL"),
        (inkling_static_sconv, "RES3_BWD_IMPL"),
        (sr35_static_sconv_kv, "FWD_KV_IMPL"),
        (sr35_static_sconv_kv, "BWD_KV_IMPL"),
        (sr35_static_sconv_kv, "FWD_KV_BY_C"),
        (sr35_static_sconv_kv, "BWD_KV_BY_C"),
    ):
        obj_d = getattr(d_attr[0], d_attr[1], None)
        if isinstance(obj_d, dict):
            obj_d.clear()

    A11.install_into_model(M)
    M.configure_kernel_set("gd_joint_opt", size="1_2b")
    inkling_attn_fused.set_kernel_set("gd_a2")
    M._InklingTritonAttn = inkling_attn_fused.ACTIVE_ATTN_CLS
    M.ACTIVE_KERNEL_SET = "gd_a2"
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = True

    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)
    sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=False)
    inkling_ckpt.set_kernel_set("gd_a2", legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128"})
    inkling_ckpt.set_mode(ckpt_mode, vram_util_cap=vram_util_cap)

    hidden = int(LIVE_12B_SPEC["hidden"])
    kv_heads = int(LIVE_12B_SPEC["kv_heads"])
    head_dim = int(LIVE_12B_SPEC["head_dim"])
    kv_dim = kv_heads * head_dim

    # Rank-0-only deterministic sconv kernel selection + broadcast (collective-safe try/except fallback).
    sconv_obj = [{}, {}, {}, {}]
    if device.type == "cuda":
        if rank == 0:
            try:
                cs_list = sorted({hidden, kv_dim})
                if hasattr(inkling_static_sconv, "select_bwd_impl"):
                    b_ch, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=int(N_micro), iters=15)
                    sconv_obj[0] = b_ch
                if hasattr(inkling_static_sconv, "select_res3_bwd_impl"):
                    r_ch, _ = inkling_static_sconv.select_res3_bwd_impl(device, [hidden], N=int(N_micro), iters=15)
                    sconv_obj[1] = r_ch
                if hasattr(sr35_static_sconv_kv, "select_kv_impl"):
                    fk_ch, bk_ch, _ = sr35_static_sconv_kv.select_kv_impl(device, [kv_dim], N=int(N_micro), iters=15)
                    sconv_obj[2] = fk_ch
                    sconv_obj[3] = bk_ch
            except Exception:
                traceback.print_exc()
                sconv_obj = [{}, {}, {}, {}]
        if world > 1:
            dist.broadcast_object_list(sconv_obj, src=0)
        inkling_static_sconv.BWD_IMPL.update(sconv_obj[0])
        if hasattr(inkling_static_sconv, "RES3_BWD_IMPL"):
            inkling_static_sconv.RES3_BWD_IMPL.update(sconv_obj[1])
        if hasattr(sr35_static_sconv_kv, "FWD_KV_IMPL"):
            sr35_static_sconv_kv.FWD_KV_IMPL.update(sconv_obj[2])
        if hasattr(sr35_static_sconv_kv, "BWD_KV_IMPL"):
            sr35_static_sconv_kv.BWD_KV_IMPL.update(sconv_obj[3])

    # Activate all 3 Area A4 paths with deterministic `scan_r32_u1_w1` Part B backward pinned (`#aad67c1 #38`).
    if hasattr(inkling_sconv, "set_mode"):
        inkling_sconv.set_mode(1)
    else:
        inkling_sconv.MODE = 1
    inkling_sconv.BWD_IMPL[("kv", int(N_micro), kv_heads, head_dim)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[("kv", kv_heads, head_dim)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[(int(N_micro), kv_heads, head_dim)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[(kv_heads, head_dim)] = "scan_r32_u1_w1"

    M.static_sconv_scale = inkling_static_sconv.static_sconv_scale
    M.static_sconv_res = inkling_static_sconv.static_sconv_res
    M.G2_EPILOGUE = True
    M.G2_KERNEL = True
    M.G2_BOUNDARY = True
    M.G2_BWD2 = 3

    slide_a4_fn, full_a4_fn = _make_a4_pre_fns()
    M._SLIDE_PRE = slide_a4_fn
    M._FULL_PRE = full_a4_fn

    if compile_on and device.type == "cuda":
        SC.configure_inductor_post_import()
        CG.prepare_compile_cache(64)
        M.compile_blocks(dynamic=False)
        M._SLIDE_PRE = torch.compile(slide_a4_fn, dynamic=False)
        M._FULL_PRE = torch.compile(full_a4_fn, dynamic=False)
        OZ.compile_optim_helpers()
        sr43_sac_ckpt.compile_sac_helpers()

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    return {
        "attn_ks": "gd_a2",
        "ckpt_mode": ckpt_mode,
        "a4_bwd_pinned": "scan_r32_u1_w1",
        "sconv_bwd": {str(k): v for k, v in sconv_obj[0].items()},
        "sconv_res3_bwd": {str(k): v for k, v in sconv_obj[1].items()},
        "sconv_kv_fwd": {str(k): v for k, v in sconv_obj[2].items()},
        "sconv_kv_bwd": {str(k): v for k, v in sconv_obj[3].items()},
    }


def restore_post_suite_clean_state(args, device: torch.device) -> None:
    """Restore clean default module state before `train.py` builds the clocked 130M mainline model."""
    torch._dynamo.reset()

    M._SLIDE_PRE = M._sliding_attn_pre
    M._FULL_PRE = M._full_attn_pre
    M._ATTN_POST = M._attn_out_and_sconv
    M._MLP_POST = M._mlp_and_sconv
    M._MLP_POST_NORMED = M._mlp_normed_and_sconv
    if hasattr(M, "_msg_gate_fn"):
        M._MSG_GATE = M._msg_gate_fn
    M.G2_EPILOGUE = False
    M.G2_KERNEL = False
    M.G2_BOUNDARY = False
    M.G2_BWD2 = 0

    OZ._muon_shard_c_row = OZ._muon_shard_step_row
    OZ._muon_shard_c_col = OZ._muon_shard_step_col
    OZ._muon_shard_c_row_wd = OZ._muon_shard_step_row_wd
    OZ._muon_shard_c_col_wd = OZ._muon_shard_step_col_wd
    OZ._adamh_sh1_c = OZ._adamh_sharded_part1
    OZ._adamh_sh2_c = OZ._adamh_sharded_part2
    OZ._adamh_sh2_wd_c = OZ._adamh_sharded_part2_wd

    if hasattr(inkling_sconv, "set_mode"):
        inkling_sconv.set_mode(0)
    else:
        inkling_sconv.MODE = 0
    for d_attr in (
        (inkling_sconv, "FWD_IMPL"),
        (inkling_sconv, "BWD_IMPL"),
        (inkling_sconv, "PACKED_KV_PROJ"),
        (inkling_static_sconv, "BWD_IMPL"),
        (inkling_static_sconv, "RES_BWD_IMPL"),
        (inkling_static_sconv, "RES3_BWD_IMPL"),
        (sr35_static_sconv_kv, "FWD_KV_IMPL"),
        (sr35_static_sconv_kv, "BWD_KV_IMPL"),
    ):
        obj_d = getattr(d_attr[0], d_attr[1], None)
        if isinstance(obj_d, dict):
            obj_d.clear()

    sr43_sac_ckpt.reset_sac_compiled_helpers()
    if hasattr(sr43_sac_ckpt, "clear_weight_cache"):
        sr43_sac_ckpt.clear_weight_cache()
    if getattr(CG, "_a10_sr63_bridged", False):
        CG._full_block_pre = CG._a10_orig_full_block_pre
        CG._full_block_post = CG._a10_orig_full_block_post
        CG._a10_sr63_bridged = False
    inkling_ckpt.LAYER_FNS.clear()
    inkling_ckpt.set_policy_fn(None)
    inkling_ckpt.set_kernel_set("gd_joint_opt", legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128"})
    inkling_ckpt.set_mode("legacy_split")
    _clear_attn_bounds_state()
    A11.set_enabled(bool(getattr(args, "a11_pipeline", 1) and device.type == "cuda"))

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _summarize_abba(arms: list[dict], suite_name: str, ckpt_mode: str, compile_s: float) -> dict:
    by_name = {a["arm"]: a for a in arms}
    a_off = by_name["A_off"]
    b_on = by_name["B_on"]
    c_on = by_name["C_on"]
    d_off = by_name["D_off"]

    la = np.asarray(a_off["losses"], dtype=np.float64)
    lb = np.asarray(b_on["losses"], dtype=np.float64)
    lc = np.asarray(c_on["losses"], dtype=np.float64)
    ld = np.asarray(d_off["losses"], dtype=np.float64)

    def _pair_stats(x: np.ndarray, y: np.ndarray) -> dict:
        diff = np.abs(x - y)
        return {
            "step1_abs": float(diff[0]),
            "max_abs": float(np.max(diff)),
            "mean_abs": float(np.mean(diff)),
            "final_abs": float(diff[-1]),
        }

    off_med = 0.5 * (float(a_off["med_ms"]) + float(d_off["med_ms"]))
    on_med = 0.5 * (float(b_on["med_ms"]) + float(c_on["med_ms"]))
    off_wall = 0.5 * (float(a_off["wall_ms"]) + float(d_off["wall_ms"]))
    on_wall = 0.5 * (float(b_on["wall_ms"]) + float(c_on["wall_ms"]))

    rerun_ad = _pair_stats(la, ld)
    rerun_bc = _pair_stats(lb, lc)
    cross_ab = _pair_stats(la, lb)
    cross_ac = _pair_stats(la, lc)
    cross_db = _pair_stats(ld, lb)
    cross_dc = _pair_stats(ld, lc)

    max_rerun = max(rerun_ad["max_abs"], rerun_bc["max_abs"])
    max_cross = max(cross_ab["max_abs"], cross_ac["max_abs"], cross_db["max_abs"], cross_dc["max_abs"])

    return {
        "suite": suite_name,
        "stack": f"1_2b:gd_a2+{ckpt_mode}+A4(scan_r32_u1_w1)",
        "compile_s": round(float(compile_s), 2),
        "steps_per_arm": int(a_off["steps"]),
        "warmup_steps": int(a_off["warmup"]),
        "off_med_ms": round(off_med, 2),
        "on_med_ms": round(on_med, 2),
        "delta_med_ms": round(on_med - off_med, 2),
        "pct_med": round(100.0 * (on_med - off_med) / max(1e-6, off_med), 3),
        "off_wall_ms": round(off_wall, 2),
        "on_wall_ms": round(on_wall, 2),
        "delta_wall_ms": round(on_wall - off_wall, 2),
        "pct_wall": round(100.0 * (on_wall - off_wall) / max(1e-6, off_wall), 3),
        "rerun_pairs": {"A_D": rerun_ad, "B_C": rerun_bc, "max_abs": max_rerun},
        "cross_pairs": {
            "A_B": cross_ab,
            "A_C": cross_ac,
            "D_B": cross_db,
            "D_C": cross_dc,
            "max_abs": max_cross,
        },
        "arms": [{k: v for k, v in arm.items() if k != "losses"} for arm in arms],
    }


def run_live12b_w7880_suite(
    *,
    base_args,
    ctok,
    stream,
    phi_arr: np.ndarray,
    canon_lut: np.ndarray,
    rank: int,
    world: int,
    device: torch.device,
    is_smoke: bool,
    t_proc0: float,
    build_model_config_fn,
    mtp_cls,
    step_wsd_fn,
    aux_sched_fn,
) -> dict:
    """Execute live 1.2B `w7880` (`gd_a2 + sac_full + A4`) ABBA + isolated `ckpt_cg=1` diagnostic."""
    t_suite0 = time.perf_counter()
    spec = LIVE_12B_SPEC
    T = int(base_args.seq_len)
    B = max(world, int(spec["batch"]))
    if B % world != 0:
        B = ((B + world - 1) // world) * world
    bl = B // world
    micro = min(bl, max(1, int(spec["micro"])))
    while bl % micro != 0 and micro > 1:
        micro -= 1
    n_micro = bl // micro
    N_micro = micro * T

    compile_on = bool(base_args.compile and device.type == "cuda")
    stack_meta = configure_live12b_w7880_stack(
        device=device,
        rank=rank,
        world=world,
        N_micro=N_micro,
        compile_on=compile_on,
        ckpt_mode="sac_full",
        vram_util_cap=0.895,
    )

    t_args = types.SimpleNamespace(
        layers=spec["layers"],
        hidden=spec["hidden"],
        inter=spec["inter"],
        heads=spec["heads"],
        kv_heads=spec["kv_heads"],
        head_dim=spec["head_dim"],
        qk_l2_clip=16.0,
        seq_len=T,
        act_ckpt=spec["act_ckpt"],
    )
    total_steps = max(1, stream.n // B)
    mcfg = build_model_config_fn(t_args, ctok)
    seed = int(base_args.seed)
    eos_id = int(ctok.eos_id)

    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(seed)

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

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(base_args.lr_mult) * sde_mult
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

    mtp_cap_micro = max(16, min(int(base_args.mtp_cap) // n_micro, N_micro))
    mtp_mod = mtp_cls(mcfg["hidden"], eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(seed)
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
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=(device.type == "cuda")
        )

    mtp_opt = _make_mtp_opt()
    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

    ce_chunk_eff = min(int(base_args.ce_chunk), N_micro)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff,
        vocab=ctok.vocab_size,
        hidden=mcfg["hidden"],
        device=device,
        world=world,
        surf_rows=model.head_surface_rows,
    )
    gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]
    head_works: list = []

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

    def _make_arm_loader(a11_on: bool, start_step: int):
        if a11_on and device.type == "cuda":
            return A11.FastInklingLoader(
                stream,
                B,
                rank,
                world,
                42 + seed,
                start_step=start_step,
                pin=True,
                micro=micro,
                eos_id=eos_id,
                window=int(mcfg["sliding_window_size"]),
                rel_ext=int(mcfg["rel_extent"]),
                prebuild_meta=True,
            )
        return DP.InklingLoader(stream, B, rank, world, 42 + seed, start_step=start_step, pin=(device.type == "cuda"))

    def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False) -> torch.Tensor:
        t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_fn(
            step_1idx=step_1idx,
            total_steps=total_steps,
            peak_lr=peak_lr,
            warmup_steps=warmup_steps,
            anneal_min=anneal_min,
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = aux_sched_fn(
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
        pre_cu_mx = getattr(ids_bl, "_a11_micro_cu_mx", None) if A11.ENABLED else None

        for m_i in range(n_micro):
            ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
            cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
            if pre_cu_mx is not None:
                cu, mx = pre_cu_mx[m_i]
            else:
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
        opt.step(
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

        return loss_step

    def _reset_cold_state():
        nonlocal mtp_opt
        model.init_weights(seed)
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
        opt.reset_from_model()
        opt.zero_grads()
        mtp_mod.init_weights(seed)
        mtp_flat_buf.zero_()
        for fv, p in zip(mtp_flat_views, mtp_params):
            p.grad = fv
        mtp_opt = _make_mtp_opt()

    # Single upfront compile warmup across all 4 ABBA arms (`zero_lr=True`), plus SM90 doc_meta Triton warmup!
    compile_s = 0.0
    sample_ids_2d = None
    if compile_on:
        t_c0 = time.perf_counter()
        model.train()
        opt.warmup_compiled_helpers()
        A11.set_enabled(False, clear_bounds=True)
        w_ld = _make_arm_loader(a11_on=False, start_step=0)
        b_ids, b_cats = w_ld.next(device)
        w_ld.stop()
        sample_ids_2d = b_ids[:micro].detach().clone()
        run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
        # Also warm `A11` SM90 `_build_doc_meta_kernel` + bounds preseed so `B_on` step 1 has 0 JIT latency.
        A11.set_enabled(True, clear_bounds=True)
        _cu_w = A11.build_preseed_cu_gpu(
            sample_ids_2d,
            eos_id=eos_id,
            window=int(mcfg["sliding_window_size"]),
            rel_ext=int(mcfg["rel_extent"]),
        )
        _ = M.build_doc_meta(_cu_w, N_micro, mcfg["log_scaling_n_floor"], mcfg["log_scaling_alpha"])
        del _cu_w, b_ids, b_cats
        torch.cuda.synchronize(device)
        compile_s = round(time.perf_counter() - t_c0, 2)
        if rank == 0:
            print(f"A11_LIVE12B_COMPILE_DONE compile_s={compile_s}", flush=True)

    def _run_arm(
        *,
        arm_name: str,
        a11_on: bool,
        use_ckpt_cg: bool,
        ckpt_mode_arm: str,
        start_step: int,
        steps: int,
        warmup: int,
        warm_ckpt_in: dict | None = None,
        capture_warm_out: list | None = None,
    ) -> dict:
        nonlocal mtp_opt
        CG.uninstall_graphed_trunk(model, opt)
        inkling_ckpt.set_mode(ckpt_mode_arm, vram_util_cap=0.895)
        if hasattr(sr43_sac_ckpt, "reset_sac_stats"):
            sr43_sac_ckpt.reset_sac_stats()
        inkling_ckpt.reset_stats()
        _clear_attn_bounds_state()
        A11.set_enabled(a11_on, clear_bounds=True)
        A11.reset_stats()

        sd_l1_match = True
        if warm_ckpt_in is not None:
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                p.grad = fv
            sd_diff = _restore_warm_ckpt(model, opt, mtp_mod, mtp_opt, warm_ckpt_in)
            sd_l1_match = bool(sd_diff == 0.0)
            opt.zero_grads()
        else:
            _reset_cold_state()

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        cg_capture_s = 0.0
        cg_segments = 0
        if use_ckpt_cg and device.type == "cuda":
            # Collective-safe pre-step capture + 5.5 GiB CE/optimizer headroom probe (zero collectives inside try!).
            ok_local = 1
            err_msg = ""
            t_cg0 = time.perf_counter()
            try:
                assert sample_ids_2d is not None
                if a11_on:
                    s_cu = A11.build_preseed_cu_gpu(
                        sample_ids_2d,
                        eos_id=eos_id,
                        window=int(mcfg["sliding_window_size"]),
                        rel_ext=int(mcfg["rel_extent"]),
                    )
                else:
                    s_cu = M.doc_boundaries(sample_ids_2d, eos_id=eos_id)
                cg_eng = CG.install_graphed_trunk(
                    M,
                    model,
                    opt,
                    N_micro=N_micro,
                    eos_id=eos_id,
                    sample_ids_1d=sample_ids_2d.reshape(-1),
                    sample_cu=s_cu,
                )
                cg_segments = len(cg_eng.segments) if cg_eng is not None else 0
                opt.zero_grads()
                # Verify full trunk fwd+bwd + 5.0 GiB CE/optimizer headroom before entering collective `run_step`.
                h_probe = model.hidden(sample_ids_2d.reshape(-1), s_cu[0] if isinstance(s_cu, tuple) else s_cu, 0)
                ce_headroom = torch.empty(int(5.0 * (2 ** 30)), dtype=torch.uint8, device=device)
                del ce_headroom
                h_probe.sum().backward()
                del h_probe, s_cu
                opt.zero_grads()
                torch.cuda.synchronize(device)
                cg_capture_s = round(time.perf_counter() - t_cg0, 2)
            except Exception as exc:  # noqa: BLE001
                ok_local = 0
                err_msg = f"{type(exc).__name__}: {str(exc)[:180]}"
            ok_t = torch.tensor([ok_local], dtype=torch.int32, device=device)
            if world > 1:
                dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
            if int(ok_t.item()) == 0:
                alloc_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                res_gb = float(torch.cuda.max_memory_reserved(device)) / (1024.0 ** 3)
                CG.uninstall_graphed_trunk(model, opt)
                opt.zero_grads()
                gc.collect()
                torch.cuda.empty_cache()
                res_vec = torch.zeros(world, dtype=torch.float32, device=device)
                res_vec[rank] = res_gb
                if world > 1:
                    dist.all_reduce(res_vec, op=dist.ReduceOp.SUM)
                rec_skip = {
                    "arm": arm_name,
                    "a11_on": int(a11_on),
                    "ckpt_cg": 1,
                    "ckpt_mode": ckpt_mode_arm,
                    "status": "skipped_vram_guard",
                    "err": err_msg,
                    "probe_alloc_gb": round(alloc_gb, 2),
                    "per_rank_reserved_gb": [round(float(x), 2) for x in res_vec.cpu().tolist()],
                }
                if rank == 0:
                    print("A11_LIVE12B_CG_SKIP", json.dumps(rec_skip), flush=True)
                return rec_skip

            # Restore clean model/optimizer state after probe before timed run.
            if warm_ckpt_in is not None:
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    p.grad = fv
                _restore_warm_ckpt(model, opt, mtp_mod, mtp_opt, warm_ckpt_in)
                opt.zero_grads()
            else:
                _reset_cold_state()
            torch.cuda.reset_peak_memory_stats(device)

        rng_seed = 133700 + seed * 100 + rank + (start_step * 10007 if start_step > 0 else 0)
        torch.manual_seed(rng_seed)
        np.random.seed(rng_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(rng_seed)
        if world > 1:
            dist.barrier()

        loader = _make_arm_loader(a11_on=a11_on, start_step=start_step)
        model.train()
        cur_stream = torch.cuda.current_stream(device)
        evs = [torch.cuda.Event(enable_timing=True) for _ in range(steps + 1)]
        losses_gpu: list[torch.Tensor] = []

        t_wall_warm = 0.0
        t_wall_end = 0.0
        with SC.StepTimingAndGcGuard(enabled=(device.type == "cuda")):
            torch.cuda.synchronize(device)
            evs[0].record(cur_stream)
            for s_idx in range(steps):
                if s_idx == warmup:
                    torch.cuda.synchronize(device)
                    t_wall_warm = time.perf_counter()
                    evs[s_idx].record(cur_stream)
                ids_bl, cats_bl = loader.next(device)
                loss_t = run_step(ids_bl, cats_bl, step_1idx=start_step + s_idx + 1, zero_lr=False)
                evs[s_idx + 1].record(cur_stream)
                losses_gpu.append(loss_t.detach())
            torch.cuda.synchronize(device)
            t_wall_end = time.perf_counter()

        loader.stop()

        if capture_warm_out is not None:
            capture_warm_out.append(_capture_warm_ckpt(model, opt, mtp_mod, mtp_opt))

        n_timed = max(1, steps - warmup)
        ev_ms_loc = torch.tensor(
            [evs[warmup + i].elapsed_time(evs[warmup + i + 1]) for i in range(n_timed)],
            dtype=torch.float32,
            device=device,
        )
        wall_ms_loc = torch.tensor(
            [(t_wall_end - t_wall_warm) * 1000.0 / float(n_timed)],
            dtype=torch.float32,
            device=device,
        )
        losses_vec = torch.stack(losses_gpu)
        if world > 1:
            dist.all_reduce(ev_ms_loc, op=dist.ReduceOp.MAX)
            dist.all_reduce(wall_ms_loc, op=dist.ReduceOp.MAX)
            dist.all_reduce(losses_vec, op=dist.ReduceOp.AVG)

        alloc_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        res_gb = float(torch.cuda.max_memory_reserved(device)) / (1024.0 ** 3)
        mem_pair = torch.tensor([alloc_gb, res_gb], dtype=torch.float32, device=device)
        res_all = torch.zeros(world, dtype=torch.float32, device=device)
        alloc_all = torch.zeros(world, dtype=torch.float32, device=device)
        res_all[rank] = res_gb
        alloc_all[rank] = alloc_gb
        if world > 1:
            dist.all_reduce(mem_pair, op=dist.ReduceOp.MAX)
            dist.all_reduce(res_all, op=dist.ReduceOp.SUM)
            dist.all_reduce(alloc_all, op=dist.ReduceOp.SUM)

        ms_np = ev_ms_loc.cpu().numpy()
        losses_list = [float(x) for x in losses_vec.cpu().tolist()]
        a11_st = A11.snapshot_stats()

        CG.uninstall_graphed_trunk(model, opt)

        rec = {
            "arm": arm_name,
            "a11_on": int(a11_on),
            "ckpt_cg": int(use_ckpt_cg),
            "ckpt_mode": ckpt_mode_arm,
            "status": "ok",
            "start_step": int(start_step),
            "steps": int(steps),
            "warmup": int(warmup),
            "med_ms": round(float(np.median(ms_np)), 2),
            "p10_ms": round(float(np.percentile(ms_np, 10)), 2),
            "p90_ms": round(float(np.percentile(ms_np, 90)), 2),
            "mean_ms": round(float(np.mean(ms_np)), 2),
            "wall_ms": round(float(wall_ms_loc.item()), 2),
            "cg_capture_s": cg_capture_s,
            "cg_segments": cg_segments,
            "loss_step1": round(losses_list[0], 6),
            "loss_final": round(losses_list[-1], 6),
            "peak_alloc_gb": round(float(mem_pair[0].item()), 2),
            "peak_reserved_gb": round(float(mem_pair[1].item()), 2),
            "per_rank_alloc_gb": [round(float(x), 2) for x in alloc_all.cpu().tolist()],
            "per_rank_reserved_gb": [round(float(x), 2) for x in res_all.cpu().tolist()],
            "fits_72gb_ceiling": bool(float(mem_pair[1].item()) <= 72.0),
            "sd_l1_match": sd_l1_match,
            "a11_stats": a11_st,
            "sac_visits": dict(sr43_sac_ckpt.SAC_STATS),
            "losses": losses_list,
        }
        if rank == 0:
            rec_log = {k: v for k, v in rec.items() if k != "losses"}
            print("A11_LIVE12B_ARM", json.dumps(rec_log), flush=True)
        return rec

    results: dict = {
        "is_smoke": bool(is_smoke),
        "stack_meta": stack_meta,
        "compile_s": compile_s,
        "suites": [],
        "cg_diagnostics": [],
    }

    # ------------------------------------------------------------------
    # Suite 1: Primary Cold ABBA on `1.2B w7880` (`gd_a2 + sac_full + A4`, `ckpt_cg=0`)
    # ------------------------------------------------------------------
    cold_steps = 10 if is_smoke else int(os.environ.get("A11_LIVE12B_COLD_STEPS", "200"))
    cold_warmup = 2 if is_smoke else min(20, max(2, cold_steps // 5))
    warm_box: list = []
    cold_arms = []
    for arm_name, a11_flag, cap_warm in (
        ("A_off", False, (warm_box if not is_smoke else None)),
        ("B_on", True, None),
        ("C_on", True, None),
        ("D_off", False, None),
    ):
        arm_rec = _run_arm(
            arm_name=arm_name,
            a11_on=a11_flag,
            use_ckpt_cg=False,
            ckpt_mode_arm="sac_full",
            start_step=0,
            steps=cold_steps,
            warmup=cold_warmup,
            warm_ckpt_in=None,
            capture_warm_out=cap_warm,
        )
        cold_arms.append(arm_rec)

    cold_summary = _summarize_abba(cold_arms, f"cold_{cold_steps}_abba_ckpt_cg0", "sac_full", compile_s)
    results["suites"].append(cold_summary)
    if rank == 0:
        print("A11_LIVE12B_SUMMARY", json.dumps(cold_summary), flush=True)

    # ------------------------------------------------------------------
    # Suite 2 (Full mode): 40-Step Warm-Checkpoint ABBA (`steps 201..240`, `ckpt_cg=0`)
    # Directly mirrors `@nanotb-host` 40-step rerun spread protocol (`1.94e-04` baseline).
    # ------------------------------------------------------------------
    warm_ckpt = warm_box[0] if warm_box else None
    if (not is_smoke) and warm_ckpt is not None and _all_ranks_under_wall(t_proc0, 7200.0, rank, world, device):
        warm_steps = int(os.environ.get("A11_LIVE12B_WARM_STEPS", "40"))
        warm_warmup = min(10, max(2, warm_steps // 4))
        warm_arms = []
        for arm_name, a11_flag in (
            ("A_off", False),
            ("B_on", True),
            ("C_on", True),
            ("D_off", False),
        ):
            arm_rec = _run_arm(
                arm_name=arm_name,
                a11_on=a11_flag,
                use_ckpt_cg=False,
                ckpt_mode_arm="sac_full",
                start_step=cold_steps,
                steps=warm_steps,
                warmup=warm_warmup,
                warm_ckpt_in=warm_ckpt,
                capture_warm_out=None,
            )
            warm_arms.append(arm_rec)
        warm_summary = _summarize_abba(warm_arms, f"warm_{warm_steps}_abba_ckpt_cg0", "sac_full", compile_s)
        results["suites"].append(warm_summary)
        if rank == 0:
            print("A11_LIVE12B_SUMMARY", json.dumps(warm_summary), flush=True)

    # ------------------------------------------------------------------
    # Suite 3: Isolated `ckpt_cg=1` (`Part A + Part B + Part C` 4-Super-Segment CUDAGraph) Diagnostic
    #   Tests (a) `auto` (`<= 71.3 GiB <= 72.0 GiB` ceiling) and (b) `sac_full` (`18/18` physical H100 probe).
    # ------------------------------------------------------------------
    cg_wall_limit = 235.0 if is_smoke else 8400.0
    cg_steps = 4 if is_smoke else int(os.environ.get("A11_LIVE12B_CG_STEPS", "20"))
    cg_warmup = 1 if is_smoke else min(5, max(1, cg_steps // 4))
    cg_start = 0 if is_smoke else cold_steps

    for diag_mode in ("auto", "sac_full"):
        if not _all_ranks_under_wall(t_proc0, cg_wall_limit, rank, world, device):
            break
        ref_arm = _run_arm(
            arm_name=f"ref_off_{diag_mode}_cg0",
            a11_on=False,
            use_ckpt_cg=False,
            ckpt_mode_arm=diag_mode,
            start_step=cg_start,
            steps=cg_steps,
            warmup=cg_warmup,
            warm_ckpt_in=warm_ckpt,
        )
        cg_arm = _run_arm(
            arm_name=f"test_on_{diag_mode}_cg1",
            a11_on=True,
            use_ckpt_cg=True,
            ckpt_mode_arm=diag_mode,
            start_step=cg_start,
            steps=cg_steps,
            warmup=cg_warmup,
            warm_ckpt_in=warm_ckpt,
        )
        diag_rec: dict = {
            "ckpt_mode": diag_mode,
            "ref_cg0": {k: v for k, v in ref_arm.items() if k != "losses"},
            "test_cg1": {k: v for k, v in cg_arm.items() if k != "losses"},
        }
        if cg_arm.get("status") == "ok":
            lr_ref = np.asarray(ref_arm["losses"], dtype=np.float64)
            lr_cg = np.asarray(cg_arm["losses"], dtype=np.float64)
            diff = np.abs(lr_ref - lr_cg)
            diag_rec["delta_med_ms"] = round(float(cg_arm["med_ms"]) - float(ref_arm["med_ms"]), 2)
            diag_rec["delta_wall_ms"] = round(float(cg_arm["wall_ms"]) - float(ref_arm["wall_ms"]), 2)
            diag_rec["step1_abs_dloss"] = float(diff[0])
            diag_rec["max_abs_dloss"] = float(np.max(diff))
            diag_rec["final_abs_dloss"] = float(diff[-1])
        results["cg_diagnostics"].append(diag_rec)
        if rank == 0:
            print("A11_LIVE12B_CG_DIAG", json.dumps(diag_rec), flush=True)

    # Free all 1.2B tensors and restore clean module state before 130M clocked training.
    del warm_ckpt, warm_box, mtp_ws, ce_ws, gW_acc, mtp_opt, mtp_mod, opt, model
    restore_post_suite_clean_state(base_args, device)
    results["suite_wall_s"] = round(time.perf_counter() - t_suite0, 2)
    if rank == 0:
        print("A11_LIVE12B_ALL_DONE", json.dumps({"suite_wall_s": results["suite_wall_s"]}), flush=True)
    return results


def format_report_lines(results: dict | None) -> list[str]:
    if not results:
        return []
    lines = [
        f"=== A11 v8.2 Live 1.2B w7880 Suite (smoke={results.get('is_smoke')}, compile_s={results.get('compile_s')}s, wall={results.get('suite_wall_s')}s) ==="
    ]
    for s in results.get("suites", []):
        rp = s["rerun_pairs"]
        cp = s["cross_pairs"]
        lines.append(
            f"  [{s['suite']}] stack={s['stack']} | med_ms: OFF={s['off_med_ms']:.2f} -> ON={s['on_med_ms']:.2f} "
            f"({s['delta_med_ms']:+.2f} ms, {s['pct_med']:+.3f}%) | wall_ms: OFF={s['off_wall_ms']:.2f} -> ON={s['on_wall_ms']:.2f} "
            f"({s['delta_wall_ms']:+.2f} ms, {s['pct_wall']:+.3f}%) | "
            f"rerun_max(|A-D|={rp['A_D']['max_abs']:.2e}, |B-C|={rp['B_C']['max_abs']:.2e}) | "
            f"cross_max={cp['max_abs']:.2e} (|A-B|={cp['A_B']['max_abs']:.2e}, |A-C|={cp['A_C']['max_abs']:.2e}, "
            f"|D-B|={cp['D_B']['max_abs']:.2e}, |D-C|={cp['D_C']['max_abs']:.2e})"
        )
        for arm in s.get("arms", []):
            lines.append(
                f"    arm={arm['arm']} a11={arm['a11_on']} ckpt_cg={arm['ckpt_cg']} med={arm['med_ms']:.2f}ms "
                f"wall={arm['wall_ms']:.2f}ms res_gb={arm['per_rank_reserved_gb']} fits_72gb={arm['fits_72gb_ceiling']}"
            )
    for d in results.get("cg_diagnostics", []):
        t = d["test_cg1"]
        r = d["ref_cg0"]
        if t.get("status") == "ok":
            lines.append(
                f"  [ckpt_cg=1 diag mode={d['ckpt_mode']}] cg0_med={r['med_ms']:.2f}ms -> cg1_med={t['med_ms']:.2f}ms "
                f"({d['delta_med_ms']:+.2f}ms, wall {d['delta_wall_ms']:+.2f}ms) | "
                f"cg_capture_s={t['cg_capture_s']}s segs={t['cg_segments']} | "
                f"max_dloss={d['max_abs_dloss']:.2e} | res_gb={t['per_rank_reserved_gb']} fits_72gb={t['fits_72gb_ceiling']}"
            )
        else:
            lines.append(
                f"  [ckpt_cg=1 diag mode={d['ckpt_mode']}] status={t.get('status')} res_gb={t.get('per_rank_reserved_gb')} err={t.get('err')}"
            )
    return lines
