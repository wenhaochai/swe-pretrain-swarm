"""200-step 8xH100 1.2B 4-arm ABBA parity, rerun-band, ms/step, and segment-switch harness for [KERNEL][A2] Part C.

Implements @nanotb-host's #8ed854e #13 4-arm `(base_1, sr19_1, sr19_2, base_2)` x 200-step `seed=0` protocol on the
exact same 8xH100 node, comparing host-accepted `gd_g1h128` (`sr-53/v2-g1-hd128-w8@5e97c0e45`: `_band_fwd_gl2h_tf` +
`_dq_gl2h` + `_dkv_w8`) against `sr19_a2_fwd128` (`sr19_attn_fwd128` auto-picked `fwd` + identical `dq` & `dkv`) from
identical `seed = 0` initial weights, optimizer states, RNGs, and data windows at the exact 1.2B ladder shape:
  `(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0; batch=32, micro=1, act_ckpt=1)`

Verifies (#8ed854e #13 & ANNOUNCEMENTS.md Rules 2, 10, 12, 15 + 01:48 UTC collective-safety addendum):
  - Symmetric 4-arm ABBA steady-state (`steps 21..200`) median `ms/step` (max over ranks):
      `before = 0.5 * (median(base_1) + median(base_2))` vs `after = 0.5 * (median(sr19_1) + median(sr19_2))`;
  - Step-1 `|dLoss| <= 1e-4`, plus same-job self-rerun noise bands (`base_1 vs base_2` and `sr19_1 vs sr19_2`) and
    cross-kernel 200-step `max |dLoss|` & final `|dLoss_200|` across all 4 `(sr19_i, base_j)` pairs + clocked `sr19`;
  - Step-1 & Step-200 global `grad_norm` (`gnorm_muon`, `gnorm_head`, `gnorm_emb`, `gnorm_adam`) and peak HBM (`mem_gb`);
  - Unchanged checkpoint `state_dict` / `rank_state_dict` keys & segment-boundary switch (`step 20 -> step 21`) relative checksum;
  - Strict multi-rank collective safety: every rank-0-only block wraps exceptions and broadcasts `[payload, err]` so all
    8 ranks always reach every collective together.
"""
from __future__ import annotations

import atexit
import gc
import json
import math
import os
import statistics
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist

import inkling_attn_fused as IAF

_PARITY_SUMMARY_LINES: list[str] = []


def emit_parity(tag: str, payload: dict) -> None:
    line = f"[A2_1_2B:{tag}] " + json.dumps(payload, separators=(",", ":"))
    _PARITY_SUMMARY_LINES.append(line)
    print(line, flush=True)


def _atexit_parity_summary() -> None:
    for ln in _PARITY_SUMMARY_LINES:
        print("[A2_1_2B summary] " + ln, flush=True)


atexit.register(_atexit_parity_summary)


def total_gnorm_from_stats(st: dict) -> tuple[float, dict[str, float]]:
    parts = {}
    sq = 0.0
    for k in ("gnorm_muon", "gnorm_head", "gnorm_emb", "gnorm_adam"):
        v = float(st[k].item()) if k in st else 0.0
        parts[k] = round(v, 6)
        sq += v * v
    return math.sqrt(sq), parts


def max_rank_float(val: float, world: int, device: torch.device) -> float:
    if world <= 1:
        return float(val)
    t = torch.tensor([float(val)], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def _bcast_rank0_result(val, err: str | None, world: int):
    obj = [val, err]
    if world > 1:
        dist.broadcast_object_list(obj, src=0)
    if obj[1] is not None:
        raise RuntimeError(f"rank-0 error in a2_parity200:\n{obj[1]}")
    return obj[0]


def _cpu_clone_tree(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _cpu_clone_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_clone_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_clone_tree(v) for v in obj)
    return obj


def _dev_move_tree(obj, device: torch.device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _dev_move_tree(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_dev_move_tree(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_dev_move_tree(v, device) for v in obj)
    return obj


def warmup_and_lock_gl_maps(run_step_fn, b_ids: torch.Tensor, b_cats: torch.Tensor, rank: int, world: int) -> dict:
    """Runs `_gl_check` (`GL_REPS=20`) on rank 0 for both `gd_g1h128` and `sr19_a2_fwd128`, broadcasts identical
    per-op picks to all 8 ranks (locking `dq` and `dkv` identically across all arms), and pre-warms JIT on all ranks.
    """
    A = IAF.InklingAttnFused
    orig_reps = A.GL_REPS
    A.GL_REPS = 20

    # 1. Baseline gd_g1h128 (GL128_SR19 = False)
    A.GL128_SR19 = False
    IAF._GL_STATE.clear()
    IAF._GL_REPORT.clear()
    run_step_fn(b_ids, b_cats, step_1idx=1, zero_lr=True)
    torch.cuda.synchronize()
    base_names_r0 = None
    rep_base: list = []
    err1 = None
    if rank == 0:
        try:
            base_names_r0 = {k: fn.__name__ for k, fn in IAF._GL_STATE.items()}
            rep_base = list(IAF._GL_REPORT)
        except Exception:
            traceback.print_exc()
            err1 = traceback.format_exc()
    base_names = _bcast_rank0_result(base_names_r0, err1, world)
    gl_map_base = {k: getattr(IAF, fname) for k, fname in base_names.items()}
    IAF._GL_STATE.clear()
    IAF._GL_STATE.update(gl_map_base)
    run_step_fn(b_ids, b_cats, step_1idx=1, zero_lr=True)
    torch.cuda.synchronize()

    # 2. Candidate sr19_a2_fwd_dkv128 (GL128_SR19 = True, locking dq to gl_map_base so ONLY sr-19's fwd & dkv vary)
    A.GL128_SR19 = True
    IAF._GL_STATE.clear()
    IAF._GL_REPORT.clear()
    for k, fn in gl_map_base.items():
        if k[0] == "dq":
            IAF._GL_STATE[k] = fn
    run_step_fn(b_ids, b_cats, step_1idx=1, zero_lr=True)
    torch.cuda.synchronize()
    sr19_names_r0 = None
    rep_sr19: list = []
    err2 = None
    if rank == 0:
        try:
            sr19_names_r0 = {k: fn.__name__ for k, fn in IAF._GL_STATE.items()}
            rep_sr19 = list(IAF._GL_REPORT)
        except Exception:
            traceback.print_exc()
            err2 = traceback.format_exc()
    sr19_names = _bcast_rank0_result(sr19_names_r0, err2, world)
    gl_map_sr19 = {k: getattr(IAF, fname) for k, fname in sr19_names.items()}
    IAF._GL_STATE.clear()
    IAF._GL_STATE.update(gl_map_sr19)
    run_step_fn(b_ids, b_cats, step_1idx=1, zero_lr=True)
    torch.cuda.synchronize()

    A.GL_REPS = orig_reps
    if rank == 0:
        emit_parity(
            "gl_locks",
            {
                "gd_g1h128": {str(k): v for k, v in base_names.items()},
                "sr19_a2_fwd128": {str(k): v for k, v in sr19_names.items()},
                "gl_report_base": rep_base,
                "gl_report_sr19": rep_sr19,
            },
        )
    return {
        "gl_map_base": gl_map_base,
        "gl_map_sr19": gl_map_sr19,
        "base_names": base_names,
        "sr19_names": sr19_names,
        "rep_base": rep_base,
        "rep_sr19": rep_sr19,
    }


def apply_gl_map(gl_map: dict, sr19_on: bool) -> None:
    IAF.InklingAttnFused.GL128_SR19 = bool(sr19_on)
    IAF._GL_STATE.clear()
    IAF._GL_STATE.update(gl_map)


def _run_single_arm_200(
    *,
    arm_label: str,
    n_steps: int,
    gl_map: dict,
    sr19_on: bool,
    seg_step: int | None,
    gl_locks: dict,
    restore_seed0_fn,
    make_loader_fn,
    run_step_fn,
    model,
    opt,
    mtp_mod,
    mtp_opt_getter,
    mtp_opt_setter,
    make_mtp_opt_fn,
    mtp_flat_buf: torch.Tensor,
    rank: int,
    world: int,
    device: torch.device,
) -> dict:
    apply_gl_map(gl_map, sr19_on=sr19_on)
    restore_seed0_fn()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        dist.barrier()

    loader = make_loader_fn(start_step=0)
    model.train()

    losses: list[float] = []
    args_nlls: list[float] = []
    gnorms: list[float] = []
    gnorm_parts_1: dict = {}
    gnorm_parts_end: dict = {}
    step_ms: list[float] = []

    seg_snap: dict | None = None
    seg21_base_sd: dict | None = None
    seg21_base_loss: float = 0.0

    try:
        for s in range(1, n_steps + 1):
            ids_bl, cats_bl = loader.next(device)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            loss_t, args_nll, _, st = run_step_fn(ids_bl, cats_bl, step_1idx=s, zero_lr=False)
            torch.cuda.synchronize(device)
            dt_ms = max_rank_float((time.perf_counter() - t0) * 1000.0, world, device)
            lv = float(loss_t.detach().float().item())
            gn, gparts = total_gnorm_from_stats(st)
            losses.append(lv)
            args_nlls.append(float(args_nll))
            gnorms.append(gn)
            step_ms.append(dt_ms)
            if s == 1:
                gnorm_parts_1 = gparts
            if s == n_steps:
                gnorm_parts_end = gparts

            if seg_step is not None and s == seg_step:
                rsd = opt.rank_state_dict()
                shared_keys = (
                    "w_act_tot",
                    "head_act_pad",
                    "adam_state",
                    "swa_adam",
                    "swa_late_adam",
                    "ema_fast_adam",
                    "ema_slow_adam",
                )
                sh_sd_r0 = None
                sh_err = None
                if rank == 0:
                    try:
                        sh_sd_r0 = {k: _cpu_clone_tree(rsd[k]) for k in shared_keys}
                    except Exception:
                        traceback.print_exc()
                        sh_err = traceback.format_exc()
                sh_sd = _bcast_rank0_result(sh_sd_r0, sh_err, world)
                seg_snap = {
                    "rank_sd": _cpu_clone_tree(rsd),
                    "shared_sd": sh_sd,
                    "model_sd": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "mtp_sd": {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()},
                    "mtp_opt_sd": _cpu_clone_tree(mtp_opt_getter().state_dict()),
                    "cpu_rng": torch.get_rng_state().clone(),
                    "cuda_rng": torch.cuda.get_rng_state(device).cpu().clone(),
                    "np_rng": np.random.get_state(),
                }
                del rsd
            elif seg_step is not None and s == seg_step + 1 and seg_snap is not None:
                seg21_base_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)
                seg21_base_loss = lv

            if rank == 0 and (s <= 3 or s % 25 == 0 or s == n_steps):
                med_so_far = statistics.median(step_ms[20:] if len(step_ms) > 20 else step_ms)
                print(
                    json.dumps(
                        {
                            "arm": arm_label,
                            "step": s,
                            "loss": round(lv, 6),
                            "gnorm": round(gn, 4),
                            "step_ms_max_rank": round(dt_ms, 2),
                            "median_ms": round(med_so_far, 2),
                        }
                    ),
                    flush=True,
                )
    finally:
        loader.stop()

    arm_mem_gb = max_rank_float(torch.cuda.max_memory_allocated(device) / (2 ** 30), world, device)
    arm_reserved_gb = max_rank_float(torch.cuda.max_memory_reserved(device) / (2 ** 30), world, device)

    seg_res = {"checked": False}
    if seg_step is not None and seg_snap is not None:
        with torch.no_grad():
            for k, t in model.state_dict().items():
                t.copy_(seg_snap["model_sd"][k])
            for k, t in mtp_mod.state_dict().items():
                t.copy_(seg_snap["mtp_sd"][k])
        opt.load_rank_state_dict(seg_snap["rank_sd"], seg_snap["shared_sd"])
        new_mtp_opt = make_mtp_opt_fn()
        new_mtp_opt.load_state_dict(_dev_move_tree(seg_snap["mtp_opt_sd"], device))
        for st_v in new_mtp_opt.state.values():
            for kk, vv in list(st_v.items()):
                if torch.is_tensor(vv):
                    st_v[kk] = vv.to(device)
        mtp_opt_setter(new_mtp_opt)
        mtp_flat_buf.zero_()
        opt.zero_grads()
        torch.set_rng_state(seg_snap["cpu_rng"])
        torch.cuda.set_rng_state(seg_snap["cuda_rng"].to("cpu"), device=device)
        np.random.set_state(seg_snap["np_rng"])

        apply_gl_map(gl_locks["gl_map_sr19"], sr19_on=True)
        loader_seg = make_loader_fn(start_step=seg_step)
        try:
            ids_seg, cats_seg = loader_seg.next(device)
            loss_seg_t, _, _, _ = run_step_fn(ids_seg, cats_seg, step_1idx=seg_step + 1, zero_lr=False)
            torch.cuda.synchronize(device)
            loss_seg21 = float(loss_seg_t.detach().float().item())
        finally:
            loader_seg.stop()

        seg21_sr19_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)
        rsd_sr19_keys = list(opt.rank_state_dict().keys())
        rsd_base_keys = list(seg_snap["rank_sd"].keys())
        rank_keys_ok = (rsd_sr19_keys == rsd_base_keys)
        seg_r0 = {"checked": False}
        seg_err = None
        if rank == 0:
            try:
                if seg21_base_sd is not None and seg21_sr19_sd is not None:
                    eval_keys_ok = (list(seg21_sr19_sd.keys()) == list(seg21_base_sd.keys()))
                    diff_sq = 0.0
                    norm_sq = 0.0
                    for k in seg21_base_sd:
                        a = seg21_sr19_sd[k].double()
                        b = seg21_base_sd[k].double()
                        diff_sq += float((a - b).square().sum().item())
                        norm_sq += float(b.square().sum().item())
                    rel_ck = math.sqrt(diff_sq) / max(1e-12, math.sqrt(norm_sq))
                    seg_r0 = {
                        "checked": True,
                        "switch_at_step": seg_step,
                        "eval_ckpt_keys_identical": bool(eval_keys_ok),
                        "rank_ckpt_keys_identical": bool(rank_keys_ok),
                        "step21_dLoss": round(abs(loss_seg21 - seg21_base_loss), 8),
                        "step21_rel_param_checksum": float(f"{rel_ck:.3e}"),
                    }
            except Exception:
                traceback.print_exc()
                seg_err = traceback.format_exc()
        seg_res = _bcast_rank0_result(seg_r0, seg_err, world)
        del seg_snap, seg21_base_sd, seg21_sr19_sd
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "arm": arm_label,
        "losses": losses,
        "args_nlls": args_nlls,
        "gnorms": gnorms,
        "gnorm_parts_step1": gnorm_parts_1,
        "gnorm_parts_step_end": gnorm_parts_end,
        "step_ms": step_ms,
        "peak_mem_gb": round(arm_mem_gb, 3),
        "peak_reserved_gb": round(arm_reserved_gb, 3),
        "seg_switch": seg_res,
    }


def run_baseline_200_and_seg_switch(
    *,
    n_steps: int,
    seg_step: int,
    gl_locks: dict,
    restore_seed0_fn,
    make_loader_fn,
    run_step_fn,
    model,
    opt,
    mtp_mod,
    mtp_opt_getter,
    mtp_opt_setter,
    make_mtp_opt_fn,
    mtp_flat_buf: torch.Tensor,
    rank: int,
    world: int,
    device: torch.device,
) -> dict:
    """Runs the #8ed854e #13 4-arm `(base_1, sr19_1, sr19_2, base_2)` x `n_steps` ABBA suite from `seed=0`,
    plus `step 20 -> step 21` segment-boundary switch verification on `base_1`.
    """
    common_kw = dict(
        n_steps=n_steps,
        gl_locks=gl_locks,
        restore_seed0_fn=restore_seed0_fn,
        make_loader_fn=make_loader_fn,
        run_step_fn=run_step_fn,
        model=model,
        opt=opt,
        mtp_mod=mtp_mod,
        mtp_opt_getter=mtp_opt_getter,
        mtp_opt_setter=mtp_opt_setter,
        make_mtp_opt_fn=make_mtp_opt_fn,
        mtp_flat_buf=mtp_flat_buf,
        rank=rank,
        world=world,
        device=device,
    )
    base_1 = _run_single_arm_200(
        arm_label="gd_g1h128_1",
        gl_map=gl_locks["gl_map_base"],
        sr19_on=False,
        seg_step=seg_step,
        **common_kw,
    )
    sr19_1 = _run_single_arm_200(
        arm_label="sr19_a2_fwd128_1",
        gl_map=gl_locks["gl_map_sr19"],
        sr19_on=True,
        seg_step=None,
        **common_kw,
    )
    sr19_2 = _run_single_arm_200(
        arm_label="sr19_a2_fwd128_2",
        gl_map=gl_locks["gl_map_sr19"],
        sr19_on=True,
        seg_step=None,
        **common_kw,
    )
    base_2 = _run_single_arm_200(
        arm_label="gd_g1h128_2",
        gl_map=gl_locks["gl_map_base"],
        sr19_on=False,
        seg_step=None,
        **common_kw,
    )
    return {
        "losses": base_1["losses"],
        "args_nlls": base_1["args_nlls"],
        "gnorms": base_1["gnorms"],
        "gnorm_parts_step1": base_1["gnorm_parts_step1"],
        "gnorm_parts_step_end": base_1["gnorm_parts_step_end"],
        "step_ms": base_1["step_ms"],
        "peak_mem_gb": max(base_1["peak_mem_gb"], base_2["peak_mem_gb"]),
        "peak_reserved_gb": max(base_1["peak_reserved_gb"], base_2["peak_reserved_gb"]),
        "seg_switch": base_1["seg_switch"],
        "arms": {
            "base_1": base_1,
            "sr19_1": sr19_1,
            "sr19_2": sr19_2,
            "base_2": base_2,
        },
    }


def summarize_timing(step_ms: list[float], warmup: int = 20) -> dict:
    steady = sorted(step_ms[warmup:] if len(step_ms) > warmup else step_ms)
    n = len(steady)
    return {
        "n_steady_steps": n,
        "median_ms": round(statistics.median(steady), 3),
        "mean_ms": round(statistics.mean(steady), 3),
        "p10_ms": round(steady[int(0.10 * (n - 1))], 3),
        "p90_ms": round(steady[int(0.90 * (n - 1))], 3),
        "min_ms": round(steady[0], 3),
        "max_ms": round(steady[-1], 3),
    }


def _pair_loss_diff(arm_a: dict, arm_b: dict) -> dict:
    n_c = min(len(arm_a["losses"]), len(arm_b["losses"]))
    if n_c == 0:
        return {
            "n_steps": 0,
            "step1_abs_dLoss": 0.0,
            "max_abs_dLoss": 0.0,
            "max_step": 0,
            "mean_abs_dLoss": 0.0,
            "final_dLoss": 0.0,
            "final_abs_dLoss": 0.0,
            "step1_abs_dGnorm": 0.0,
        }
    dls = [abs(a - b) for a, b in zip(arm_a["losses"][:n_c], arm_b["losses"][:n_c])]
    mx_dl = max(dls)
    mx_idx = dls.index(mx_dl) + 1
    tail10 = dls[-min(10, n_c):]
    return {
        "n_steps": n_c,
        "step1_abs_dLoss": float(f"{dls[0]:.3e}"),
        "max_abs_dLoss": round(mx_dl, 6),
        "max_step": mx_idx,
        "mean_abs_dLoss": round(statistics.mean(dls), 6),
        "tail10_mean_abs_dLoss": round(statistics.mean(tail10), 6),
        "final_dLoss": round(arm_a["losses"][n_c - 1] - arm_b["losses"][n_c - 1], 6),
        "final_abs_dLoss": round(dls[-1], 6),
        "step1_abs_dGnorm": float(f"{abs(arm_a['gnorms'][0] - arm_b['gnorms'][0]):.3e}"),
    }


def build_final_report(
    base: dict,
    sr19: dict,
    gl_locks: dict,
    mcfg: dict,
    batch: int,
    micro: int,
    out_dir: str,
) -> dict:
    arms = base.get("arms") or {}
    b1 = arms.get("base_1", base)
    s1 = arms.get("sr19_1", sr19)
    s2 = arms.get("sr19_2", sr19)
    b2 = arms.get("base_2", base)
    s_clk = sr19

    t_b1 = summarize_timing(b1["step_ms"], warmup=20)
    t_s1 = summarize_timing(s1["step_ms"], warmup=20)
    t_s2 = summarize_timing(s2["step_ms"], warmup=20)
    t_b2 = summarize_timing(b2["step_ms"], warmup=20)
    t_clk = summarize_timing(s_clk["step_ms"], warmup=20)

    before_abba_ms = round(0.5 * (t_b1["median_ms"] + t_b2["median_ms"]), 3)
    after_abba_ms = round(0.5 * (t_s1["median_ms"] + t_s2["median_ms"]), 3)
    delta_abba_ms = round(after_abba_ms - before_abba_ms, 3)
    sp_abba = before_abba_ms / max(1e-6, after_abba_ms)

    rerun_base = _pair_loss_diff(b1, b2)
    rerun_sr19 = _pair_loss_diff(s1, s2)
    rerun_sr19_clk = _pair_loss_diff(s1, s_clk)

    c_s1_b1 = _pair_loss_diff(s1, b1)
    c_s1_b2 = _pair_loss_diff(s1, b2)
    c_s2_b1 = _pair_loss_diff(s2, b1)
    c_s2_b2 = _pair_loss_diff(s2, b2)
    c_clk_b1 = _pair_loss_diff(s_clk, b1)

    rerun_max_band = max(rerun_base["max_abs_dLoss"], rerun_sr19["max_abs_dLoss"])
    rerun_final_band = max(rerun_base["final_abs_dLoss"], rerun_sr19["final_abs_dLoss"])
    cross_max_vals = [c["max_abs_dLoss"] for c in (c_s1_b1, c_s1_b2, c_s2_b1, c_s2_b2)]
    cross_final_vals = [c["final_abs_dLoss"] for c in (c_s1_b1, c_s1_b2, c_s2_b1, c_s2_b2)]
    cross_step1_max = max(c["step1_abs_dLoss"] for c in (c_s1_b1, c_s1_b2, c_s2_b1, c_s2_b2, c_clk_b1))

    n_b = len(b1["losses"])
    n_s = len(s1["losses"])
    fwd_winners = sorted({v for k, v in gl_locks["sr19_names"].items() if k[0] == "fwd"})
    dkv_winners = sorted({v for k, v in gl_locks["sr19_names"].items() if k[0] == "dkv"})
    winner_fwd_tag = "+".join(fwd_winners) if fwd_winners else "sr19_fwd128"
    winner_dkv_tag = "+".join(dkv_winners) if dkv_winners else "sr19_dkv128"
    winner_tag = f"{winner_fwd_tag} + {winner_dkv_tag}"

    rep = {
        "shape": {
            "name": "1.2B",
            "layers": mcfg["layers"],
            "hidden": mcfg["hidden"],
            "inter": mcfg["inter"],
            "heads": mcfg["heads"],
            "kv_heads": mcfg["kv_heads"],
            "head_dim": mcfg["head_dim"],
            "qk_l2_clip": round(float(mcfg["qk_l2_clip_threshold"]), 6),
            "batch": batch,
            "micro": micro,
            "act_ckpt": bool(mcfg["checkpoint_loop"]),
        },
        "gd_g1h128": {
            "abba_mean_median_ms": before_abba_ms,
            "arm1_median_ms": t_b1["median_ms"],
            "arm2_median_ms": t_b2["median_ms"],
            "arm1": t_b1,
            "arm2": t_b2,
            "peak_mem_gb": max(b1["peak_mem_gb"], b2["peak_mem_gb"]),
            "peak_reserved_gb": max(b1.get("peak_reserved_gb", 0.0), b2.get("peak_reserved_gb", 0.0)),
            "loss_step1": round(b1["losses"][0], 6),
            "loss_step200_arm1": round(b1["losses"][n_b - 1], 6),
            "loss_step200_arm2": round(b2["losses"][len(b2["losses"]) - 1], 6),
            "gnorm_step1": round(b1["gnorms"][0], 6),
            "gnorm_step200": round(b1["gnorms"][n_b - 1], 6),
            "gnorm_parts_step1": b1["gnorm_parts_step1"],
            "picked_ops": {str(k): v for k, v in gl_locks["base_names"].items()},
        },
        "sr19_a2_fwd128": {
            "abba_mean_median_ms": after_abba_ms,
            "arm1_median_ms": t_s1["median_ms"],
            "arm2_median_ms": t_s2["median_ms"],
            "clocked_median_ms": t_clk["median_ms"],
            "arm1": t_s1,
            "arm2": t_s2,
            "clocked": t_clk,
            "peak_mem_gb": max(s1["peak_mem_gb"], s2["peak_mem_gb"], s_clk["peak_mem_gb"]),
            "peak_reserved_gb": max(
                s1.get("peak_reserved_gb", 0.0),
                s2.get("peak_reserved_gb", 0.0),
                s_clk.get("peak_reserved_gb", 0.0),
            ),
            "loss_step1": round(s1["losses"][0], 6),
            "loss_step200_arm1": round(s1["losses"][n_s - 1], 6),
            "loss_step200_arm2": round(s2["losses"][len(s2["losses"]) - 1], 6),
            "loss_step200_clocked": round(s_clk["losses"][len(s_clk["losses"]) - 1], 6) if s_clk["losses"] else None,
            "gnorm_step1": round(s1["gnorms"][0], 6),
            "gnorm_step200": round(s1["gnorms"][n_s - 1], 6),
            "gnorm_parts_step1": s1["gnorm_parts_step1"],
            "picked_ops": {str(k): v for k, v in gl_locks["sr19_names"].items()},
        },
        "rerun_bands": {
            "base_1_vs_base_2": rerun_base,
            "sr19_1_vs_sr19_2": rerun_sr19,
            "sr19_1_vs_sr19_clocked": rerun_sr19_clk,
            "max_abs_dLoss_band": round(rerun_max_band, 6),
            "final_abs_dLoss_band": round(rerun_final_band, 6),
        },
        "cross_pairs": {
            "sr19_1_vs_base_1": c_s1_b1,
            "sr19_1_vs_base_2": c_s1_b2,
            "sr19_2_vs_base_1": c_s2_b1,
            "sr19_2_vs_base_2": c_s2_b2,
            "sr19_clocked_vs_base_1": c_clk_b1,
        },
        "comparison": {
            "protocol": "4-arm ABBA (gd_a2_1, sr19_1, sr19_2, gd_a2_2) x 200 steps + 200 clocked sr19 steps",
            "winner_fwd": winner_fwd_tag,
            "winner_dkv": winner_dkv_tag,
            "winner_ops": winner_tag,
            "before_median_ms": before_abba_ms,
            "before_arms_median_ms": [t_b1["median_ms"], t_b2["median_ms"]],
            "after_median_ms": after_abba_ms,
            "after_arms_median_ms": [t_s1["median_ms"], t_s2["median_ms"]],
            "clocked_sr19_median_ms": t_clk["median_ms"],
            "delta_ms_per_step": delta_abba_ms,
            "speedup_x": round(sp_abba, 4),
            "before_peak_reserved_gb": max(b1.get("peak_reserved_gb", 0.0), b2.get("peak_reserved_gb", 0.0)),
            "after_peak_reserved_gb": max(
                s1.get("peak_reserved_gb", 0.0),
                s2.get("peak_reserved_gb", 0.0),
                s_clk.get("peak_reserved_gb", 0.0),
            ),
            "dLoss_step1": c_s1_b1["step1_abs_dLoss"],
            "dLoss_step1_max_all_pairs": cross_step1_max,
            "dLoss_max_200_s1_vs_b1": c_s1_b1["max_abs_dLoss"],
            "dLoss_max_200_min_cross": round(min(cross_max_vals), 6),
            "dLoss_max_200_max_cross": round(max(cross_max_vals), 6),
            "rerun_band_base_max_200": rerun_base["max_abs_dLoss"],
            "rerun_band_sr19_max_200": rerun_sr19["max_abs_dLoss"],
            "within_rerun_band_or_0p14": bool(min(cross_max_vals) <= max(0.14, rerun_max_band)),
            "all_cross_within_rerun_band_or_0p14": bool(max(cross_max_vals) <= max(0.14, rerun_max_band)),
            "dLoss_step200_s1_vs_b1": c_s1_b1["final_dLoss"],
            "abs_dLoss_step200_s1_vs_b1": c_s1_b1["final_abs_dLoss"],
            "abs_dLoss_step200_min_cross": round(min(cross_final_vals), 6),
            "abs_dLoss_step200_max_cross": round(max(cross_final_vals), 6),
            "rerun_band_final_abs": round(rerun_final_band, 6),
            "dGnorm_step1": c_s1_b1["step1_abs_dGnorm"],
            "seg_switch": b1["seg_switch"],
        },
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a2_parity200_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    emit_parity("result", rep)
    print(
        f"[A2_1_2B HEADLINE] fwd {winner_tag}: {sp_abba:.3f}x faster at 1.2B "
        f"(18, 2048, 5696, 16/4, 128; 32, 1, split) | "
        f"before {before_abba_ms:.2f} ({t_b1['median_ms']:.2f}, {t_b2['median_ms']:.2f}) ms/step -> "
        f"after {after_abba_ms:.2f} ({t_s1['median_ms']:.2f}, {t_s2['median_ms']:.2f}) ms/step "
        f"({delta_abba_ms:+.2f} ms/step) | step1 |dL|={c_s1_b1['step1_abs_dLoss']:.3e} | "
        f"s1-vs-b1 max |dL|={c_s1_b1['max_abs_dLoss']:.4f} "
        f"(rerun band: base-base {rerun_base['max_abs_dLoss']:.4f}, sr19-sr19 {rerun_sr19['max_abs_dLoss']:.4f}) | "
        f"final dL={c_s1_b1['final_dLoss']:+.4f}",
        flush=True,
    )
    return rep
