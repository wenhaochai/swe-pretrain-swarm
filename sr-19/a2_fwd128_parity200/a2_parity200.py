"""200-step 8xH100 1.2B parity, steady-state ms/step, and segment-boundary resume harness for [KERNEL][A2] Part C.

Compares host-accepted `gd_g1h128` (`sr-53/v2-g1-hd128-w8@5e97c0e45`: `_band_fwd_gl2h_tf` + `_dq_gl2h` + `_dkv_w8`)
against `sr19_a2_fwd128` (`sr19_attn_fwd128` auto-picked `fwd` + identical `dq` & `dkv`) on the exact same 8xH100 node,
from identical `seed = 0` initial weights, optimizer states, RNGs, and data windows at the exact 1.2B ladder shape:
  `(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=2*sqrt(128); batch=32, micro=1, act_ckpt=1)`

Verifies (#8ed854e & ANNOUNCEMENTS.md Rules 2, 10, 12):
  - Step-1 `|dLoss| <= 1e-4`, 200-step `max |dLoss|`, final `|dLoss_200|`;
  - Per-step & steady-state (`steps 21..200`) median/mean/p10/p90 `ms/step` (**max over ranks**);
  - Step-1 & Step-200 global `grad_norm` (`gnorm_muon`, `gnorm_head`, `gnorm_emb`, `gnorm_adam`) and peak HBM (`mem_gb`);
  - Unchanged checkpoint `state_dict` / `rank_state_dict` keys & segment-boundary switch (`step 20 -> step 21`) relative checksum.
"""
from __future__ import annotations

import atexit
import gc
import json
import math
import os
import statistics
import time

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
    per-op picks to all 8 ranks (locking `dq` and `dkv` identically across both arms), and pre-warms JIT on all ranks.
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
    base_names = {k: fn.__name__ for k, fn in IAF._GL_STATE.items()} if rank == 0 else None
    rep_base = list(IAF._GL_REPORT) if rank == 0 else []
    obj = [base_names]
    if world > 1:
        dist.broadcast_object_list(obj, src=0)
    base_names = obj[0]
    gl_map_base = {k: getattr(IAF, fname) for k, fname in base_names.items()}
    IAF._GL_STATE.clear()
    IAF._GL_STATE.update(gl_map_base)
    run_step_fn(b_ids, b_cats, step_1idx=1, zero_lr=True)
    torch.cuda.synchronize()

    # 2. Candidate sr19_a2_fwd128 (GL128_SR19 = True, locking dq & dkv to gl_map_base so ONLY fwd varies)
    A.GL128_SR19 = True
    IAF._GL_STATE.clear()
    IAF._GL_REPORT.clear()
    for k, fn in gl_map_base.items():
        if k[0] != "fwd":
            IAF._GL_STATE[k] = fn
    run_step_fn(b_ids, b_cats, step_1idx=1, zero_lr=True)
    torch.cuda.synchronize()
    sr19_names = {k: fn.__name__ for k, fn in IAF._GL_STATE.items()} if rank == 0 else None
    rep_sr19 = list(IAF._GL_REPORT) if rank == 0 else []
    obj2 = [sr19_names]
    if world > 1:
        dist.broadcast_object_list(obj2, src=0)
    sr19_names = obj2[0]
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
    """Runs 200 steps of `gd_g1h128` from `seed=0` + verifies `step 20 -> step 21` segment-boundary switch to `sr19`."""
    apply_gl_map(gl_locks["gl_map_base"], sr19_on=False)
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

            if s == seg_step:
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
                sh_sd = {k: _cpu_clone_tree(rsd[k]) for k in shared_keys} if rank == 0 else None
                obj_sh = [sh_sd]
                if world > 1:
                    dist.broadcast_object_list(obj_sh, src=0)
                seg_snap = {
                    "rank_sd": _cpu_clone_tree(rsd),
                    "shared_sd": obj_sh[0],
                    "model_sd": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "mtp_sd": {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()},
                    "mtp_opt_sd": _cpu_clone_tree(mtp_opt_getter().state_dict()),
                    "cpu_rng": torch.get_rng_state().clone(),
                    "cuda_rng": torch.cuda.get_rng_state(device).cpu().clone(),
                    "np_rng": np.random.get_state(),
                }
                del rsd, obj_sh
            elif s == seg_step + 1 and seg_snap is not None:
                seg21_base_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)
                seg21_base_loss = lv

            if rank == 0 and (s <= 3 or s % 25 == 0 or s == n_steps):
                med_so_far = statistics.median(step_ms[20:] if len(step_ms) > 20 else step_ms)
                print(
                    json.dumps(
                        {
                            "arm": "gd_g1h128",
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

    base_mem_gb = max_rank_float(torch.cuda.max_memory_allocated(device) / (2 ** 30), world, device)

    # Segment-boundary resume + switch check (gd_g1h128 @ step 20 -> sr19_a2_fwd128 @ step 21)
    seg_res = {"checked": False}
    if seg_snap is not None:
        model.load_state_dict({k: v.to(device) for k, v in seg_snap["model_sd"].items()})
        opt.load_rank_state_dict(seg_snap["rank_sd"], seg_snap["shared_sd"])
        mtp_mod.load_state_dict({k: v.to(device) for k, v in seg_snap["mtp_sd"].items()})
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
        if rank == 0 and seg21_base_sd is not None and seg21_sr19_sd is not None:
            eval_keys_ok = (list(seg21_sr19_sd.keys()) == list(seg21_base_sd.keys()))
            diff_sq = 0.0
            norm_sq = 0.0
            for k in seg21_base_sd:
                a = seg21_sr19_sd[k].double()
                b = seg21_base_sd[k].double()
                diff_sq += float((a - b).square().sum().item())
                norm_sq += float(b.square().sum().item())
            rel_ck = math.sqrt(diff_sq) / max(1e-12, math.sqrt(norm_sq))
            seg_res = {
                "checked": True,
                "switch_at_step": seg_step,
                "eval_ckpt_keys_identical": bool(eval_keys_ok),
                "rank_ckpt_keys_identical": bool(rank_keys_ok),
                "step21_dLoss": round(abs(loss_seg21 - seg21_base_loss), 8),
                "step21_rel_param_checksum": float(f"{rel_ck:.3e}"),
            }
        del seg_snap, seg21_base_sd, seg21_sr19_sd
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "losses": losses,
        "args_nlls": args_nlls,
        "gnorms": gnorms,
        "gnorm_parts_step1": gnorm_parts_1,
        "gnorm_parts_step_end": gnorm_parts_end,
        "step_ms": step_ms,
        "peak_mem_gb": round(base_mem_gb, 3),
        "seg_switch": seg_res,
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


def build_final_report(
    base: dict,
    sr19: dict,
    gl_locks: dict,
    mcfg: dict,
    batch: int,
    micro: int,
    out_dir: str,
) -> dict:
    t_base = summarize_timing(base["step_ms"], warmup=20)
    t_sr19 = summarize_timing(sr19["step_ms"], warmup=20)
    n_c = min(len(base["losses"]), len(sr19["losses"]))
    dls = [abs(a - b) for a, b in zip(sr19["losses"][:n_c], base["losses"][:n_c])]
    mx_dl = max(dls) if dls else 0.0
    mx_idx = (dls.index(mx_dl) + 1) if dls else 0

    sp = t_base["median_ms"] / max(1e-6, t_sr19["median_ms"])
    delta_ms = t_sr19["median_ms"] - t_base["median_ms"]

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
            **t_base,
            "peak_mem_gb": base["peak_mem_gb"],
            "loss_step1": round(base["losses"][0], 6),
            "loss_step200": round(base["losses"][n_c - 1], 6),
            "gnorm_step1": round(base["gnorms"][0], 6),
            "gnorm_step200": round(base["gnorms"][n_c - 1], 6),
            "gnorm_parts_step1": base["gnorm_parts_step1"],
            "picked_ops": {str(k): v for k, v in gl_locks["base_names"].items()},
        },
        "sr19_a2_fwd128": {
            **t_sr19,
            "peak_mem_gb": sr19["peak_mem_gb"],
            "loss_step1": round(sr19["losses"][0], 6),
            "loss_step200": round(sr19["losses"][n_c - 1], 6),
            "gnorm_step1": round(sr19["gnorms"][0], 6),
            "gnorm_step200": round(sr19["gnorms"][n_c - 1], 6),
            "gnorm_parts_step1": sr19["gnorm_parts_step1"],
            "picked_ops": {str(k): v for k, v in gl_locks["sr19_names"].items()},
        },
        "comparison": {
            "before_median_ms": t_base["median_ms"],
            "after_median_ms": t_sr19["median_ms"],
            "delta_ms_per_step": round(delta_ms, 3),
            "speedup_x": round(sp, 4),
            "dLoss_step1": float(f"{dls[0]:.3e}"),
            "dLoss_max_200": round(mx_dl, 6),
            "dLoss_max_step": mx_idx,
            "dLoss_mean_200": round(statistics.mean(dls), 6),
            "dLoss_step200": round(sr19["losses"][n_c - 1] - base["losses"][n_c - 1], 6),
            "abs_dLoss_step200": round(dls[-1], 6),
            "dGnorm_step1": float(f"{abs(sr19['gnorms'][0] - base['gnorms'][0]):.3e}"),
            "seg_switch": base["seg_switch"],
        },
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a2_parity200_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    emit_parity("result", rep)
    return rep
