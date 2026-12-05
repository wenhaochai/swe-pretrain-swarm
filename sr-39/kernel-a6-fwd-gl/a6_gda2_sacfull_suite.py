"""Area A6 (`sr-39`, `#2562dc0`) host-protocol `1.2B` (`gd_a2 + sac_full`) `40`-step `ABBA` + `200`-step `BAAB` + live resume suite.

Evaluates the exact live `1.2B` `w7880` ladder configuration (`18, 2048, 5696, 16/4, 128; B=32, micro=1`,
`gd_a2` attention + fixed `INKLING_CKPT_MODE="sac_full"`, `#aad67c1 #32/#33/#36` & `#8ed854e #32`):
  1. Rank-0 `sac_full` (`save_act=False`) 1-pass vs 2-pass `(d_gu, act)` backward selector on `(N, D, I)`:
     compares `sr40_mlp_bwd_gl.fused_dact_swiglu_bwd_and_act` (1-pass) vs
     `sr40_mlp_bwd_gl.fused_mlp_down_bwd` + `sr41_mlp_packed.softcap_swiglu_fwd` (2-pass),
     broadcasts the faster exact path to all 8 ranks via `dist.broadcast_object_list`.
  2. Warmed-state `40`-step 4-arm `ABBA` (`A1=mode 0`, `B1=mode 3`, `B2=mode 3`, `A2=mode 0`, `w8502` protocol):
     warms `W=20` real steps (`lr > 0`, Muon momentum + MTP active) under `gd_a2 + sac_full` (`mode 0`),
     snapshots exact per-rank model/optimizer/MTP/RNG state on CPU, clears `clear_model_mlp_cache(model)`
     before `mode 0` arms so baseline HBM has zero A6 slab overhead, and runs `K=40` real steps per arm
     (timing steady steps `11..40` when `K >= 15`), reporting all 4 cross pairs, both rerun pairs,
     `faster_both_arms`, `peak_reserved_gb <= 72.0 GiB`, and Gate-(e) live checkpoint switch (`|dL| == 0.0`).
  3. Full `200`-step `seed=0` 4-arm `BAAB = (B_0=mode 3, A_0=mode 0, A_1=mode 0, B_1=mode 3)` +
     step-`100 -> 105` mid-run cross-mode resume (`#aad67c1 #32` item 4), where `B_0, A_0, A_1` run in untimed
     setup and `B_1` runs as the clocked `200`-step training loop followed by full judge `Dev` scoring.
"""
from __future__ import annotations

import copy
import gc
import json
import math
import statistics
import time

import numpy as np
import torch
import torch.distributed as dist


def _clone_cpu_dict(d):
    if d is None:
        return None
    return {k: v.detach().cpu().clone() for k, v in d.items()}


def _clone_cpu_list(lst):
    if lst is None:
        return None
    return [x.detach().cpu().clone() for x in lst]


def _snapshot_adam_cpu(adam_opt: torch.optim.Optimizer) -> dict:
    raw = adam_opt.state_dict()
    state_cpu = {}
    for k, st in raw["state"].items():
        st_c = {}
        for sk, sv in st.items():
            st_c[sk] = sv.detach().cpu().clone() if torch.is_tensor(sv) else copy.deepcopy(sv)
        state_cpu[k] = st_c
    return {"state": state_cpu, "param_groups": copy.deepcopy(raw["param_groups"])}


@torch.no_grad()
def snapshot_full_state_cpu(model, opt, mtp_mod, mtp_opt, device: torch.device) -> dict:
    model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rank_sd = opt.rank_state_dict()
    shared_sd = {
        "w_act_tot": _clone_cpu_dict(opt.w_act_tot),
        "head_act_pad": opt.head_act_pad.detach().cpu().clone(),
        "adam_state": _snapshot_adam_cpu(opt.adam),
        "swa_adam": _clone_cpu_list(opt.swa_adam),
        "swa_late_adam": _clone_cpu_list(opt.swa_late_adam),
        "ema_fast_adam": _clone_cpu_list(opt.ema_fast_adam),
        "ema_slow_adam": _clone_cpu_list(opt.ema_slow_adam),
    }
    mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
    mtp_opt_sd = _snapshot_adam_cpu(mtp_opt)
    cpu_rng = torch.get_rng_state().clone()
    np_rng = copy.deepcopy(np.random.get_state())
    cuda_rng = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
    return {
        "model_sd": model_sd,
        "rank_sd": rank_sd,
        "shared_sd": shared_sd,
        "mtp_sd": mtp_sd,
        "mtp_opt_sd": mtp_opt_sd,
        "cpu_rng": cpu_rng,
        "np_rng": np_rng,
        "cuda_rng": cuda_rng,
    }


def _clone_opt_sd_for_load(opt_sd: dict, device: torch.device) -> dict:
    state_new = {}
    for k, st in opt_sd["state"].items():
        st_c = {}
        for sk, sv in st.items():
            if torch.is_tensor(sv):
                st_c[sk] = sv.detach().clone().to(device) if sv.dtype.is_floating_point else sv.detach().clone()
            else:
                st_c[sk] = copy.deepcopy(sv)
        state_new[k] = st_c
    return {"state": state_new, "param_groups": copy.deepcopy(opt_sd["param_groups"])}


@torch.no_grad()
def restore_full_state(snap: dict, model, opt, mtp_mod, mtp_opt, mtp_flat_buf: torch.Tensor, device: torch.device) -> None:
    model.load_state_dict({k: v.to(device) for k, v in snap["model_sd"].items()}, strict=True)
    shared_copy = dict(snap["shared_sd"])
    shared_copy["adam_state"] = _clone_opt_sd_for_load(snap["shared_sd"]["adam_state"], device)
    shared_copy["swa_adam"] = _clone_cpu_list(snap["shared_sd"]["swa_adam"])
    shared_copy["swa_late_adam"] = _clone_cpu_list(snap["shared_sd"]["swa_late_adam"])
    shared_copy["ema_fast_adam"] = _clone_cpu_list(snap["shared_sd"]["ema_fast_adam"])
    shared_copy["ema_slow_adam"] = _clone_cpu_list(snap["shared_sd"]["ema_slow_adam"])
    rank_copy = dict(snap["rank_sd"])
    opt.load_rank_state_dict(rank_copy, shared_copy)
    opt.zero_grads()
    mtp_mod.load_state_dict({k: v.to(device) for k, v in snap["mtp_sd"].items()}, strict=True)
    mtp_sd_copy = _clone_opt_sd_for_load(snap["mtp_opt_sd"], device)
    mtp_opt.load_state_dict(mtp_sd_copy)
    for st_val in mtp_opt.state.values():
        for k, v in list(st_val.items()):
            if torch.is_tensor(v):
                if k == "step" and any(pg.get("fused", False) for pg in mtp_opt.param_groups):
                    st_val[k] = v.to(device)
                elif v.dtype.is_floating_point:
                    st_val[k] = v.to(device)
    mtp_flat_buf.zero_()
    torch.set_rng_state(snap["cpu_rng"].clone())
    np.random.set_state(copy.deepcopy(snap["np_rng"]))
    if device.type == "cuda" and snap["cuda_rng"] is not None:
        torch.cuda.set_rng_state(snap["cuda_rng"].clone(), device)


def select_sac_bwd_act_mode(M, device: torch.device, N: int, D: int, I: int, rank: int, world: int) -> list[str]:
    """Benchmarks 1-pass `fused_dact_swiglu_bwd_and_act` vs 2-pass `fused_mlp_down_bwd + softcap_swiglu_fwd`."""
    a6 = getattr(M, "_A6_MLP", None)
    b40 = getattr(M, "sr40_mlp_bwd_gl", None)
    if device.type != "cuda" or a6 is None or b40 is None:
        return []
    obj = [True, [], None]
    if rank == 0:
        try:
            g = torch.Generator(device=device).manual_seed(20261205)
            dout = (torch.randn((N, D), generator=g, device=device, dtype=torch.bfloat16) * 0.25).contiguous()
            wd = (torch.randn((D, I), generator=g, device=device, dtype=torch.bfloat16) * (I ** -0.5)).contiguous()
            gu = (torch.randn((N, 2 * I), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()

            for _ in range(4):
                d1, a1 = b40.fused_dact_swiglu_bwd_and_act(dout, wd, gu, 4.0, 25.0)
                d2 = b40.fused_mlp_down_bwd(dout, wd, gu, 4.0, 25.0)
                a2 = a6.softcap_swiglu_fwd(gu, 4.0, 25.0)
            torch.cuda.synchronize(device)
            rms_d = float(((d1.float() - d2.float()).norm() / d1.float().norm().clamp_min(1e-12)).item())
            rms_a = float(((a1.float() - a2.float()).norm() / a1.float().norm().clamp_min(1e-12)).item())

            t_1p: list[float] = []
            t_2p: list[float] = []
            for rep in range(14):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                if rep % 2 == 0:
                    e0.record()
                    b40.fused_dact_swiglu_bwd_and_act(dout, wd, gu, 4.0, 25.0)
                    e1.record()
                    e1.synchronize()
                    t_1p.append(e0.elapsed_time(e1))
                    e2 = torch.cuda.Event(enable_timing=True)
                    e3 = torch.cuda.Event(enable_timing=True)
                    e2.record()
                    b40.fused_mlp_down_bwd(dout, wd, gu, 4.0, 25.0)
                    a6.softcap_swiglu_fwd(gu, 4.0, 25.0)
                    e3.record()
                    e3.synchronize()
                    t_2p.append(e2.elapsed_time(e3))
                else:
                    e2 = torch.cuda.Event(enable_timing=True)
                    e3 = torch.cuda.Event(enable_timing=True)
                    e2.record()
                    b40.fused_mlp_down_bwd(dout, wd, gu, 4.0, 25.0)
                    a6.softcap_swiglu_fwd(gu, 4.0, 25.0)
                    e3.record()
                    e3.synchronize()
                    t_2p.append(e2.elapsed_time(e3))
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    b40.fused_dact_swiglu_bwd_and_act(dout, wd, gu, 4.0, 25.0)
                    e1.record()
                    e1.synchronize()
                    t_1p.append(e0.elapsed_time(e1))

            ms_1p = statistics.median(t_1p)
            ms_2p = statistics.median(t_2p)
            use_1p = bool(ms_1p <= ms_2p)
            ln = "[a6_sac_bwd_act] " + json.dumps(
                {
                    "N": N,
                    "D": D,
                    "I": I,
                    "one_pass_ms": round(ms_1p, 4),
                    "two_pass_ms": round(ms_2p, 4),
                    "chosen": "one_pass_bwd_and_act" if use_1p else "two_pass_bwd_plus_act_fwd",
                    "rms_dgu": round(rms_d, 7),
                    "rms_act": round(rms_a, 7),
                }
            )
            del dout, wd, gu, d1, a1, d2, a2
            torch.cuda.empty_cache()
            obj = [use_1p, [ln], None]
        except BaseException as exc:  # noqa: BLE001
            import sys
            import traceback

            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            obj = [True, [], f"select_sac_bwd_act_mode failed: {type(exc).__name__}: {exc}"]
    if world > 1:
        dist.broadcast_object_list(obj, src=0)
    if obj[2] is not None:
        raise RuntimeError(obj[2])
    M.A6_USE_1PASS_BWD_ACT = bool(obj[0])
    if not M.A6_USE_1PASS_BWD_ACT and hasattr(a6, "register_bwd_and_act_backend"):
        a6.register_bwd_and_act_backend(None)
    elif M.A6_USE_1PASS_BWD_ACT and hasattr(a6, "register_bwd_and_act_backend"):
        a6.register_bwd_and_act_backend(b40.fused_dact_swiglu_bwd_and_act)
    if rank == 0:
        for line in obj[1]:
            print(line, flush=True)
    return list(obj[1])


def _apply_a6_mode_with_sac_choice(M, mode: int, model=None) -> None:
    M.set_a6_mode(mode)
    a6 = getattr(M, "_A6_MLP", None)
    b40 = getattr(M, "sr40_mlp_bwd_gl", None)
    if a6 is not None:
        if mode <= 0:
            if model is not None and hasattr(a6, "clear_model_mlp_cache"):
                a6.clear_model_mlp_cache(model)
            if hasattr(a6, "clear_mlp_cache"):
                a6.clear_mlp_cache()
        elif mode >= 3 and b40 is not None and hasattr(a6, "register_bwd_and_act_backend"):
            if getattr(M, "A6_USE_1PASS_BWD_ACT", True):
                a6.register_bwd_and_act_backend(b40.fused_dact_swiglu_bwd_and_act)
            else:
                a6.register_bwd_and_act_backend(None)


def _global_peak_mem_gb(device: torch.device, world: int) -> tuple[float, float]:
    if device.type == "cuda":
        loc_alloc = torch.cuda.max_memory_allocated(device) / (2 ** 30)
        loc_resv = torch.cuda.max_memory_reserved(device) / (2 ** 30)
    else:
        loc_alloc = 0.0
        loc_resv = 0.0
    mem_t = torch.tensor([float(loc_alloc), float(loc_resv)], dtype=torch.float32, device=device)
    if world > 1:
        dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
    return float(mem_t[0].item()), float(mem_t[1].item())


def _pair_stats(xs: list[float], ys: list[float], digits: int = 6) -> list[float]:
    n = min(len(xs), len(ys))
    if n == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    ds = [abs(xs[i] - ys[i]) for i in range(n)]
    tail = ds[max(0, n - 10) :]
    rms = math.sqrt(sum(d * d for d in ds) / n)
    return [
        round(ds[0], 7),
        round(max(ds), digits),
        round(ds[-1], digits),
        round(sum(tail) / len(tail), digits),
        round(rms, digits),
    ]


def run_host_abba_and_resume(
    *,
    M,
    inkling_ckpt,
    model,
    opt,
    mtp_mod,
    mtp_opt,
    mtp_flat_buf: torch.Tensor,
    stream,
    InklingLoader,
    run_step,
    global_loss_and_ms,
    B: int,
    seed: int,
    shape_key: str,
    device: torch.device,
    rank: int,
    world: int,
    warm_steps: int = 20,
    arm_steps: int = 40,
) -> list[str]:
    """Runs warmed-state host `ABBA` (`mode 0` vs `mode 3`, `w8502` protocol) + Gate-(e) live switch."""
    lines: list[str] = []
    loader = InklingLoader(stream, B, rank, world, 42 + seed, start_step=0, pin=(device.type == "cuda"))
    try:
        warm_batches = []
        for _ in range(warm_steps):
            b_i, c_i = loader.next(device)
            warm_batches.append((b_i.detach().cpu().clone(), c_i.detach().cpu().clone()))
        arm_batches = []
        for _ in range(arm_steps):
            b_i, c_i = loader.next(device)
            arm_batches.append((b_i.detach().cpu().clone(), c_i.detach().cpu().clone()))
    finally:
        loader.stop()

    _apply_a6_mode_with_sac_choice(M, 0, model=model)
    model.train()
    for w_idx, (b_cpu, c_cpu) in enumerate(warm_batches, start=1):
        run_step(b_cpu.to(device, non_blocking=True), c_cpu.to(device, non_blocking=True), step_1idx=w_idx, zero_lr=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    snap_warm = snapshot_full_state_cpu(model, opt, mtp_mod, mtp_opt, device)
    del warm_batches
    gc.collect()

    arms = (("A1", 0), ("B1", 3), ("B2", 3), ("A2", 0))
    arm_losses: dict[str, list[float]] = {}
    arm_ms: dict[str, list[float]] = {}
    arm_alloc_gb: dict[str, float] = {}
    arm_resv_gb: dict[str, float] = {}
    folded_keys_by_arm: dict[str, list[tuple[str, tuple[int, ...], str]]] = {}
    steady_skip = 10 if arm_steps >= 15 else (1 if arm_steps > 1 else 0)

    for arm_name, mode_id in arms:
        restore_full_state(snap_warm, model, opt, mtp_mod, mtp_opt, mtp_flat_buf, device)
        _apply_a6_mode_with_sac_choice(M, mode_id, model=model)
        model.mark_weights_dirty()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        losses_cur: list[float] = []
        ms_cur: list[float] = []
        for k_i, (b_cpu, c_cpu) in enumerate(arm_batches):
            step_1idx = warm_steps + 1 + k_i
            b_dev = b_cpu.to(device, non_blocking=True)
            c_dev = c_cpu.to(device, non_blocking=True)
            if device.type == "cuda":
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                ls_t, _, _, _ = run_step(b_dev, c_dev, step_1idx=step_1idx, zero_lr=False)
                e1.record()
                e1.synchronize()
                el_ms = e0.elapsed_time(e1)
            else:
                t0 = time.perf_counter()
                ls_t, _, _, _ = run_step(b_dev, c_dev, step_1idx=step_1idx, zero_lr=False)
                el_ms = (time.perf_counter() - t0) * 1000.0
            g_ls, g_ms = global_loss_and_ms(ls_t, el_ms)
            losses_cur.append(g_ls)
            if k_i >= steady_skip:
                ms_cur.append(g_ms)

        alloc_g, resv_g = _global_peak_mem_gb(device, world)
        arm_alloc_gb[arm_name] = alloc_g
        arm_resv_gb[arm_name] = resv_g
        arm_losses[arm_name] = losses_cur
        arm_ms[arm_name] = ms_cur

        if arm_name in ("A1", "B1"):
            sd_fold = opt.export_folded_eval_state_dict(use_ema_slow=False)
            if rank == 0 and sd_fold is not None:
                folded_keys_by_arm[arm_name] = sorted((k, tuple(v.shape), str(v.dtype)) for k, v in sd_fold.items())
            del sd_fold

        if rank == 0:
            print(
                json.dumps(
                    {
                        "phase": "host_abba_arm",
                        "arm": arm_name,
                        "a6_mode": mode_id,
                        "ckpt_mode": str(getattr(inkling_ckpt, "MODE", "")),
                        "med_ms": round(statistics.median(ms_cur), 2),
                        "step1_loss": round(losses_cur[0], 6),
                        "last_loss": round(losses_cur[-1], 6),
                        "peak_alloc_gb": round(alloc_g, 3),
                        "peak_reserved_gb": round(resv_g, 3),
                    }
                ),
                flush=True,
            )

    # Gate (e): Live mid-run checkpoint switch (`gd_a2 + sac_full` mode-0 ckpt -> `gd_a2 + sac_full + A6` mode-3)
    # Intentionally do NOT call `model.mark_weights_dirty()` manually so `register_load_state_dict_post_hook` is verified.
    _apply_a6_mode_with_sac_choice(M, 3, model=model)
    restore_full_state(snap_warm, model, opt, mtp_mod, mtp_opt, mtp_flat_buf, device)
    sw_steps = min(5, len(arm_batches))
    sw_losses: list[float] = []
    for s_i in range(sw_steps):
        b_dev = arm_batches[s_i][0].to(device, non_blocking=True)
        c_dev = arm_batches[s_i][1].to(device, non_blocking=True)
        ls_sw_t, _, _, _ = run_step(b_dev, c_dev, step_1idx=warm_steps + 1 + s_i, zero_lr=False)
        g_ls_sw, _ = global_loss_and_ms(ls_sw_t, 0.0)
        sw_losses.append(g_ls_sw)

    del snap_warm, arm_batches
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if rank == 0:
        a1_m = statistics.median(arm_ms["A1"])
        b1_m = statistics.median(arm_ms["B1"])
        b2_m = statistics.median(arm_ms["B2"])
        a2_m = statistics.median(arm_ms["A2"])
        base_m = statistics.median(arm_ms["A1"] + arm_ms["A2"])
        cand_m = statistics.median(arm_ms["B1"] + arm_ms["B2"])
        st_base = _pair_stats(arm_losses["A1"], arm_losses["A2"])
        st_cand = _pair_stats(arm_losses["B1"], arm_losses["B2"])
        c1 = _pair_stats(arm_losses["B1"], arm_losses["A1"])
        c2 = _pair_stats(arm_losses["B1"], arm_losses["A2"])
        c3 = _pair_stats(arm_losses["B2"], arm_losses["A1"])
        c4 = _pair_stats(arm_losses["B2"], arm_losses["A2"])
        cross_step1 = max(c1[0], c2[0], c3[0], c4[0])
        cross_max = max(c1[1], c2[1], c3[1], c4[1])
        cross_rms = max(c1[4], c2[4], c3[4], c4[4])
        rerun_max = max(st_base[1], st_cand[1])
        live_sw_step1 = abs(sw_losses[0] - arm_losses["B1"][0])
        live_sw_max = max(abs(x - y) for x, y in zip(sw_losses, arm_losses["B1"][:sw_steps]))
        folded_ok = bool(folded_keys_by_arm.get("A1") == folded_keys_by_arm.get("B1") and folded_keys_by_arm.get("B1"))
        base_resv = max(arm_resv_gb["A1"], arm_resv_gb["A2"])
        cand_resv = max(arm_resv_gb["B1"], arm_resv_gb["B2"])
        base_alloc = max(arm_alloc_gb["A1"], arm_alloc_gb["A2"])
        cand_alloc = max(arm_alloc_gb["B1"], arm_alloc_gb["B2"])
        faster_both = bool(b1_m < a1_m and b2_m < a2_m)
        host_pass = bool(
            cross_step1 <= 1e-3
            and cross_max <= max(1.5 * rerun_max, 5e-3)
            and faster_both
            and cand_resv <= 72.0
        )

        summary = {
            "shape": shape_key,
            "ckpt_mode": str(getattr(inkling_ckpt, "MODE", "")),
            "warm_steps": warm_steps,
            "arm_steps": arm_steps,
            "a1_ms": round(a1_m, 2),
            "b1_ms": round(b1_m, 2),
            "b2_ms": round(b2_m, 2),
            "a2_ms": round(a2_m, 2),
            "base_abba_med_ms": round(base_m, 2),
            "a6_abba_med_ms": round(cand_m, 2),
            "delta_ms_step": round(cand_m - base_m, 2),
            "speedup": round(base_m / max(1e-6, cand_m), 4),
            "faster_both_arms": faster_both,
            "step1_abs_dloss": round(cross_step1, 7),
            "max_abs_dloss": round(cross_max, 6),
            "rms_dloss": round(cross_rms, 6),
            "rerun_a1_a2_max_dloss": round(st_base[1], 8),
            "rerun_b1_b2_max_dloss": round(st_cand[1], 8),
            "cross_max_range": [round(min(c1[1], c2[1], c3[1], c4[1]), 6), round(cross_max, 6)],
            "gate_e_live_switch_dloss": round(live_sw_step1, 8),
            "gate_e_live_switch_5step_max": round(live_sw_max, 8),
            "gate_e_folded_keys_exact": folded_ok,
            "base_peak_alloc_gb": round(base_alloc, 3),
            "base_peak_reserved_gb": round(base_resv, 3),
            "a6_peak_alloc_gb": round(cand_alloc, 3),
            "a6_peak_reserved_gb": round(cand_resv, 3),
            "cap_72gb_pass": bool(cand_resv <= 72.0),
            "host_pass_rule": host_pass,
        }
        ln = "[a6_1_2b_host_abba] " + json.dumps(summary)
        print(ln, flush=True)
        lines.append(ln)
    return lines


def run_untimed_baab_arms_and_resume100(
    *,
    M,
    model,
    opt,
    mtp_mod,
    mtp_opt,
    mtp_flat_buf: torch.Tensor,
    stream,
    InklingLoader,
    run_step,
    global_loss_and_ms,
    restore_initial_fn,
    B: int,
    seed: int,
    cand_mode: int,
    n_target: int,
    env_wall_stop_s: float,
    t_proc0: float,
    device: torch.device,
    rank: int,
    world: int,
) -> dict:
    """Runs untimed BAAB arms `B_0 (cand)`, `A_0 (stock)` + step-100->105 resume, and `A_1 (stock)`."""
    out: dict = {
        "B_0": {"losses": [], "ms": [], "alloc_gb": 0.0, "resv_gb": 0.0},
        "A_0": {"losses": [], "ms": [], "alloc_gb": 0.0, "resv_gb": 0.0},
        "A_1": {"losses": [], "ms": [], "alloc_gb": 0.0, "resv_gb": 0.0},
        "resume_losses": [],
        "resume_step0": 0,
        "ref_folded_keys": None,
        "has_ref_folded": False,
    }
    resume_at = min(100, max(1, n_target // 2))
    resume_k = min(5, max(0, n_target - resume_at))

    for arm_name, mode_id in (("B_0", cand_mode), ("A_0", 0), ("A_1", 0)):
        restore_initial_fn()
        _apply_a6_mode_with_sac_choice(M, mode_id, model=model)
        model.mark_weights_dirty()
        model.train()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        snap_100 = None
        res_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        arm_loader = InklingLoader(stream, B, rank, world, 42 + seed, start_step=0, pin=(device.type == "cuda"))
        try:
            for s_idx in range(1, n_target + 1):
                r_ids, r_cats = arm_loader.next(device)
                if arm_name == "A_0" and resume_k > 0 and resume_at < s_idx <= resume_at + resume_k:
                    res_batches.append((r_ids.detach().cpu().clone(), r_cats.detach().cpu().clone()))
                if device.type == "cuda":
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    ls_r, _, _, _ = run_step(r_ids, r_cats, step_1idx=s_idx, zero_lr=False)
                    e1.record()
                    e1.synchronize()
                    el_ms = e0.elapsed_time(e1)
                else:
                    t0 = time.perf_counter()
                    ls_r, _, _, _ = run_step(r_ids, r_cats, step_1idx=s_idx, zero_lr=False)
                    el_ms = (time.perf_counter() - t0) * 1000.0
                g_ls, g_ms = global_loss_and_ms(ls_r, el_ms)
                out[arm_name]["losses"].append(g_ls)
                out[arm_name]["ms"].append(g_ms)

                if arm_name == "A_0" and resume_k > 0 and s_idx == resume_at:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    snap_100 = snapshot_full_state_cpu(model, opt, mtp_mod, mtp_opt, device)

                if rank == 0 and (s_idx <= 2 or s_idx % 50 == 0 or s_idx == n_target):
                    print(
                        json.dumps(
                            {
                                "phase": f"baab_{arm_name}",
                                "a6_mode": mode_id,
                                "step": s_idx,
                                "loss": round(g_ls, 6),
                                "max_rank_ms": round(g_ms, 2),
                            }
                        ),
                        flush=True,
                    )
                if s_idx % 10 == 0:
                    wf = torch.tensor(
                        [1 if (rank == 0 and (time.perf_counter() - t_proc0) >= env_wall_stop_s) else 0],
                        dtype=torch.int32,
                        device=device,
                    )
                    if world > 1:
                        dist.broadcast(wf, src=0)
                    if bool(wf.item()):
                        break
        finally:
            arm_loader.stop()

        alloc_g, resv_g = _global_peak_mem_gb(device, world)
        out[arm_name]["alloc_gb"] = alloc_g
        out[arm_name]["resv_gb"] = resv_g

        if arm_name == "A_1":
            ref_sd_tmp = opt.export_folded_eval_state_dict(use_ema_slow=False)
            out["has_ref_folded"] = True
            if rank == 0 and ref_sd_tmp is not None:
                out["ref_folded_keys"] = sorted((k, tuple(v.shape), str(v.dtype)) for k, v in ref_sd_tmp.items())
            del ref_sd_tmp

        if arm_name == "A_0" and snap_100 is not None and res_batches:
            _apply_a6_mode_with_sac_choice(M, cand_mode, model=model)
            restore_full_state(snap_100, model, opt, mtp_mod, mtp_opt, mtp_flat_buf, device)
            out["resume_step0"] = resume_at + 1
            for k_r, (rb_cpu, rc_cpu) in enumerate(res_batches):
                ls_res, _, _, _ = run_step(
                    rb_cpu.to(device, non_blocking=True),
                    rc_cpu.to(device, non_blocking=True),
                    step_1idx=resume_at + 1 + k_r,
                    zero_lr=False,
                )
                g_res, _ = global_loss_and_ms(ls_res, 0.0)
                out["resume_losses"].append(g_res)
            del snap_100, res_batches
            gc.collect()

    restore_initial_fn()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    return out


def summarize_baab200(
    *,
    shape_key: str,
    ckpt_mode: str,
    cand_mode: int,
    untimed: dict,
    b1_losses: list[float],
    b1_ms: list[float],
    b1_alloc_gb: float,
    b1_resv_gb: float,
    folded_keys_ok: bool | None,
) -> tuple[str, dict]:
    """Formats compact `[a6_baab200]` headline + full curve dict for `a6_parity200.json`."""
    b0_l, b0_m = untimed["B_0"]["losses"], untimed["B_0"]["ms"]
    a0_l, a0_m = untimed["A_0"]["losses"], untimed["A_0"]["ms"]
    a1_l, a1_m = untimed["A_1"]["losses"], untimed["A_1"]["ms"]
    n = min(len(b0_l), len(a0_l), len(a1_l), len(b1_losses))
    wk = 20 if n > 25 else 0

    med_b0 = statistics.median(b0_m[wk:n])
    med_a0 = statistics.median(a0_m[wk:n])
    med_a1 = statistics.median(a1_m[wk:n])
    med_b1 = statistics.median(b1_ms[wk:n])
    stock_mean = 0.5 * (med_a0 + med_a1)
    a6_mean = 0.5 * (med_b0 + med_b1)
    faster_both = bool(med_b0 < med_a0 and med_b1 < med_a1)

    st_stock = _pair_stats(a0_l[:n], a1_l[:n], digits=5)
    st_a6 = _pair_stats(b0_l[:n], b1_losses[:n], digits=5)
    c_b0_a0 = _pair_stats(b0_l[:n], a0_l[:n], digits=5)
    c_b1_a0 = _pair_stats(b1_losses[:n], a0_l[:n], digits=5)
    c_b0_a1 = _pair_stats(b0_l[:n], a1_l[:n], digits=5)
    c_b1_a1 = _pair_stats(b1_losses[:n], a1_l[:n], digits=5)

    res_l = untimed.get("resume_losses", [])
    res_s0 = int(untimed.get("resume_step0", 0))
    res_stat = [0.0, 0.0]
    if res_l and res_s0 >= 1 and len(a0_l) >= res_s0 - 1 + len(res_l):
        ref_slice = a0_l[res_s0 - 1 : res_s0 - 1 + len(res_l)]
        ds_r = [abs(x - y) for x, y in zip(res_l, ref_slice)]
        res_stat = [round(ds_r[0], 7), round(max(ds_r), 6)]

    stock_resv = max(untimed["A_0"]["resv_gb"], untimed["A_1"]["resv_gb"])
    a6_resv = max(untimed["B_0"]["resv_gb"], b1_resv_gb)
    stock_alloc = max(untimed["A_0"]["alloc_gb"], untimed["A_1"]["alloc_gb"])
    a6_alloc = max(untimed["B_0"]["alloc_gb"], b1_alloc_gb)

    baab_summary = {
        "shape": shape_key,
        "ckpt_mode": ckpt_mode,
        "steps": n,
        "b0_ms": round(med_b0, 2),
        "a0_ms": round(med_a0, 2),
        "a1_ms": round(med_a1, 2),
        "b1_ms": round(med_b1, 2),
        "stock_baab_ms": round(stock_mean, 2),
        "a6_baab_ms": round(a6_mean, 2),
        "delta_ms_step": round(a6_mean - stock_mean, 2),
        "speedup": round(stock_mean / max(1e-6, a6_mean), 4),
        "faster_both_arms": faster_both,
        "stock_rerun": st_stock[:4],
        "a6_rerun": st_a6[:4],
        "cross_b0_a0": c_b0_a0[:4],
        "cross_b1_a0": c_b1_a0[:4],
        "cross_b0_a1": c_b0_a1[:4],
        "cross_b1_a1": c_b1_a1[:4],
        "resume_100_105": res_stat,
        "folded_keys_exact": folded_keys_ok,
        "stock_resv_gb": round(stock_resv, 3),
        "a6_resv_gb": round(a6_resv, 3),
        "cap_72gb_pass": bool(a6_resv <= 72.0),
    }
    ln = "[a6_baab200] " + json.dumps(baab_summary)
    full_curves = {
        "baab_summary": baab_summary,
        "stock_alloc_gb": round(stock_alloc, 3),
        "a6_alloc_gb": round(a6_alloc, 3),
        "B_0_losses": [round(x, 6) for x in b0_l[:n]],
        "A_0_losses": [round(x, 6) for x in a0_l[:n]],
        "A_1_losses": [round(x, 6) for x in a1_l[:n]],
        "B_1_losses": [round(x, 6) for x in b1_losses[:n]],
        "B_0_ms": [round(x, 2) for x in b0_m[:n]],
        "A_0_ms": [round(x, 2) for x in a0_m[:n]],
        "A_1_ms": [round(x, 2) for x in a1_m[:n]],
        "B_1_ms": [round(x, 2) for x in b1_ms[:n]],
        "resume_step0": res_s0,
        "resume_losses": [round(x, 6) for x in res_l],
    }
    return ln, full_curves
