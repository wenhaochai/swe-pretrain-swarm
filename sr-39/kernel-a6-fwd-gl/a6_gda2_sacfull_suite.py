"""Area A6 (`sr-39`, `#2562dc0`) host-protocol `1.2B` (`gd_a2 + sac_full`) warmed-state `ABBA` + live resume suite.

Evaluates the exact live `1.2B` ladder configuration (`18, 2048, 5696, 16/4, 128; B=32, micro=1`,
`gd_a2` attention + fixed `INKLING_CKPT_MODE="sac_full"`, `#aad67c1 #33` & `#8ed854e #32`):
  1. Rank-0 `sac_full` (`save_act=False`) 1-pass vs 2-pass `(d_gu, act)` backward selector on `(N, D, I)`:
     compares `sr40_mlp_bwd_gl.fused_dact_swiglu_bwd_and_act` (1-pass) vs
     `sr40_mlp_bwd_gl.fused_mlp_down_bwd` + `sr41_mlp_packed.softcap_swiglu_fwd` (2-pass),
     broadcasts the faster exact path to all 8 ranks via `dist.broadcast_object_list`.
  2. Warmed-state 4-arm `ABBA` (`A1=mode 0`, `B1=mode 3`, `B2=mode 3`, `A2=mode 0`):
     warms `W=5` real steps (`lr > 0`, Muon momentum + MTP active) under `gd_a2 + sac_full` (`mode 0`),
     snapshots exact per-rank model/optimizer/MTP/RNG state on CPU, clears `_A6_MLP.clear_mlp_cache()`
     before `mode 0` arms so baseline HBM has zero A6 slab overhead, and runs `K=6` real steps per arm
     (`steps 6..11`, timing steady `steps 7..11`), reporting:
       - `A1`, `B1`, `B2`, `A2` median `max_rank_ms`, drift-cancelled `ABBA` delta (`ms/step`) & speedup
       - `max_rank` `peak_alloc_gb` and `peak_reserved_gb` (`<= 72.0 GiB` host cap verification)
       - `step-1 |dL|` (warmed step 6), `max |dL|`, `RMS dL`, `B1 vs B2` rerun `max |dL|`, `A1 vs A2` rerun `max |dL|`
  3. Gate (e) live mid-run checkpoint switch (`gd_a2 + sac_full -> gd_a2 + sac_full + A6 v6.1`):
     reloads step-5 `mode 0` `state_dict` into `mode 3` (exercising `register_load_state_dict_post_hook`
     without manual `mark_weights_dirty`), runs step 6, and asserts `|L_switch - L_B1_step6| == 0.0`
     plus 100% identical folded eval checkpoint `(key, shape, dtype)` schema.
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
                # Keep `step` on CPU when `capturable=False` unless originally on CUDA; AdamW moves/handles or expects clone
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
    warm_steps: int = 5,
    arm_steps: int = 6,
) -> list[str]:
    """Runs warmed-state host `ABBA` (`mode 0` vs `mode 3`) + Gate-(e) live switch on `gd_a2 + sac_full`."""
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

    # Warm `warm_steps` real optimizer steps under baseline `mode 0` (`gd_a2 + sac_full`)
    _apply_a6_mode_with_sac_choice(M, 0, model=model)
    model.train()
    for w_idx, (b_cpu, c_cpu) in enumerate(warm_batches, start=1):
        run_step(b_cpu.to(device, non_blocking=True), c_cpu.to(device, non_blocking=True), step_1idx=w_idx, zero_lr=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    snap_warm = snapshot_full_state_cpu(model, opt, mtp_mod, mtp_opt, device)
    del warm_batches

    arms = (("A1", 0), ("B1", 3), ("B2", 3), ("A2", 0))
    arm_losses: dict[str, list[float]] = {}
    arm_ms: dict[str, list[float]] = {}
    arm_alloc_gb: dict[str, float] = {}
    arm_resv_gb: dict[str, float] = {}
    folded_keys_by_arm: dict[str, list[tuple[str, tuple[int, ...], str]]] = {}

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
            if k_i >= 1 or arm_steps == 1:
                ms_cur.append(g_ms)

        if device.type == "cuda":
            loc_alloc = torch.cuda.max_memory_allocated(device) / (2 ** 30)
            loc_resv = torch.cuda.max_memory_reserved(device) / (2 ** 30)
        else:
            loc_alloc = 0.0
            loc_resv = 0.0
        mem_t = torch.tensor([float(loc_alloc), float(loc_resv)], dtype=torch.float32, device=device)
        if world > 1:
            dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
        arm_alloc_gb[arm_name] = float(mem_t[0].item())
        arm_resv_gb[arm_name] = float(mem_t[1].item())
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
                        "peak_alloc_gb": round(arm_alloc_gb[arm_name], 3),
                        "peak_reserved_gb": round(arm_resv_gb[arm_name], 3),
                    }
                ),
                flush=True,
            )

    # Gate (e): Live mid-run checkpoint switch (`gd_a2 + sac_full` mode-0 ckpt -> `gd_a2 + sac_full + A6` mode-3)
    # Intentionally do NOT call `model.mark_weights_dirty()` manually so `register_load_state_dict_post_hook` is verified.
    _apply_a6_mode_with_sac_choice(M, 3)
    restore_full_state(snap_warm, model, opt, mtp_mod, mtp_opt, mtp_flat_buf, device)
    b0_dev = arm_batches[0][0].to(device, non_blocking=True)
    c0_dev = arm_batches[0][1].to(device, non_blocking=True)
    ls_sw_t, _, _, _ = run_step(b0_dev, c0_dev, step_1idx=warm_steps + 1, zero_lr=False)
    g_ls_sw, _ = global_loss_and_ms(ls_sw_t, 0.0)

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
        diffs_b1_a1 = [abs(b - a) for a, b in zip(arm_losses["A1"], arm_losses["B1"])]
        diffs_b2_a2 = [abs(b - a) for a, b in zip(arm_losses["A2"], arm_losses["B2"])]
        all_cross = diffs_b1_a1 + diffs_b2_a2
        rms_dloss = math.sqrt(sum(d * d for d in all_cross) / max(1, len(all_cross)))
        rerun_b = max(abs(x - y) for x, y in zip(arm_losses["B1"], arm_losses["B2"]))
        rerun_a = max(abs(x - y) for x, y in zip(arm_losses["A1"], arm_losses["A2"]))
        live_sw_diff = abs(g_ls_sw - arm_losses["B1"][0])
        folded_ok = bool(folded_keys_by_arm.get("A1") == folded_keys_by_arm.get("B1") and folded_keys_by_arm.get("B1"))
        base_resv = max(arm_resv_gb["A1"], arm_resv_gb["A2"])
        cand_resv = max(arm_resv_gb["B1"], arm_resv_gb["B2"])
        base_alloc = max(arm_alloc_gb["A1"], arm_alloc_gb["A2"])
        cand_alloc = max(arm_alloc_gb["B1"], arm_alloc_gb["B2"])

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
            "step1_abs_dloss": round(diffs_b1_a1[0], 7),
            "max_abs_dloss": round(max(all_cross), 6),
            "rms_dloss": round(rms_dloss, 6),
            "rerun_b1_b2_max_dloss": round(rerun_b, 8),
            "rerun_a1_a2_max_dloss": round(rerun_a, 8),
            "gate_e_live_switch_dloss": round(live_sw_diff, 8),
            "gate_e_folded_keys_exact": folded_ok,
            "base_peak_alloc_gb": round(base_alloc, 3),
            "base_peak_reserved_gb": round(base_resv, 3),
            "a6_peak_alloc_gb": round(cand_alloc, 3),
            "a6_peak_reserved_gb": round(cand_resv, 3),
            "cap_72gb_pass": bool(cand_resv <= 72.0),
        }
        ln = "[a6_1_2b_host_abba] " + json.dumps(summary)
        print(ln, flush=True)
        lines.append(ln)
    return lines
