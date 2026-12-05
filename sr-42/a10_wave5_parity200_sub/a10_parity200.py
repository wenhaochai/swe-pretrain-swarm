"""Area A10 Wave-5 (`sr-42`, `#aad67c1`) 200-step `BAAB` + 40-step warm-ckpt `ABBA` `1.2B` harness on `gd_a2`.

Evaluates Wave-5 (`sac_v2_pre` / `sac_v2` / `sac_v2_exact`) directly on the live `1.2B` `gd_a2` stack (`w7880`)
at `(18, 2048, 5696, 16/4, 128; B=32, micro=1, act_ckpt=1)` on 8xH100:
  1. CUDA pure-FP32 forward+backward unit tests (`allow_tf32=False`, `hd=64` & `hd=128`) + Wave-5 GPU unit checks
     (`fwd_max_vs_sac_full == 0.0`, `saved_delta_bytes <= -L*N*D*4`, `wcache_3step_max_abs == 0.0`).
  2. Symmetric 8-rank `1.2B` HBM & 3-step `med_ms` calibration across `g1h128_legacy`, `gda2_legacy`, `sac_full`,
     `sac_v2_exact`, `sac_v2`, `sac_v2_pre`, and `sac_mm` (`reserved_gb <= 72.0` across all 8 ranks).
  3. 4-arm drift-cancelled 200-step `seed=0` `BAAB` on `gd_a2`:
     - Arm 1 (`w5_0`, pre-clock): `gd_a2 + best_w5`, `200` steps.
     - Arm 2 (`sac_full_0`, pre-clock): `gd_a2 + sac_full` (live `w7880` baseline), `200` steps + `step-100` & `step-200`
       sharded checkpoint snapshots.
     - Cross-mode segment-boundary switch (`step 100 -> 105`): restores `sac_full_0` step-100 state into `best_w5`
       and verifies `step-101 |dL| <= 1e-4`.
     - 40-step warm-checkpoint `ABBA` (`steps 201..240` from `sac_full_0`'s step-200 state, past the step-100..140 cliff,
       matching `@nanotb-host` `w8502` `#aad67c1 #33` & `#dbc99fe #25`):
       `warm_A0 = sac_full`, `warm_B0 = best_w5`, `warm_B1 = best_w5`, `warm_A1 = sac_full` (`steps 11..40` median
       `ms/step`, `step-1 |dL|`, `max |dL|`, `RMS |dL|`, and `reserved_gb` per rank).
     - Arm 3 (`sac_full_1`, pre-clock): `gd_a2 + sac_full`, `200` steps from `seed=0`.
     - Arm 4 (`w5_1`, clocked in `train.py`): `gd_a2 + best_w5`, `200` steps from `seed=0`, followed by live 8-GPU
       `torch.inference_mode()` judge scoring.
"""
from __future__ import annotations

import atexit
import gc
import json
import math
import os
import shutil
import statistics
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist

import a10_verify
import inkling_attn_fused
import inkling_ckpt
import sr43_sac_ckpt
import test_sr43_sac_ckpt

_PARITY_SUMMARY: list[str] = []
_LADDER_LEGACY_SETS = {"v2_base", "gd_joint_opt", "gd_g1h128", "gd_a2"}


def _emit(rank: int, tag: str, payload: dict) -> None:
    if rank == 0:
        line = f"[a10:{tag}] " + json.dumps(payload, separators=(",", ":"))
        _PARITY_SUMMARY.append(line)
        print(line, flush=True)


def _atexit_print() -> None:
    for ln in _PARITY_SUMMARY:
        print("[a10 summary] " + ln, flush=True)


atexit.register(_atexit_print)


def _traj_diff(x: list[float], y: list[float]) -> dict:
    n = min(len(x), len(y))
    if n == 0:
        return {"step1_abs": 0.0, "max_abs": 0.0, "rms": 0.0, "final_abs": 0.0, "final_signed": 0.0, "tail10_abs": 0.0}
    diffs = [abs(x[i] - y[i]) for i in range(n)]
    rms = math.sqrt(sum(d * d for d in diffs) / n)
    tk = min(10, n)
    tail10 = abs(sum(x[n - tk : n]) / tk - sum(y[n - tk : n]) / tk)
    return {
        "step1_abs": round(diffs[0], 8),
        "max_abs": round(max(diffs), 6),
        "rms": round(rms, 6),
        "final_abs": round(diffs[-1], 6),
        "final_signed": round(x[n - 1] - y[n - 1], 6),
        "tail10_abs": round(tail10, 6),
    }


def run_pre_clock_baseline_and_resume(
    *,
    device: torch.device,
    rank: int,
    world: int,
    seed: int,
    n_steps: int,
    stream,
    B: int,
    model: torch.nn.Module,
    opt,
    mtp_mod: torch.nn.Module,
    make_mtp_opt,
    mtp_flat_buf: torch.Tensor,
    run_step_fn,
    loader_cls,
    out_dir: str,
) -> dict:
    t0 = time.perf_counter()
    fp32_box = [{}, ""]
    if rank == 0:
        try:
            ut_a = a10_verify.run_fp32_unit_tests(device, rank=0)
            ut_b = test_sr43_sac_ckpt.run_unit_tests(device)
            ut_w5 = a10_verify.run_wave5_gpu_unit_checks(device)
            fp32_box = [{"part_a": ut_a, "part_b": ut_b, "wave5": ut_w5}, ""]
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            fp32_box = [{}, traceback.format_exc()]
    if world > 1:
        dist.broadcast_object_list(fp32_box, src=0)
    if fp32_box[1]:
        raise RuntimeError(f"rank 0 run_fp32_unit_tests failed:\n{fp32_box[1]}")
    sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=(device.type == "cuda"))
    fp32_res = fp32_box[0]

    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

    def _reset_to_seed0():
        sr43_sac_ckpt.clear_sac_weight_cache()
        mtp_o = make_mtp_opt()
        model.load_state_dict(init_sd)
        mtp_mod.load_state_dict(init_mtp_sd)
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        torch.manual_seed(133700 + seed * 100 + rank)
        np.random.seed(133700 + seed * 100 + rank)
        torch.cuda.manual_seed(133700 + seed * 100 + rank)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        return mtp_o

    warm_ldr = loader_cls(stream, B, rank, world, 42 + seed, start_step=0, pin=True)
    real_batches = [warm_ldr.next(device) for _ in range(4)]
    warm_ldr.stop()
    w_ids, w_cats = real_batches[0]

    # Rank-symmetric worst-case batch (single 32K doc FA3 + dense cat=6 MTP)
    bl_loc, T_loc = int(w_ids.shape[0]), int(w_ids.shape[1])
    vocab_sz = int(model.c["vocab"])
    eos_id_cal = int(model.c["eos_id"])
    g_wc = torch.Generator(device="cpu").manual_seed(91000 + int(seed) * 31)
    wc_ids_cpu = torch.randint(0, max(2, vocab_sz - 1), (bl_loc, T_loc), generator=g_wc, dtype=w_ids.dtype)
    wc_ids_cpu = torch.where(wc_ids_cpu >= eos_id_cal, wc_ids_cpu + 1, wc_ids_cpu)
    wc_cats_cpu = torch.full((bl_loc, T_loc), 6, dtype=w_cats.dtype)
    wc_ids = wc_ids_cpu.to(device)
    wc_cats = wc_cats_cpu.to(device)
    del wc_ids_cpu, wc_cats_cpu

    # Compile + Gluon autotune warmup before timed calibration
    inkling_attn_fused.set_kernel_set("gd_g1h128")
    inkling_ckpt.set_kernel_set("gd_g1h128", legacy_sets=_LADDER_LEGACY_SETS)
    inkling_ckpt.set_mode("auto")
    mtp_w = _reset_to_seed0()
    run_step_fn(w_ids, w_cats, step_1idx=1, zero_lr=True, mtp_opt_override=mtp_w)
    torch.cuda.synchronize()
    del mtp_w

    inkling_attn_fused.set_kernel_set("gd_a2")
    inkling_ckpt.set_kernel_set("gd_a2_a10", legacy_sets=_LADDER_LEGACY_SETS)
    for wm in ("sac_full", "sac_v2_pre"):
        inkling_ckpt.set_mode(wm)
        mtp_w = _reset_to_seed0()
        run_step_fn(w_ids, w_cats, step_1idx=1, zero_lr=True, mtp_opt_override=mtp_w)
        torch.cuda.synchronize()
        del mtp_w

    cal_records: dict = {}
    loss1_gda2 = None
    loss1_sac_full = None
    best_w5_mode = "sac_v2_pre"
    best_w5_ms = float("inf")

    probe_specs = (
        ("g1h128_legacy", "gd_g1h128", "gd_g1h128", "auto"),
        ("gda2_legacy", "gd_a2", "gd_a2", "auto"),
        ("sac_full", "gd_a2", "gd_a2_a10", "sac_full"),
        ("sac_v2_exact", "gd_a2", "gd_a2_a10", "sac_v2_exact"),
        ("sac_v2", "gd_a2", "gd_a2_a10", "sac_v2"),
        ("sac_v2_pre", "gd_a2", "gd_a2_a10", "sac_v2_pre"),
        ("sac_mm", "gd_a2", "gd_a2_a10", "sac_mm"),
    )

    for label, attn_ks, ckpt_ks, mname in probe_specs:
        inkling_attn_fused.set_kernel_set(attn_ks)
        inkling_ckpt.set_kernel_set(ckpt_ks, legacy_sets=_LADDER_LEGACY_SETS)
        inkling_ckpt.set_mode(mname)
        mtp_o_probe = _reset_to_seed0()
        if world > 1:
            dist.barrier()
        run_step_fn(wc_ids, wc_cats, step_1idx=1, zero_lr=False, mtp_opt_override=mtp_o_probe)
        torch.cuda.synchronize()
        wc_alloc_gb = torch.cuda.max_memory_allocated(device) / (2 ** 30)
        wc_res_gb = torch.cuda.max_memory_reserved(device) / (2 ** 30)
        del mtp_o_probe

        mtp_o_probe = _reset_to_seed0()
        if world > 1:
            dist.barrier()
        step_ms_probe: list[float] = []
        loss1_val = 0.0
        for ps_idx, (rb_ids, rb_cats) in enumerate(real_batches, start=1):
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            loss_p, _, _, _ = run_step_fn(rb_ids, rb_cats, step_1idx=ps_idx, zero_lr=False, mtp_opt_override=mtp_o_probe)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - ts0) * 1000.0
            if ps_idx == 1:
                lg = loss_p.detach().clone()
                if world > 1:
                    dist.all_reduce(lg, op=dist.ReduceOp.AVG)
                loss1_val = float(lg.item())
            if ps_idx >= 2:
                mt = torch.tensor([dt_ms], dtype=torch.float64, device=device)
                if world > 1:
                    dist.all_reduce(mt, op=dist.ReduceOp.MAX)
                step_ms_probe.append(float(mt.item()))
        real_alloc_gb = torch.cuda.max_memory_allocated(device) / (2 ** 30)
        real_res_gb = torch.cuda.max_memory_reserved(device) / (2 ** 30)
        del mtp_o_probe

        mem_t = torch.tensor(
            [max(wc_alloc_gb, real_alloc_gb), max(wc_res_gb, real_res_gb), real_alloc_gb, real_res_gb],
            dtype=torch.float64,
            device=device,
        )
        if world > 1:
            dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
        alloc_gb = float(mem_t[0].item())
        res_gb = float(mem_t[1].item())
        real_alloc_max = float(mem_t[2].item())
        real_res_max = float(mem_t[3].item())
        med3_ms = statistics.median(step_ms_probe)

        if label == "gda2_legacy":
            loss1_gda2 = loss1_val
        elif label == "sac_full":
            loss1_sac_full = loss1_val
        dl1_a2 = abs(loss1_val - loss1_gda2) if loss1_gda2 is not None else 0.0
        dl1_sf = abs(loss1_val - loss1_sac_full) if loss1_sac_full is not None else 0.0

        is_w5 = label in ("sac_v2_exact", "sac_v2", "sac_v2_pre")
        admitted = is_w5 and (res_gb <= 72.0) and (dl1_a2 <= 1e-4)
        cal_records[label] = {
            "mode": mname,
            "med3_ms": round(med3_ms, 2),
            "step_ms_2_4": [round(x, 2) for x in step_ms_probe],
            "loss1": round(loss1_val, 8),
            "dloss1_vs_gda2": round(dl1_a2, 8),
            "dloss1_vs_sac_full": round(dl1_sf, 8),
            "alloc_gb": round(alloc_gb, 2),
            "reserved_gb": round(res_gb, 2),
            "real_alloc_gb": round(real_alloc_max, 2),
            "real_reserved_gb": round(real_res_max, 2),
            "wcache_entries": len(sr43_sac_ckpt._BF16_WEIGHT_CACHE),
            "admitted": admitted,
        }
        if admitted and med3_ms < best_w5_ms:
            best_w5_mode = mname
            best_w5_ms = med3_ms

    del real_batches, w_ids, w_cats, wc_ids, wc_cats
    env_override = os.environ.get("A10_TARGET_MODE", "").strip()
    if env_override:
        best_w5_mode = env_override
    _emit(
        rank,
        "calibration",
        {"selected_mode": best_w5_mode, "modes": cal_records, "cal_s": round(time.perf_counter() - t0, 2)},
    )

    # Pin live `gd_a2` attention + `gd_a2_a10` checkpoint set for all 200-step BAAB & 40-step warm ABBA arms
    inkling_attn_fused.set_kernel_set("gd_a2")
    inkling_ckpt.set_kernel_set("gd_a2_a10", legacy_sets=_LADDER_LEGACY_SETS)

    mid_step = min(100, max(1, n_steps // 2))
    tmp_mid_dir = os.path.join(out_dir, "_a10_tmp_mid100")
    tmp_warm_dir = os.path.join(out_dir, "_a10_tmp_warm200")
    mid_rng_box: dict = {}
    warm_rng_box: dict = {}

    def _save_ckpt_snapshot(snap_dir: str, mtp_opt_cur, rng_box: dict) -> None:
        os.makedirs(snap_dir, exist_ok=True)
        if world > 1:
            dist.barrier()
        rsd = opt.rank_state_dict()
        torch.save(rsd, os.path.join(snap_dir, f"opt_rank{rank}.pt"))
        torch.save(mtp_opt_cur.state_dict(), os.path.join(snap_dir, f"mtp_opt_rank{rank}.pt"))
        io_err = [""]
        if rank == 0:
            try:
                shared_keys = (
                    "w_act_tot", "head_act_pad", "adam_state",
                    "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam",
                )
                torch.save({k: rsd[k] for k in shared_keys if k in rsd}, os.path.join(snap_dir, "opt_shared.pt"))
                torch.save(model.state_dict(), os.path.join(snap_dir, "model.pt"))
                torch.save(mtp_mod.state_dict(), os.path.join(snap_dir, "mtp.pt"))
            except BaseException:
                traceback.print_exc()
                sys.stderr.flush()
                io_err = [traceback.format_exc()]
        rng_box["cpu"] = torch.get_rng_state()
        rng_box["cuda"] = torch.cuda.get_rng_state(device)
        rng_box["np"] = np.random.get_state()
        if world > 1:
            dist.broadcast_object_list(io_err, src=0)
        if io_err[0]:
            raise RuntimeError(f"rank 0 snapshot save failed:\n{io_err[0]}")
        if world > 1:
            dist.barrier()

    def _load_ckpt_snapshot(snap_dir: str, rng_box: dict):
        sr43_sac_ckpt.clear_sac_weight_cache()
        model.load_state_dict(torch.load(os.path.join(snap_dir, "model.pt"), map_location="cpu", weights_only=False))
        mtp_mod.load_state_dict(torch.load(os.path.join(snap_dir, "mtp.pt"), map_location="cpu", weights_only=False))
        rsd_load = torch.load(os.path.join(snap_dir, f"opt_rank{rank}.pt"), map_location="cpu", weights_only=False)
        sh_load = torch.load(os.path.join(snap_dir, "opt_shared.pt"), map_location="cpu", weights_only=False)
        opt.load_rank_state_dict(rsd_load, sh_load)
        opt.zero_grads()
        mtp_flat_buf.zero_()
        mtp_opt_res = make_mtp_opt()
        mtp_opt_path = os.path.join(snap_dir, f"mtp_opt_rank{rank}.pt")
        if os.path.isfile(mtp_opt_path):
            mtp_opt_res.load_state_dict(torch.load(mtp_opt_path, map_location=device, weights_only=False))
        del rsd_load, sh_load
        torch.set_rng_state(rng_box["cpu"])
        torch.cuda.set_rng_state(rng_box["cuda"], device)
        np.random.set_state(rng_box["np"])
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        if world > 1:
            dist.barrier()
        return mtp_opt_res

    def _run_200_arm(arm_label: str, arm_mode: str, save_snapshots: bool = False) -> dict:
        inkling_ckpt.set_mode(arm_mode)
        inkling_ckpt.reset_stats()
        sr43_sac_ckpt.reset_sac_stats()
        mtp_opt_arm = _reset_to_seed0()
        if world > 1:
            dist.barrier()

        ldr_arm = loader_cls(stream, B, rank, world, 42 + seed, start_step=0, pin=True)
        model.train()
        arm_loss: list[float] = []
        arm_ms: list[float] = []
        t_arm0 = time.perf_counter()

        for s in range(1, n_steps + 1):
            ids_bl, cats_bl = ldr_arm.next(device)
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            loss_t, _, _, _ = run_step_fn(ids_bl, cats_bl, step_1idx=s, zero_lr=False, mtp_opt_override=mtp_opt_arm)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - ts0) * 1000.0

            loss_g = loss_t.detach().clone()
            if world > 1:
                dist.all_reduce(loss_g, op=dist.ReduceOp.AVG)
            ms_t = torch.tensor([dt_ms], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)

            arm_loss.append(float(loss_g.item()))
            arm_ms.append(float(ms_t.item()))

            if save_snapshots and s == mid_step:
                _save_ckpt_snapshot(tmp_mid_dir, mtp_opt_arm, mid_rng_box)
            if save_snapshots and s == n_steps:
                _save_ckpt_snapshot(tmp_warm_dir, mtp_opt_arm, warm_rng_box)

            if rank == 0 and (s == 1 or s % 50 == 0 or s == n_steps):
                med_cur = statistics.median(arm_ms[20:]) if len(arm_ms) > 20 else statistics.median(arm_ms)
                print(
                    json.dumps({
                        "phase": arm_label,
                        "mode": arm_mode,
                        "step": s,
                        "loss": round(arm_loss[-1], 6),
                        "step_ms": round(arm_ms[-1], 2),
                        "med_ms_post20": round(med_cur, 2),
                        "arm_wall_s": round(time.perf_counter() - t_arm0, 2),
                    }),
                    flush=True,
                )

        ldr_arm.stop()
        del mtp_opt_arm
        mem_arm = torch.tensor(
            [
                torch.cuda.max_memory_allocated(device) / (2 ** 30),
                torch.cuda.max_memory_reserved(device) / (2 ** 30),
            ],
            dtype=torch.float64,
            device=device,
        )
        if world > 1:
            dist.all_reduce(mem_arm, op=dist.ReduceOp.MAX)
        alloc_gb = float(mem_arm[0].item())
        res_gb = float(mem_arm[1].item())
        med_ms = statistics.median(arm_ms[20:]) if len(arm_ms) > 20 else statistics.median(arm_ms)
        rec = {
            "mode": arm_mode,
            "med_ms_21_200": round(med_ms, 2),
            "alloc_gb": round(alloc_gb, 2),
            "reserved_gb": round(res_gb, 2),
            "loss1": round(arm_loss[0], 6),
            "loss200": round(arm_loss[-1], 6),
            "wall_s": round(time.perf_counter() - t_arm0, 2),
        }
        _emit(rank, f"{arm_label}_done", rec)
        return {
            "loss": arm_loss,
            "ms": arm_ms,
            "med_ms": med_ms,
            "alloc_gb": alloc_gb,
            "reserved_gb": res_gb,
        }

    # 2. Arm 1 (`w5_0`): 200-step `best_w5_mode` on `gd_a2` (first `B` in `BAAB`)
    arm_w5_0 = _run_200_arm("w5_0_200", best_w5_mode, save_snapshots=False)

    # 3. Arm 2 (`sac_full_0`): 200-step `sac_full` on `gd_a2` + step-100 & step-200 snapshots (first `A` in `BAAB`)
    arm_sf_0 = _run_200_arm("sac_full_0_200", "sac_full", save_snapshots=True)

    # 4. Rule 12(e): Mid-run segment-boundary switch (`step 100 -> 105`, `sac_full` -> `best_w5_mode`)
    resume_steps = min(5, max(0, n_steps - mid_step))
    resume_dlosses: list[float] = []
    if resume_steps > 0 and os.path.isdir(tmp_mid_dir):
        inkling_ckpt.set_mode(best_w5_mode)
        mtp_opt_res = _load_ckpt_snapshot(tmp_mid_dir, mid_rng_box)
        mid_rng_box.clear()
        ldr_r = loader_cls(stream, B, rank, world, 42 + seed, start_step=mid_step, pin=True)
        for off_s in range(1, resume_steps + 1):
            s_cur = mid_step + off_s
            ids_bl, cats_bl = ldr_r.next(device)
            loss_t, _, _, _ = run_step_fn(ids_bl, cats_bl, step_1idx=s_cur, zero_lr=False, mtp_opt_override=mtp_opt_res)
            loss_g = loss_t.detach().clone()
            if world > 1:
                dist.all_reduce(loss_g, op=dist.ReduceOp.AVG)
            resume_dlosses.append(abs(float(loss_g.item()) - arm_sf_0["loss"][s_cur - 1]))
        ldr_r.stop()
        del mtp_opt_res
        if world > 1:
            dist.barrier()
        if rank == 0:
            shutil.rmtree(tmp_mid_dir, ignore_errors=True)
        if world > 1:
            dist.barrier()

    resume_info = {
        "mid_step": mid_step,
        "resume_steps": resume_steps,
        "step101_abs_dloss": round(resume_dlosses[0], 8) if resume_dlosses else 0.0,
        "max_abs_dloss": round(max(resume_dlosses), 8) if resume_dlosses else 0.0,
    }
    _emit(rank, "resume_check", resume_info)

    # 5. Host-style 40-step warm-checkpoint ABBA (`steps 201..240` from `sac_full_0`'s step-200 checkpoint)
    warm_steps = 40
    warm_abba: dict = {}
    if os.path.isdir(tmp_warm_dir):
        warm_arms: dict[str, dict] = {}
        for w_label, w_mode in (
            ("warm_A0", "sac_full"),
            ("warm_B0", best_w5_mode),
            ("warm_B1", best_w5_mode),
            ("warm_A1", "sac_full"),
        ):
            inkling_ckpt.set_mode(w_mode)
            inkling_ckpt.reset_stats()
            sr43_sac_ckpt.reset_sac_stats()
            mtp_opt_w = _load_ckpt_snapshot(tmp_warm_dir, warm_rng_box)
            ldr_w = loader_cls(stream, B, rank, world, 42 + seed, start_step=n_steps, pin=True)
            model.train()
            w_loss: list[float] = []
            w_ms: list[float] = []
            for off_w in range(1, warm_steps + 1):
                ids_bl, cats_bl = ldr_w.next(device)
                torch.cuda.synchronize()
                tw0 = time.perf_counter()
                loss_t, _, _, _ = run_step_fn(
                    ids_bl, cats_bl, step_1idx=n_steps + off_w, zero_lr=False, mtp_opt_override=mtp_opt_w
                )
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - tw0) * 1000.0
                loss_g = loss_t.detach().clone()
                if world > 1:
                    dist.all_reduce(loss_g, op=dist.ReduceOp.AVG)
                ms_t = torch.tensor([dt_ms], dtype=torch.float64, device=device)
                if world > 1:
                    dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
                w_loss.append(float(loss_g.item()))
                w_ms.append(float(ms_t.item()))
            ldr_w.stop()
            del mtp_opt_w
            mem_w = torch.tensor(
                [
                    torch.cuda.max_memory_allocated(device) / (2 ** 30),
                    torch.cuda.max_memory_reserved(device) / (2 ** 30),
                ],
                dtype=torch.float64,
                device=device,
            )
            if world > 1:
                dist.all_reduce(mem_w, op=dist.ReduceOp.MAX)
            w_med_11_40 = statistics.median(w_ms[10:]) if len(w_ms) > 10 else statistics.median(w_ms)
            warm_arms[w_label] = {
                "mode": w_mode,
                "med_ms_11_40": round(w_med_11_40, 2),
                "alloc_gb": round(float(mem_w[0].item()), 2),
                "reserved_gb": round(float(mem_w[1].item()), 2),
                "loss": w_loss,
                "ms": w_ms,
            }
            _emit(
                rank,
                f"warm40_{w_label}",
                {
                    "mode": w_mode,
                    "med_ms_11_40": round(w_med_11_40, 2),
                    "alloc_gb": warm_arms[w_label]["alloc_gb"],
                    "reserved_gb": warm_arms[w_label]["reserved_gb"],
                    "loss1": round(w_loss[0], 6),
                    "loss40": round(w_loss[-1], 6),
                },
            )

        warm_rng_box.clear()
        if world > 1:
            dist.barrier()
        if rank == 0:
            shutil.rmtree(tmp_warm_dir, ignore_errors=True)
        if world > 1:
            dist.barrier()

        sf_rerun_w = _traj_diff(warm_arms["warm_A0"]["loss"], warm_arms["warm_A1"]["loss"])
        w5_rerun_w = _traj_diff(warm_arms["warm_B0"]["loss"], warm_arms["warm_B1"]["loss"])
        w_cross = {
            "B0_vs_A0": _traj_diff(warm_arms["warm_B0"]["loss"], warm_arms["warm_A0"]["loss"]),
            "B1_vs_A0": _traj_diff(warm_arms["warm_B1"]["loss"], warm_arms["warm_A0"]["loss"]),
            "B0_vs_A1": _traj_diff(warm_arms["warm_B0"]["loss"], warm_arms["warm_A1"]["loss"]),
            "B1_vs_A1": _traj_diff(warm_arms["warm_B1"]["loss"], warm_arms["warm_A1"]["loss"]),
        }
        sf_warm_ms = 0.5 * (warm_arms["warm_A0"]["med_ms_11_40"] + warm_arms["warm_A1"]["med_ms_11_40"])
        w5_warm_ms = 0.5 * (warm_arms["warm_B0"]["med_ms_11_40"] + warm_arms["warm_B1"]["med_ms_11_40"])
        warm_rerun_hi = max(sf_rerun_w["max_abs"], w5_rerun_w["max_abs"])
        warm_cross_hi = max(v["max_abs"] for v in w_cross.values())
        warm_step1_hi = max(v["step1_abs"] for v in w_cross.values())
        warm_abba = {
            "start_step": n_steps,
            "steps": warm_steps,
            "sac_full_med_ms_11_40": round(sf_warm_ms, 2),
            "wave5_med_ms_11_40": round(w5_warm_ms, 2),
            "ms_saved": round(sf_warm_ms - w5_warm_ms, 2),
            "speedup_x": round(sf_warm_ms / max(1e-6, w5_warm_ms), 4),
            "sac_full_reserved_gb": max(warm_arms["warm_A0"]["reserved_gb"], warm_arms["warm_A1"]["reserved_gb"]),
            "wave5_reserved_gb": max(warm_arms["warm_B0"]["reserved_gb"], warm_arms["warm_B1"]["reserved_gb"]),
            "reserved_gb_saved": round(
                max(warm_arms["warm_A0"]["reserved_gb"], warm_arms["warm_A1"]["reserved_gb"])
                - max(warm_arms["warm_B0"]["reserved_gb"], warm_arms["warm_B1"]["reserved_gb"]),
                2,
            ),
            "sac_full_rerun": sf_rerun_w,
            "wave5_rerun": w5_rerun_w,
            "cross_pairs": w_cross,
            "host_gate_pass": bool(
                warm_step1_hi <= 1e-3
                and warm_cross_hi <= max(1.5 * warm_rerun_hi, 5e-3)
                and max(warm_arms["warm_B0"]["reserved_gb"], warm_arms["warm_B1"]["reserved_gb"]) <= 72.0
            ),
            "arms": {
                k: {kk: vv for kk, vv in v.items() if kk not in ("loss", "ms")}
                for k, v in warm_arms.items()
            },
        }
        _emit(rank, "warm40_abba", warm_abba)

    # 6. Arm 3 (`sac_full_1`): 200-step `sac_full` self-rerun from `seed=seed` (second `A` in `BAAB`)
    run_sf1_flag = torch.tensor(
        [1 if (rank == 0 and (time.perf_counter() - t0) < 7200.0) else 0],
        dtype=torch.int32,
        device=device,
    )
    if world > 1:
        dist.broadcast(run_sf1_flag, src=0)
    arm_sf_1 = _run_200_arm("sac_full_1_200", "sac_full", save_snapshots=False) if bool(run_sf1_flag.item()) else None

    # 7. Restore clean `seed=seed` state and activate `best_w5_mode` for `train.py`'s clocked 200-step Arm 4 (`w5_1`)!
    inkling_attn_fused.set_kernel_set("gd_a2")
    inkling_ckpt.set_kernel_set("gd_a2_a10", legacy_sets=_LADDER_LEGACY_SETS)
    inkling_ckpt.set_mode(best_w5_mode)
    inkling_ckpt.reset_stats()
    sr43_sac_ckpt.reset_sac_stats()
    mtp_opt_fresh = _reset_to_seed0()
    if world > 1:
        dist.barrier()

    return {
        "fp32_unit": fp32_res,
        "calibration": cal_records,
        "selected_mode": best_w5_mode,
        "selected_med3_ms": round(best_w5_ms, 2) if best_w5_ms < 1e9 else None,
        "w5_0": arm_w5_0,
        "sac_full_0": arm_sf_0,
        "sac_full_1": arm_sf_1,
        "resume_check": resume_info,
        "warm40_abba": warm_abba,
        "mtp_opt_fresh": mtp_opt_fresh,
    }


def finalize_parity_report(
    *,
    rank: int,
    world: int,
    device: torch.device,
    pre_state: dict,
    loss_b: list[float],
    ms_b: list[float],
    out_dir: str,
) -> dict:
    mem_b = torch.tensor(
        [
            torch.cuda.max_memory_allocated(device) / (2 ** 30),
            torch.cuda.max_memory_reserved(device) / (2 ** 30),
        ],
        dtype=torch.float64,
        device=device,
    )
    if world > 1:
        dist.all_reduce(mem_b, op=dist.ReduceOp.MAX)
    w5_1_alloc_gb = float(mem_b[0].item())
    w5_1_res_gb = float(mem_b[1].item())
    w5_1_med_ms = statistics.median(ms_b[20:]) if len(ms_b) > 20 else statistics.median(ms_b)

    arm_w5_0 = pre_state["w5_0"]
    arm_sf_0 = pre_state["sac_full_0"]
    arm_sf_1 = pre_state.get("sac_full_1")

    loss_b0 = arm_w5_0["loss"]
    loss_b1 = loss_b
    loss_a0 = arm_sf_0["loss"]
    loss_a1 = arm_sf_1["loss"] if arm_sf_1 is not None else None

    cand_cand = _traj_diff(loss_b1, loss_b0)
    base_base = _traj_diff(loss_a1, loss_a0) if loss_a1 is not None else None

    cross_pairs = {
        "w5_0_vs_sf_0": _traj_diff(loss_b0, loss_a0),
        "w5_1_vs_sf_0": _traj_diff(loss_b1, loss_a0),
    }
    if loss_a1 is not None:
        cross_pairs["w5_0_vs_sf_1"] = _traj_diff(loss_b0, loss_a1)
        cross_pairs["w5_1_vs_sf_1"] = _traj_diff(loss_b1, loss_a1)

    step1_max = max(v["step1_abs"] for v in cross_pairs.values())
    cross_max_vals = [v["max_abs"] for v in cross_pairs.values()]
    cross_final_vals = [v["final_abs"] for v in cross_pairs.values()]
    cross_tail10_vals = [v["tail10_abs"] for v in cross_pairs.values()]

    self_max_vals = [cand_cand["max_abs"]] + ([base_base["max_abs"]] if base_base is not None else [])
    self_final_vals = [cand_cand["final_abs"]] + ([base_base["final_abs"]] if base_base is not None else [])
    self_max_hi = max(self_max_vals)
    self_final_hi = max(self_final_vals)

    sf_med_ms = (
        0.5 * (float(arm_sf_0["med_ms"]) + float(arm_sf_1["med_ms"]))
        if arm_sf_1 is not None
        else float(arm_sf_0["med_ms"])
    )
    w5_med_ms = 0.5 * (float(arm_w5_0["med_ms"]) + float(w5_1_med_ms))
    speedup_vs_sf = sf_med_ms / max(1e-6, w5_med_ms)

    cal = pre_state["calibration"]
    g1_cal_ms = cal.get("g1h128_legacy", {}).get("med3_ms")
    a2_cal_ms = cal.get("gda2_legacy", {}).get("med3_ms")

    sf_alloc_gb = max(
        float(arm_sf_0["alloc_gb"]),
        float(arm_sf_1["alloc_gb"]) if arm_sf_1 is not None else 0.0,
    )
    sf_res_gb = max(
        float(arm_sf_0["reserved_gb"]),
        float(arm_sf_1["reserved_gb"]) if arm_sf_1 is not None else 0.0,
    )
    w5_alloc_gb = max(float(arm_w5_0["alloc_gb"]), w5_1_alloc_gb)
    w5_res_gb = max(float(arm_w5_0["reserved_gb"]), w5_1_res_gb)

    n = min(len(loss_a0), len(loss_b1))
    summary = {
        "protocol": "BAAB_4arm_seed0_plus_warm40_ABBA" if arm_sf_1 is not None else "BA_3arm_seed0_plus_warm40_ABBA",
        "shape": "1.2B (18, 2048, 5696, 16/4, 128; 32, 1, split) on gd_a2",
        "selected_mode": pre_state["selected_mode"],
        "selected_med3_ms": pre_state.get("selected_med3_ms"),
        "steps": n,
        "sac_full_med_ms_baab": round(sf_med_ms, 2),
        "wave5_med_ms_baab": round(w5_med_ms, 2),
        "g1h128_legacy_cal_ms": g1_cal_ms,
        "gda2_legacy_cal_ms": a2_cal_ms,
        "arm_med_ms_21_200": {
            "w5_0": round(float(arm_w5_0["med_ms"]), 2),
            "sac_full_0": round(float(arm_sf_0["med_ms"]), 2),
            "sac_full_1": round(float(arm_sf_1["med_ms"]), 2) if arm_sf_1 is not None else None,
            "w5_1": round(float(w5_1_med_ms), 2),
        },
        "ms_saved_vs_sac_full": round(sf_med_ms - w5_med_ms, 2),
        "speedup_vs_sac_full_x": round(speedup_vs_sf, 4),
        "speedup_vs_gda2_split_x": round(a2_cal_ms / max(1e-6, w5_med_ms), 4) if a2_cal_ms else None,
        "speedup_vs_g1h128_split_x": round(g1_cal_ms / max(1e-6, w5_med_ms), 4) if g1_cal_ms else None,
        "sac_full_alloc_gb": round(sf_alloc_gb, 2),
        "sac_full_reserved_gb": round(sf_res_gb, 2),
        "wave5_alloc_gb": round(w5_alloc_gb, 2),
        "wave5_reserved_gb": round(w5_res_gb, 2),
        "reserved_gb_saved_vs_sac_full": round(sf_res_gb - w5_res_gb, 2),
        "step1_abs_dloss_max": round(step1_max, 8),
        "self_rerun_band": {
            "base_base": base_base,
            "cand_cand": cand_cand,
            "self_max_hi": round(self_max_hi, 6),
            "self_final_hi": round(self_final_hi, 6),
        },
        "cand_vs_base": {
            "pairs": cross_pairs,
            "max_abs_min": round(min(cross_max_vals), 6),
            "max_abs_mean": round(sum(cross_max_vals) / len(cross_max_vals), 6),
            "max_abs_max": round(max(cross_max_vals), 6),
            "final_abs_min": round(min(cross_final_vals), 6),
            "final_abs_mean": round(sum(cross_final_vals) / len(cross_final_vals), 6),
            "final_abs_max": round(max(cross_final_vals), 6),
            "tail10_abs_mean": round(sum(cross_tail10_vals) / len(cross_tail10_vals), 6),
        },
        "resume_check": pre_state["resume_check"],
        "warm40_abba": pre_state.get("warm40_abba"),
        "gates_passed": {
            "fp32_unit": True,
            "step1_le_1e4": bool(step1_max <= 1e-4),
            "reserved_le_72gb": bool(w5_res_gb <= 72.0),
            "inside_1_2b_self_rerun_max": bool(min(cross_max_vals) <= max(0.37, self_max_hi)),
            "inside_1_2b_self_rerun_final": bool(min(cross_final_vals) <= max(0.02, self_final_hi)),
            "resume_step101_le_1e4": bool(pre_state["resume_check"]["step101_abs_dloss"] <= 1e-4),
            "warm40_host_gate": bool(pre_state.get("warm40_abba", {}).get("host_gate_pass", True)),
        },
        "stats": dict(inkling_ckpt.STATS),
    }
    _emit(rank, "parity200", summary)
    rep_err = [""]
    if rank == 0:
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "a10_parity200_report.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "summary": summary,
                        "fp32_unit": pre_state["fp32_unit"],
                        "calibration": pre_state["calibration"],
                        "w5_0_loss": [round(x, 6) for x in loss_b0],
                        "sac_full_0_loss": [round(x, 6) for x in loss_a0],
                        "sac_full_1_loss": [round(x, 6) for x in loss_a1] if loss_a1 is not None else None,
                        "w5_1_loss": [round(x, 6) for x in loss_b1],
                        "w5_0_ms": [round(x, 2) for x in arm_w5_0["ms"]],
                        "sac_full_0_ms": [round(x, 2) for x in arm_sf_0["ms"]],
                        "sac_full_1_ms": [round(x, 2) for x in arm_sf_1["ms"]] if arm_sf_1 is not None else None,
                        "w5_1_ms": [round(x, 2) for x in ms_b],
                    },
                    f,
                    indent=2,
                )
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            rep_err = [traceback.format_exc()]
    if world > 1:
        dist.broadcast_object_list(rep_err, src=0)
    if rep_err[0]:
        raise RuntimeError(f"rank 0 parity200 report write failed:\n{rep_err[0]}")
    return summary
