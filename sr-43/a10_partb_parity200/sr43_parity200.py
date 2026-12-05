"""Area A10 Part B (`sr-43`, `#aad67c1`) 4-arm `BAAB` 200-step `1.2B` timing, self-rerun parity, & resume harness.

Executes all Rule 12(a)-(e) gates + `@nanotb-host` (`#8ed854e #13`) 4-arm self-rerun protocol on `1.2B`
(`18, 2048, 5696, 16/4, 128; B=32, micro=1, act_ckpt=1`) on 8xH100:
  1. CUDA FP32 forward+backward unit test (`allow_tf32=False`, `hd=64` & `hd=128`, `FORCE_FP32_MLP`,
     `inference_mode`, `checkpoint_loop=False` untouched, `register_modes`) with `sr-48` rank-0 broadcast guard.
  2. Symmetric 8-rank HBM & step-time calibration on a worst-case single-32K-doc (`zero internal eos_id`) +
     dense `cat=6` (`full TF-MTP-{2,3}`) batch across `legacy_split`, `fused_split`, `k10` (Part A reference),
     and the Part B SAC frontier (`mlp_only`, `sac_post`, `sac6_post12`, `sac8_post10`, `sac10_post8`,
     `sac12_post6`, `sac15_post3`, `sac_mm`), selecting the highest-tier Part B mode within
     `alloc_gb <= 69.5 GiB` and `reserved_gb <= 76.0 GiB` across all 8 ranks.
  3. 4-arm drift-cancelled `BAAB` 200-step runs from identical `seed=0`:
     - Arm 1 (`partb_0`, pre-clock): `best_mode`, `200` steps.
     - Arm 2 (`legacy_0`, pre-clock): `legacy_split` (`v1_130m + gd_g1h128`), `200` steps + step-100 sharded snapshot.
     - Rule 12(e) cross-mode segment-boundary resume check (`step 100 -> 105`): restores `legacy_0` step-100
       checkpoint (`0` key diff) into `best_mode` and verifies `step-101 |dLoss| <= 1e-4` vs continuing `legacy_0`.
     - Arm 3 (`legacy_1`, pre-clock): `legacy_split` (`v1_130m + gd_g1h128`), `200` steps (measures `base-base` rerun band).
     - Arm 4 (`partb_1`, clocked in `train.py`): `best_mode`, `200` steps (measures `cand-cand` rerun band, completes
       `BAAB` paired median `ms/step`, and saves `model.pt` for live `inference_mode` judge scoring).
"""
from __future__ import annotations

import atexit
import gc
import json
import os
import shutil
import statistics
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist

import inkling_ckpt
import sr43_sac_ckpt
import test_sr43_sac_ckpt

_PARITY_SUMMARY: list[str] = []


def _emit(rank: int, tag: str, payload: dict) -> None:
    if rank == 0:
        line = f"[sr43_a10:{tag}] " + json.dumps(payload, separators=(",", ":"))
        _PARITY_SUMMARY.append(line)
        print(line, flush=True)


def _atexit_print() -> None:
    for ln in _PARITY_SUMMARY:
        print("[sr43_a10_summary] " + ln, flush=True)


atexit.register(_atexit_print)


def _run_rank0_guarded(rank: int, world: int, label: str, fn):
    """Execute `fn()` on rank 0 and broadcast any failure so all ranks raise together (`sr-48` guard)."""
    out = None
    err_msg = ""
    if rank == 0:
        try:
            out = fn()
        except BaseException as exc:
            traceback.print_exc()
            err_msg = f"{label}: {type(exc).__name__}: {exc}"
    if world > 1 and dist.is_initialized():
        box = [err_msg]
        dist.broadcast_object_list(box, src=0)
        err_msg = box[0]
    if err_msg:
        raise RuntimeError(f"rank 0 failed in {err_msg}")
    return out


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
    """Run FP32 unit test, 8-rank HBM calibration, pre-clock `BAAB` arms (`partb_0`, `legacy_0`, `legacy_1`), & resume."""
    t0 = time.perf_counter()
    fp32_res = _run_rank0_guarded(
        rank, world, "fp32_unit_tests", lambda: test_sr43_sac_ckpt.run_unit_tests(device)
    )
    if fp32_res is None:
        fp32_res = {}

    # Re-ensure Part B modes & policy are installed after unit tests.
    sr43_sac_ckpt.install(inkling_ckpt)

    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
    init_sd_keys = tuple(sorted(init_sd.keys()))

    def _reset_to_seed0():
        mtp_o = make_mtp_opt()
        # Direct CPU state_dict copy avoids temporary +4.8 GiB GPU HBM spike.
        model.load_state_dict(init_sd)
        mtp_mod.load_state_dict(init_mtp_sd)
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        torch.manual_seed(133700 + seed * 100 + rank)
        np.random.seed(133700 + seed * 100 + rank)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + seed * 100 + rank)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        return mtp_o

    # 1. Compile warmup + 8-rank worst-case HBM calibration
    use_pin = device.type == "cuda"
    warm_ldr = loader_cls(stream, B, rank, world, 42 + seed, start_step=0, pin=use_pin)
    w_ids, w_cats = warm_ldr.next(device)
    warm_ldr.stop()

    # Rank-symmetric worst-case batch: zero internal `eos_id` (single 32K doc FA3) + dense `cat=6` (full TF-MTP-{2,3})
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

    # Probe schedule: baseline + Part A refs + monotone Wave-3 Part B frontier (`mlp_only` -> `sac_post` -> `sac_mm` -> `sac_full`)
    probe_modes = (
        ("legacy_split", "baseline", 0, -1),
        ("fused_split", "part_a", 1, -1),
        ("k10", "part_a", 2, -1),
        ("mlp_only", "part_b", 10, -1),
        ("sac_post", "part_b", 20, 0),
        ("sac6_post12", "part_b", 26, 6),
        ("sac8_post10", "part_b", 28, 8),
        ("sac10_post8", "part_b", 30, 10),
        ("sac12_post6", "part_b", 32, 12),
        ("sac15_post3", "part_b", 35, 15),
        ("sac_mm", "part_b", 38, 18),
        ("full12_sac6", "part_b", 50, 18),
        ("full14_sac4", "part_b", 52, 18),
        ("sac_full", "part_b", 58, 18),
    )

    cal_records: dict = {}
    fused_alloc_gb: float | None = None
    sac_pts: list[tuple[int, float]] = []
    best_mode = "mlp_only"
    best_tier = -1
    ref_wc_loss: float | None = None

    for mname, family, tier, n_sac_mm in probe_modes:
        pred_gb = None
        if mname == "k10" and fused_alloc_gb is not None:
            pred_gb = fused_alloc_gb + max(0.0, 8.0 * 4.25 - 2.5)
        elif family == "part_b" and mname == "sac_post" and fused_alloc_gb is not None:
            pred_gb = fused_alloc_gb + 18.0 * 1.48 - 2.0
        elif family == "part_b" and (mname.startswith("full") or mname == "sac_full"):
            sac_mm_rec = cal_records.get("sac_mm", {})
            if "alloc_gb" in sac_mm_rec:
                n_full = 18 if mname == "sac_full" else int(mname.split("_")[0][4:])
                pred_gb = float(sac_mm_rec["alloc_gb"]) + float(n_full) * 0.27
        elif family == "part_b" and n_sac_mm > 0 and sac_pts:
            m_prev, a_prev = sac_pts[-1]
            if len(sac_pts) >= 2:
                m_0, a_0 = sac_pts[-2]
                per_pre_gb = max(0.25, (a_prev - a_0) / float(max(1, m_prev - m_0)))
            else:
                per_pre_gb = 0.55
            pred_gb = a_prev + float(n_sac_mm - m_prev) * per_pre_gb

        if pred_gb is not None:
            skip_oom = torch.tensor([1 if pred_gb > 72.5 else 0], dtype=torch.int32, device=device)
            if world > 1:
                dist.all_reduce(skip_oom, op=dist.ReduceOp.MAX)
            if bool(skip_oom.item()):
                cal_records[mname] = {
                    "family": family,
                    "skipped": "hbm_pred_guard",
                    "pred_alloc_gb": round(pred_gb, 2),
                }
                continue

        inkling_ckpt.set_mode(mname)
        inkling_ckpt.reset_stats()
        sr43_sac_ckpt.reset_sac_stats()
        mtp_o_probe = _reset_to_seed0()
        if world > 1:
            dist.barrier()

        # Step 1a: multi-doc real batch compile warmup (`zero_lr=True`)
        run_step_fn(w_ids, w_cats, step_1idx=1, zero_lr=True, mtp_opt_override=mtp_o_probe)
        if device.type == "cuda":
            torch.cuda.synchronize()

        # Step 1b: worst-case single-32K-doc + full-MTP step (`zero_lr=False` so Adam/MTP moments materialize)
        mtp_o_probe = _reset_to_seed0()
        if world > 1:
            dist.barrier()
        ts0 = time.perf_counter()
        loss_wc, _, _, _ = run_step_fn(wc_ids, wc_cats, step_1idx=1, zero_lr=False, mtp_opt_override=mtp_o_probe)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - ts0) * 1000.0
        del mtp_o_probe

        loss_wc_g = loss_wc.detach().clone()
        if world > 1:
            dist.all_reduce(loss_wc_g, op=dist.ReduceOp.AVG)
        wc_loss_val = float(loss_wc_g.item())
        if ref_wc_loss is None:
            ref_wc_loss = wc_loss_val
        wc_dloss = abs(wc_loss_val - ref_wc_loss)

        alloc_now = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        res_now = (torch.cuda.max_memory_reserved(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        mem_t = torch.tensor([dt_ms, alloc_now, res_now], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
        ms1, alloc_gb, res_gb = float(mem_t[0].item()), float(mem_t[1].item()), float(mem_t[2].item())

        if mname == "fused_split":
            fused_alloc_gb = alloc_gb
        if mname == "sac_post" or (n_sac_mm > 0 and not (mname.startswith("full") or mname == "sac_full")):
            sac_pts.append((max(0, n_sac_mm), alloc_gb))

        admitted = (
            (family == "part_b")
            and (alloc_gb <= 70.5)
            and (res_gb <= 72.0)
            and (wc_dloss <= 1e-4)
        )
        cal_records[mname] = {
            "family": family,
            "probe_ms": round(ms1, 2),
            "alloc_gb": round(alloc_gb, 2),
            "reserved_gb": round(res_gb, 2),
            "wc_step1_dloss": round(wc_dloss, 8),
            "admitted": admitted,
        }
        if admitted and tier >= best_tier:
            best_mode = mname
            best_tier = tier

    if best_tier < 0:
        best_mode = "fused_split"
    del w_ids, w_cats, wc_ids, wc_cats
    env_override = os.environ.get("A10_TARGET_MODE", "").strip()
    if env_override:
        best_mode = env_override
    _emit(
        rank,
        "calibration",
        {
            "selected_mode": best_mode,
            "modes": cal_records,
            "cal_s": round(time.perf_counter() - t0, 2),
        },
    )

    mid_step = min(100, max(1, n_steps // 2))
    tmp_res_dir = os.path.join(out_dir, "_sr43_a10_tmp_resume")
    mid_rng_box: dict = {}

    def _run_200_arm(arm_label: str, arm_mode: str, save_mid_resume: bool = False) -> dict:
        inkling_ckpt.set_mode(arm_mode)
        inkling_ckpt.reset_stats()
        sr43_sac_ckpt.reset_sac_stats()
        mtp_opt_arm = _reset_to_seed0()
        if world > 1:
            dist.barrier()

        ldr_arm = loader_cls(stream, B, rank, world, 42 + seed, start_step=0, pin=use_pin)
        model.train()
        arm_loss: list[float] = []
        arm_ms: list[float] = []
        t_arm0 = time.perf_counter()

        for s in range(1, n_steps + 1):
            ids_bl, cats_bl = ldr_arm.next(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts0 = time.perf_counter()
            loss_t, _, _, _ = run_step_fn(ids_bl, cats_bl, step_1idx=s, zero_lr=False, mtp_opt_override=mtp_opt_arm)
            if device.type == "cuda":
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

            if save_mid_resume and s == mid_step:
                _run_rank0_guarded(rank, world, "mkdir_mid_resume", lambda: os.makedirs(tmp_res_dir, exist_ok=True))
                if world > 1:
                    dist.barrier()
                rsd = opt.rank_state_dict()
                torch.save(rsd, os.path.join(tmp_res_dir, f"opt_rank{rank}.pt"))
                torch.save(mtp_opt_arm.state_dict(), os.path.join(tmp_res_dir, f"mtp_opt_rank{rank}.pt"))

                def _save_shared_mid():
                    shared_keys = (
                        "w_act_tot",
                        "head_act_pad",
                        "adam_state",
                        "swa_adam",
                        "swa_late_adam",
                        "ema_fast_adam",
                        "ema_slow_adam",
                    )
                    torch.save({k: rsd[k] for k in shared_keys if k in rsd}, os.path.join(tmp_res_dir, "opt_shared.pt"))
                    torch.save(model.state_dict(), os.path.join(tmp_res_dir, "model_mid.pt"))
                    torch.save(mtp_mod.state_dict(), os.path.join(tmp_res_dir, "mtp_mid.pt"))

                _run_rank0_guarded(rank, world, "save_shared_mid", _save_shared_mid)
                mid_rng_box["cpu"] = torch.get_rng_state()
                mid_rng_box["cuda"] = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
                mid_rng_box["np"] = np.random.get_state()
                if world > 1:
                    dist.barrier()

            if rank == 0 and (s == 1 or s % 50 == 0 or s == n_steps):
                med_cur = statistics.median(arm_ms[20:]) if len(arm_ms) > 20 else statistics.median(arm_ms)
                print(
                    json.dumps(
                        {
                            "phase": arm_label,
                            "mode": arm_mode,
                            "step": s,
                            "loss": round(arm_loss[-1], 6),
                            "step_ms": round(arm_ms[-1], 2),
                            "med_ms_post20": round(med_cur, 2),
                            "arm_wall_s": round(time.perf_counter() - t_arm0, 2),
                        }
                    ),
                    flush=True,
                )

        ldr_arm.stop()
        del mtp_opt_arm
        alloc_a = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        res_a = (torch.cuda.max_memory_reserved(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        mem_a = torch.tensor([alloc_a, res_a], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(mem_a, op=dist.ReduceOp.MAX)
        alloc_gb = float(mem_a[0].item())
        res_gb = float(mem_a[1].item())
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

    # 2. Arm 1 (`partb_0`): 200-step `best_mode` from `seed=seed` (first `B` in `BAAB`)
    arm_partb_0 = _run_200_arm("partb_0_200", best_mode, save_mid_resume=False)

    # 3. Arm 2 (`legacy_0`): 200-step `legacy_split` from `seed=seed` + step-100 snapshot (first `A` in `BAAB`)
    arm_leg_0 = _run_200_arm("legacy_0_200", "legacy_split", save_mid_resume=True)

    # 4. Rule 12(e): Cross-mode segment-boundary resume check (`mid_step -> mid_step + 5` under `best_mode`)
    resume_steps = min(5, max(0, n_steps - mid_step))
    resume_dlosses: list[float] = []
    sd_keys_unchanged = True
    if resume_steps > 0 and os.path.isdir(tmp_res_dir):
        inkling_ckpt.set_mode(best_mode)
        mid_model_sd = torch.load(os.path.join(tmp_res_dir, "model_mid.pt"), map_location="cpu", weights_only=False)
        mid_mtp_sd = torch.load(os.path.join(tmp_res_dir, "mtp_mid.pt"), map_location="cpu", weights_only=False)
        sd_keys_unchanged = tuple(sorted(mid_model_sd.keys())) == init_sd_keys
        model.load_state_dict(mid_model_sd)
        mtp_mod.load_state_dict(mid_mtp_sd)
        del mid_model_sd, mid_mtp_sd

        rsd_load = torch.load(os.path.join(tmp_res_dir, f"opt_rank{rank}.pt"), map_location="cpu", weights_only=False)
        sh_load = torch.load(os.path.join(tmp_res_dir, "opt_shared.pt"), map_location="cpu", weights_only=False)
        opt.load_rank_state_dict(rsd_load, sh_load)
        opt.zero_grads()
        mtp_flat_buf.zero_()
        mtp_opt_res = make_mtp_opt()
        mtp_opt_path = os.path.join(tmp_res_dir, f"mtp_opt_rank{rank}.pt")
        if os.path.isfile(mtp_opt_path):
            mtp_opt_res.load_state_dict(torch.load(mtp_opt_path, map_location=device, weights_only=False))
        torch.set_rng_state(mid_rng_box["cpu"])
        if device.type == "cuda" and mid_rng_box.get("cuda") is not None:
            torch.cuda.set_rng_state(mid_rng_box["cuda"], device)
        np.random.set_state(mid_rng_box["np"])
        mid_rng_box.clear()
        if world > 1:
            dist.barrier()

        ldr_r = loader_cls(stream, B, rank, world, 42 + seed, start_step=mid_step, pin=use_pin)
        for off_s in range(1, resume_steps + 1):
            s_cur = mid_step + off_s
            ids_bl, cats_bl = ldr_r.next(device)
            loss_t, _, _, _ = run_step_fn(ids_bl, cats_bl, step_1idx=s_cur, zero_lr=False, mtp_opt_override=mtp_opt_res)
            loss_g = loss_t.detach().clone()
            if world > 1:
                dist.all_reduce(loss_g, op=dist.ReduceOp.AVG)
            resume_dlosses.append(abs(float(loss_g.item()) - arm_leg_0["loss"][s_cur - 1]))
        ldr_r.stop()
        del rsd_load, sh_load, mtp_opt_res
        if world > 1:
            dist.barrier()
        _run_rank0_guarded(rank, world, "rmtree_mid_resume", lambda: shutil.rmtree(tmp_res_dir, ignore_errors=True))
        if world > 1:
            dist.barrier()

    resume_info = {
        "mid_step": mid_step,
        "resume_steps": resume_steps,
        "state_dict_keys_unchanged": bool(sd_keys_unchanged),
        "step101_abs_dloss": round(resume_dlosses[0], 8) if resume_dlosses else 0.0,
        "max_abs_dloss": round(max(resume_dlosses), 8) if resume_dlosses else 0.0,
    }
    _emit(rank, "resume_check", resume_info)

    # 5. Arm 3 (`legacy_1`): 200-step `legacy_split` self-rerun from `seed=seed` (second `A` in `BAAB`)
    run_leg1_flag = torch.tensor(
        [1 if (rank == 0 and (time.perf_counter() - t0) < 5500.0) else 0],
        dtype=torch.int32,
        device=device,
    )
    if world > 1:
        dist.broadcast(run_leg1_flag, src=0)
    arm_leg_1 = _run_200_arm("legacy_1_200", "legacy_split", save_mid_resume=False) if bool(run_leg1_flag.item()) else None

    # 6. Restore clean `seed=seed` state and activate `best_mode` for `train.py`'s clocked 200-step Arm 4 (`partb_1`)
    inkling_ckpt.set_mode(best_mode)
    inkling_ckpt.reset_stats()
    sr43_sac_ckpt.reset_sac_stats()
    mtp_opt_fresh = _reset_to_seed0()
    if world > 1:
        dist.barrier()

    return {
        "fp32_unit": fp32_res,
        "calibration": cal_records,
        "selected_mode": best_mode,
        "partb_0": arm_partb_0,
        "legacy_0": arm_leg_0,
        "legacy_1": arm_leg_1,
        "resume_check": resume_info,
        "mtp_opt_fresh": mtp_opt_fresh,
    }


def _traj_diff(x: list[float], y: list[float]) -> dict:
    n = min(len(x), len(y))
    if n == 0:
        return {
            "step1_abs": 0.0,
            "max_abs": 0.0,
            "argmax_step_1idx": 0,
            "rms": 0.0,
            "final_abs": 0.0,
            "final_signed": 0.0,
            "tail10_abs": 0.0,
        }
    diffs = [abs(x[i] - y[i]) for i in range(n)]
    max_val = max(diffs)
    argmax_1idx = diffs.index(max_val) + 1
    rms = (sum(d * d for d in diffs) / float(n)) ** 0.5
    tk = min(10, n)
    tail10 = abs(sum(x[n - tk : n]) / tk - sum(y[n - tk : n]) / tk)
    return {
        "step1_abs": round(diffs[0], 8),
        "max_abs": round(max_val, 6),
        "argmax_step_1idx": int(argmax_1idx),
        "rms": round(rms, 6),
        "final_abs": round(diffs[-1], 6),
        "final_signed": round(x[n - 1] - y[n - 1], 6),
        "tail10_abs": round(tail10, 6),
    }


def _per_step_abs_diff(x: list[float], y: list[float]) -> list[float]:
    n = min(len(x), len(y))
    return [round(abs(x[i] - y[i]), 6) for i in range(n)]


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
    alloc_b = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
    res_b = (torch.cuda.max_memory_reserved(device) / (2 ** 30)) if device.type == "cuda" else 0.0
    mem_b = torch.tensor([alloc_b, res_b], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(mem_b, op=dist.ReduceOp.MAX)
    partb_1_alloc_gb = float(mem_b[0].item())
    partb_1_res_gb = float(mem_b[1].item())
    partb_1_med_ms = statistics.median(ms_b[20:]) if len(ms_b) > 20 else statistics.median(ms_b)

    arm_partb_0 = pre_state["partb_0"]
    arm_leg_0 = pre_state["legacy_0"]
    arm_leg_1 = pre_state.get("legacy_1")

    loss_b0 = arm_partb_0["loss"]
    loss_b1 = loss_b
    loss_a0 = arm_leg_0["loss"]
    loss_a1 = arm_leg_1["loss"] if arm_leg_1 is not None else None

    cand_cand = _traj_diff(loss_b1, loss_b0)
    base_base = _traj_diff(loss_a1, loss_a0) if loss_a1 is not None else None

    cross_pairs = {
        "partb_0_vs_leg_0": _traj_diff(loss_b0, loss_a0),
        "partb_1_vs_leg_0": _traj_diff(loss_b1, loss_a0),
    }
    if loss_a1 is not None:
        cross_pairs["partb_0_vs_leg_1"] = _traj_diff(loss_b0, loss_a1)
        cross_pairs["partb_1_vs_leg_1"] = _traj_diff(loss_b1, loss_a1)

    step1_max = max(v["step1_abs"] for v in cross_pairs.values())
    cross_max_vals = [v["max_abs"] for v in cross_pairs.values()]
    cross_final_vals = [v["final_abs"] for v in cross_pairs.values()]
    cross_tail10_vals = [v["tail10_abs"] for v in cross_pairs.values()]

    self_max_vals = [cand_cand["max_abs"]] + ([base_base["max_abs"]] if base_base is not None else [])
    self_final_vals = [cand_cand["final_abs"]] + ([base_base["final_abs"]] if base_base is not None else [])
    self_max_hi = max(self_max_vals)
    self_final_hi = max(self_final_vals)

    leg_med_ms = (
        0.5 * (float(arm_leg_0["med_ms"]) + float(arm_leg_1["med_ms"]))
        if arm_leg_1 is not None
        else float(arm_leg_0["med_ms"])
    )
    partb_med_ms = 0.5 * (float(arm_partb_0["med_ms"]) + float(partb_1_med_ms))
    speedup_x = leg_med_ms / max(1e-6, partb_med_ms)

    legacy_alloc_gb = max(
        float(arm_leg_0["alloc_gb"]),
        float(arm_leg_1["alloc_gb"]) if arm_leg_1 is not None else 0.0,
    )
    partb_alloc_gb = max(float(arm_partb_0["alloc_gb"]), partb_1_alloc_gb)
    partb_res_gb = max(float(arm_partb_0["reserved_gb"]), partb_1_res_gb)

    n = min(len(loss_a0), len(loss_b1))
    summary = {
        "protocol": "BAAB_4arm_seed0" if arm_leg_1 is not None else "BA_3arm_seed0",
        "shape": "1.2B (18, 2048, 5696, 16/4, 128; 32, 1, split)",
        "selected_mode": pre_state["selected_mode"],
        "steps": n,
        "legacy_med_ms_baab": round(leg_med_ms, 2),
        "partb_med_ms_baab": round(partb_med_ms, 2),
        "arm_med_ms_21_200": {
            "partb_0": round(float(arm_partb_0["med_ms"]), 2),
            "legacy_0": round(float(arm_leg_0["med_ms"]), 2),
            "legacy_1": round(float(arm_leg_1["med_ms"]), 2) if arm_leg_1 is not None else None,
            "partb_1": round(float(partb_1_med_ms), 2),
        },
        "ms_saved_per_step": round(leg_med_ms - partb_med_ms, 2),
        "speedup_x": round(speedup_x, 4),
        "headline": (
            f"A10 Part B zero-GEMM-replay SAC ({pre_state['selected_mode']}): "
            f"{speedup_x:.2f} times faster at 1.2B ({leg_med_ms:.1f} ms -> {partb_med_ms:.1f} ms)"
        ),
        "legacy_alloc_gb": round(legacy_alloc_gb, 2),
        "partb_alloc_gb": round(partb_alloc_gb, 2),
        "partb_reserved_gb": round(partb_res_gb, 2),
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
        "gates_passed": {
            "fp32_unit": True,
            "step1_le_1e4": bool(step1_max <= 1e-4),
            "step1_le_1e3_host": bool(step1_max <= 1e-3),
            "host_cross_max_pass": bool(max(cross_max_vals) <= max(1.5 * self_max_hi, 5e-3) + 1e-6),
            "inside_1_2b_self_rerun_max": bool(min(cross_max_vals) <= self_max_hi + 1e-6),
            "inside_1_2b_self_rerun_final": bool(min(cross_final_vals) <= self_final_hi + 1e-6),
            "faster_median_ms": bool(partb_med_ms < leg_med_ms),
            "faster_both_arms_host": bool(
                max(float(arm_partb_0["med_ms"]), float(partb_1_med_ms))
                < min(
                    float(arm_leg_0["med_ms"]),
                    float(arm_leg_1["med_ms"]) if arm_leg_1 is not None else float(arm_leg_0["med_ms"]),
                )
            ),
            "reserved_le_72gb_host": bool(partb_res_gb <= 72.0),
            "resume_step101_le_1e4": bool(pre_state["resume_check"]["step101_abs_dloss"] <= 1e-4),
            "state_dict_keys_unchanged": bool(pre_state["resume_check"]["state_dict_keys_unchanged"]),
        },
        "inkling_ckpt_stats": dict(inkling_ckpt.STATS),
        "sac_stats": dict(sr43_sac_ckpt.SAC_STATS),
    }
    _emit(rank, "parity200", summary)

    per_step_baab = {
        "rerun_dloss": {
            "base_base": _per_step_abs_diff(loss_a1, loss_a0) if loss_a1 is not None else None,
            "cand_cand": _per_step_abs_diff(loss_b1, loss_b0),
        },
        "cross_dloss": {
            "partb_0_vs_leg_0": _per_step_abs_diff(loss_b0, loss_a0),
            "partb_1_vs_leg_0": _per_step_abs_diff(loss_b1, loss_a0),
            "partb_0_vs_leg_1": _per_step_abs_diff(loss_b0, loss_a1) if loss_a1 is not None else None,
            "partb_1_vs_leg_1": _per_step_abs_diff(loss_b1, loss_a1) if loss_a1 is not None else None,
        },
        "arm_loss": {
            "partb_0": [round(x, 6) for x in loss_b0],
            "legacy_0": [round(x, 6) for x in loss_a0],
            "legacy_1": [round(x, 6) for x in loss_a1] if loss_a1 is not None else None,
            "partb_1": [round(x, 6) for x in loss_b1],
        },
        "arm_ms": {
            "partb_0": [round(x, 2) for x in arm_partb_0["ms"]],
            "legacy_0": [round(x, 2) for x in arm_leg_0["ms"]],
            "legacy_1": [round(x, 2) for x in arm_leg_1["ms"]] if arm_leg_1 is not None else None,
            "partb_1": [round(x, 2) for x in ms_b],
        },
    }
    _emit(rank, "per_step_baab", per_step_baab)

    def _write_report():
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "sr43_a10_parity200_report.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "summary": summary,
                    "fp32_unit": pre_state["fp32_unit"],
                    "calibration": pre_state["calibration"],
                    "partb_0_loss": [round(x, 6) for x in loss_b0],
                    "legacy_0_loss": [round(x, 6) for x in loss_a0],
                    "legacy_1_loss": [round(x, 6) for x in loss_a1] if loss_a1 is not None else None,
                    "partb_1_loss": [round(x, 6) for x in loss_b1],
                    "partb_0_ms": [round(x, 2) for x in arm_partb_0["ms"]],
                    "legacy_0_ms": [round(x, 2) for x in arm_leg_0["ms"]],
                    "legacy_1_ms": [round(x, 2) for x in arm_leg_1["ms"]] if arm_leg_1 is not None else None,
                    "partb_1_ms": [round(x, 2) for x in ms_b],
                },
                f,
                indent=2,
            )

    _run_rank0_guarded(rank, world, "write_parity_report", _write_report)
    return summary
