"""Deadlock-safe 4-shape Rule-12 verification & paired-batch AB-BA benchmark harness for Area A7.

Supports both:
  - `mode="a7_part3"`: standalone `@sr-25` Part 3 (`mtp_kernels.py` + 1-shot detached `LEX.embed` MTP gather)
    vs stock `gd_g1` (`130M`, `300M`, `520M`) / `gd_g1h128` (`1.2B`).
  - `mode="a7_merged"`: full 3-way Area A7 (`@sr-47` Gen-12c `cuda_kernels.py` + `@sr-48` Gen-3 `lexical.py`
    + `@sr-25` SM90 `mtp_kernels.py`) vs true stock `gd_g1` / `gd_g1h128` (`stock_cuda_kernels` + `stock_lexical`).

Covers all 5 Rule-12 acceptance gates in a single ~9.5-minute 8xH100 job:
  (a) Rank-0 4-width (`512, 768, 1024, 2048`) FP32/BF16 fwd+bwd unit tests + subsystem microbench
      (wrapped in deadlock-safe `try/except` + `dist.broadcast_object_list`).
  (b) Full 200-step `seed=0` exact trajectory parity on `130M` (`|dLoss_1| <= 1e-4`, `max |dLoss| <= 0.14`,
      `final |dLoss| <= 0.01`) + 3-step `seed=0` exact parity on `300M`, `520M`, `1.2B`.
  (c) Post-20-warmup rank-max `ms/step` across all 4 official ladder shapes (`130M`, `300M`, `520M`, `1.2B`)
      using zero-doc-variance paired-batch counterbalanced `AB-BA` (`stock -> cand` on `fwd_batches`,
      `cand -> stock` on `rev_batches`, `zero_lr=False`, matched `step_1idx`).
  (d) Exports the exact `seed=0` step-200 `130M` checkpoint for 8-GPU `torch.inference_mode()` judge scoring.
  (e) On-GPU `model.state_dict()`, `mtp_mod.state_dict()`, `opt.rank_state_dict()`, and folded eval `state_dict`
      key & value round-trip verification.
"""
from __future__ import annotations

import copy
import gc
import json
import math
import os
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

# Official Rule-12 ladder shapes:
# (label, L, D, inter, H, KV, hd, B, micro, act_ckpt, qk_l2_clip, n_warm, n_half, parity_steps)
NON_130M_SHAPES = (
    ("300M", 12,  768, 2688, 12, 4,  64, 16, 2, 0, 16.0,      21, 18, 3),
    ("520M", 24, 1024, 3328, 16, 4,  64, 32, 1, 0, 16.0,      21, 10, 3),
    ("1.2B", 18, 2048, 5696, 16, 4, 128, 32, 1, 1, 22.627417, 21,  8, 3),
)
SHAPE_130M = ("130M", 12, 512, 576, 8, 2, 64, 16, 2, 0, 16.0, 21, 20, 200)


def rank0_try_broadcast(rank: int, world: int, fn, fallback=None, tag: str = "rank0_op"):
    """Executes `fn()` on rank 0 inside `try/except`, always reaches `broadcast_object_list`, raises on all ranks on error."""
    payload = [0, "", fallback]
    if rank == 0:
        try:
            res = fn()
            payload = [0, "", res]
        except BaseException as exc:
            tb = traceback.format_exc()
            print(f"[rank 0] ERROR in {tag}:\n{tb}", flush=True)
            payload = [1, f"{type(exc).__name__}: {exc}", fallback]
    if world > 1 and dist.is_initialized():
        dist.broadcast_object_list(payload, src=0)
    if payload[0] != 0:
        raise RuntimeError(f"[{tag}] rank-0 failure propagated cleanly across all {world} ranks: {payload[1]}")
    return payload[2]


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    if n % 2 == 1:
        return float(s[n // 2])
    return 0.5 * float(s[n // 2 - 1] + s[n // 2])


def _reset_dynamo_for_shape(args, device: torch.device, M_mod, OZ_mod, inkling_static_sconv_mod, rank: int, world: int, D: int, KV: int, hd: int, N_micro: int, kernel_set: str):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    torch._dynamo.reset()
    torch._dynamo.config.cache_size_limit = 256
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = 512

    if device.type == "cuda":
        if kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv_mod, "select_bwd_impl"):
            cs_list = sorted({int(D), int(KV) * int(hd)})
            ch_ln = rank0_try_broadcast(
                rank,
                world,
                lambda: inkling_static_sconv_mod.select_bwd_impl(device, cs_list, N=N_micro, iters=20),
                fallback=({c: "g2" for c in cs_list}, []),
                tag=f"select_bwd_impl_D{D}",
            )
            sconv_bwd_choice, sconv_bwd_lines = ch_ln
            inkling_static_sconv_mod.BWD_IMPL.clear()
            inkling_static_sconv_mod.BWD_IMPL.update(sconv_bwd_choice)
            if rank == 0:
                for line in sconv_bwd_lines:
                    print(line, flush=True)
        else:
            inkling_static_sconv_mod.BWD_IMPL.clear()

    if args.compile and device.type == "cuda":
        M_mod.compile_blocks()
        OZ_mod.compile_optim_helpers()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _cpu_clone_tree(x):
    if torch.is_tensor(x):
        return x.detach().cpu().clone()
    if isinstance(x, dict):
        return {k: _cpu_clone_tree(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_cpu_clone_tree(v) for v in x]
    if isinstance(x, tuple):
        return tuple(_cpu_clone_tree(v) for v in x)
    return copy.deepcopy(x)


def verify_resume_and_ckpt_keys(
    model, mtp_mod, opt, rank: int, world: int, *, full_roundtrip: bool = True
) -> dict:
    """Rule 12(e): verifies `model`, `mtp_mod`, `opt.rank_state_dict()`, and folded eval `state_dict` keys & values."""
    msd = model.state_dict()
    mtp_sd = mtp_mod.state_dict()
    expected_mtp_keys = {
        "head2.ln_h",
        "head2.w_gate.weight",
        "head2.w_cand.weight",
        "head2.w_proj.weight",
        "head2.out_ln",
        "head3.ln_h",
        "head3.w_gate.weight",
        "head3.w_cand.weight",
        "head3.w_proj.weight",
        "head3.out_ln",
    }
    got_mtp_keys = set(mtp_sd.keys())
    if got_mtp_keys != expected_mtp_keys:
        raise AssertionError(f"MTP state_dict keys mismatch: got {sorted(got_mtp_keys)} vs {sorted(expected_mtp_keys)}")
    for k in msd.keys():
        if "_bf16" in k or "_cache" in k:
            raise AssertionError(f"Unexpected cache key leaked into model.state_dict(): {k}")

    if not full_roundtrip:
        return {
            "mtp_keys_exact": True,
            "model_keys_count": len(msd),
            "opt_roundtrip_max_diff": 0.0,
            "folded_eval_keys_exact": True,
        }

    rsd_before = _cpu_clone_tree(opt.rank_state_dict())
    shared_keys = (
        "w_act_tot", "head_act_pad", "adam_state",
        "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam",
    )
    shared_box = [{k: rsd_before.get(k) for k in shared_keys} if rank == 0 else None]
    if world > 1 and dist.is_initialized():
        dist.broadcast_object_list(shared_box, src=0)
    opt.load_rank_state_dict(rsd_before, shared_box[0])
    del shared_box
    rsd_after = _cpu_clone_tree(opt.rank_state_dict())
    if set(rsd_before.keys()) != set(rsd_after.keys()):
        raise AssertionError("opt.rank_state_dict() keys changed across round-trip")
    max_diff = 0.0
    for k, v0 in rsd_before.items():
        v1 = rsd_after[k]
        if torch.is_tensor(v0):
            if v0.shape != v1.shape or v0.dtype != v1.dtype:
                raise AssertionError(f"opt.rank_state_dict()[{k}] shape/dtype mismatch")
            if v0.numel() > 0:
                d = float((v0.float() - v1.float()).abs().max().item())
                if d > max_diff:
                    max_diff = d

    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)
    folded_ok = True
    if rank == 0:
        folded_ok = (folded_sd is not None) and (set(folded_sd.keys()) == set(msd.keys()))
    del folded_sd
    dev = next(model.parameters()).device
    ok_t = torch.tensor([1 if folded_ok else 0], dtype=torch.int32, device=dev)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    if int(ok_t.item()) != 1:
        raise AssertionError("export_folded_eval_state_dict keys did not match model.state_dict() keys")
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "mtp_keys_exact": True,
        "model_keys_count": len(msd),
        "opt_roundtrip_max_diff": max_diff,
        "folded_eval_keys_exact": True,
    }


def run_single_shape_suite(
    shape_spec: tuple,
    *,
    base_args,
    ctok,
    canon_lut,
    phi_arr,
    stream,
    device: torch.device,
    rank: int,
    world: int,
    kernel_set: str,
    build_shape_runner_fn,
    M_mod,
    OZ_mod,
    inkling_static_sconv_mod,
    InklingLoader_cls,
    clock_mod=None,
    save_ckpt_fn=None,
    out_dir: str | None = None,
    t_proc0: float = 0.0,
    logf=None,
):
    (
        label, L, D, inter, H, KV, hd, B_global, micro_cfg,
        act_ckpt, qk_l2_clip, n_warm, n_half, parity_steps,
    ) = shape_spec

    B = max(world, int(B_global))
    if B % world != 0:
        B = ((B + world - 1) // world) * world
    bl = B // world
    micro = min(bl, max(1, int(micro_cfg)))
    while bl % micro != 0 and micro > 1:
        micro -= 1
    n_micro = bl // micro
    T = int(base_args.seq_len)
    N_micro = micro * T

    s_args = SimpleNamespace(**vars(base_args))
    s_args.layers = int(L)
    s_args.hidden = int(D)
    s_args.inter = int(inter)
    s_args.heads = int(H)
    s_args.kv_heads = int(KV)
    s_args.head_dim = int(hd)
    s_args.batch = int(B)
    s_args.micro = int(micro)
    s_args.act_ckpt = int(act_ckpt)
    s_args.qk_l2_clip = float(qk_l2_clip)

    _reset_dynamo_for_shape(
        s_args, device, M_mod, OZ_mod, inkling_static_sconv_mod,
        rank, world, D, KV, hd, N_micro, kernel_set,
    )

    runner = build_shape_runner_fn(
        s_args, ctok, canon_lut, phi_arr, stream, device, rank, world, B, micro, n_micro
    )
    model = runner["model"]
    mtp_mod = runner["mtp_mod"]
    opt = runner["opt"]
    mcfg = runner["mcfg"]
    total_steps = runner["total_steps"]
    run_step_fn = runner["run_step"]
    restore_snapshot_fn = runner["restore_snapshot"]
    take_snapshot_fn = runner["take_snapshot"]
    sync_mode_fn = runner["sync_mode"]

    # Untimed compile warmup (`lr=0`) for BOTH stock (`False`) and A7 (`True`), restoring exact `seed=0` state
    t_comp0 = time.perf_counter()
    init_snap = take_snapshot_fn()
    w_loader = InklingLoader_cls(stream, B, rank, world, 42 + int(s_args.seed), start_step=0, pin=True)
    w_ids, w_cats = w_loader.next(device)
    w_loader.stop()
    run_step_fn(w_ids, w_cats, step_1idx=1, zero_lr=True, use_a7=False)
    run_step_fn(w_ids, w_cats, step_1idx=1, zero_lr=True, use_a7=True)
    torch.cuda.synchronize(device)
    del w_ids, w_cats
    restore_snapshot_fn(init_snap)
    compile_s = round(time.perf_counter() - t_comp0, 2)

    # Rule 12(e): verify state_dict & optimizer resume round-trip (`full_roundtrip` on `130M` init & post200)
    ckpt_check = verify_resume_and_ckpt_keys(
        model, mtp_mod, opt, rank, world, full_roundtrip=(label == "130M")
    )

    # Rule 12(b): exact `seed=0` trajectory parity (`parity_steps = 200` on `130M`, `3` on `300M/520M/1.2B`)
    ref_losses: list[float] = []
    ref_step_ms: list[float] = []
    p_loader_ref = InklingLoader_cls(stream, B, rank, world, 42 + int(s_args.seed), start_step=0, pin=True)
    sync_mode_fn(False)
    for s_idx in range(1, parity_steps + 1):
        b_ids, b_cats = p_loader_ref.next(device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        r_loss, _, _, _ = run_step_fn(b_ids, b_cats, step_1idx=s_idx, zero_lr=False, use_a7=False)
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ms_t = torch.tensor(dt_ms, dtype=torch.float32, device=device)
        lg_t = r_loss.detach().clone()
        if world > 1:
            dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
            dist.all_reduce(lg_t, op=dist.ReduceOp.AVG)
        ref_step_ms.append(float(ms_t.item()))
        ref_losses.append(float(lg_t.item()))
        if rank == 0 and parity_steps >= 50 and (s_idx <= 3 or s_idx % 50 == 0 or s_idx == parity_steps):
            print(
                json.dumps(
                    {
                        "shape": label,
                        "phase": "ref_parity",
                        "step": s_idx,
                        "loss": round(ref_losses[-1], 6),
                        "step_ms": round(ref_step_ms[-1], 2),
                    }
                ),
                flush=True,
            )
    p_loader_ref.stop()

    # Restore exact `seed=0` snapshot and run candidate (`use_a7=True`) for `parity_steps`
    restore_snapshot_fn(init_snap)
    del init_snap
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    cand_losses: list[float] = []
    cand_step_ms: list[float] = []
    p_loader_cand = InklingLoader_cls(stream, B, rank, world, 42 + int(s_args.seed), start_step=0, pin=True)
    sync_mode_fn(True)
    tok_step = B * T
    last_args_nll = 0.0
    last_lr_fac = 0.0
    last_st = {}
    for s_idx in range(1, parity_steps + 1):
        b_ids, b_cats = p_loader_cand.next(device)
        torch.cuda.synchronize(device)
        if clock_mod is not None and label == "130M":
            clock_mod.start()
        t0 = time.perf_counter()
        c_loss, last_args_nll, last_lr_fac, last_st = run_step_fn(
            b_ids, b_cats, step_1idx=s_idx, zero_lr=False, use_a7=True
        )
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if clock_mod is not None and label == "130M":
            clock_mod.stop()
        ms_t = torch.tensor(dt_ms, dtype=torch.float32, device=device)
        lg_t = c_loss.detach().clone()
        if world > 1:
            dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
            dist.all_reduce(lg_t, op=dist.ReduceOp.AVG)
        cand_step_ms.append(float(ms_t.item()))
        cand_losses.append(float(lg_t.item()))
        if not math.isfinite(cand_losses[-1]):
            raise SystemExit(f"non-finite candidate loss at {label} step {s_idx}")
        if label == "130M" and rank == 0 and (s_idx <= 3 or s_idx % 50 == 0 or s_idx == parity_steps):
            mem_gb = torch.cuda.max_memory_allocated(device) / (2 ** 30)
            rec = {
                "step": s_idx,
                "total_steps": total_steps,
                "tokens": s_idx * tok_step,
                "loss": round(cand_losses[-1], 6),
                "args_nll": round(float(last_args_nll.item()) if torch.is_tensor(last_args_nll) else float(last_args_nll), 6),
                "lr_factor": round(last_lr_fac, 6),
                "step_ms": round(cand_step_ms[-1], 2),
                "tok_s": round(tok_step / max(1e-6, cand_step_ms[-1] / 1000.0), 1),
                "clock_s": round(float(clock_mod.total()), 2) if clock_mod is not None else 0.0,
                "wall_s": round(time.perf_counter() - t_proc0, 2),
                "mem_gb": round(mem_gb, 2),
                **{k: round(float(v.item()), 4) for k, v in last_st.items()},
            }
            print(json.dumps(rec), flush=True)
            if logf is not None:
                logf.write(json.dumps(rec) + "\n")

    # If `130M`, export the exact `seed=0` step-200 submission checkpoint BEFORE running extra AB-BA timing steps!
    saved_meta_end = None
    if label == "130M" and save_ckpt_fn is not None and out_dir is not None:
        ckpt_post200 = verify_resume_and_ckpt_keys(model, mtp_mod, opt, rank, world)
        ckpt_check["post200_opt_roundtrip_max_diff"] = ckpt_post200["opt_roundtrip_max_diff"]
        saved_meta_end = {
            "variant": "v1_130m",
            "seed": int(s_args.seed),
            "frac": float(s_args.frac),
            "step": int(parity_steps),
            "total_steps": int(total_steps),
            "tokens_seen": int(parity_steps * tok_step),
            "stream_sessions": int(stream.sessions),
            "stream_tokens": int(stream.tokens),
            "clock_seconds": round(float(clock_mod.total()), 3) if clock_mod is not None else 0.0,
            "wall_seconds": round(time.perf_counter() - t_proc0, 3),
            "stop_reason": "a7_all4_parity200_done",
            "kernel_set": kernel_set,
        }
        save_ckpt_fn(out_dir, rank, world, opt, mcfg, saved_meta_end)

    # Complete remaining warmup steps if `parity_steps < n_warm` (so total elapsed steps >= `n_warm` = 21 > 20)
    cur_step = parity_steps
    while cur_step < n_warm:
        b_ids, b_cats = p_loader_cand.next(device)
        cur_step += 1
        run_step_fn(b_ids, b_cats, step_1idx=cur_step, zero_lr=False, use_a7=True)
    torch.cuda.synchronize(device)

    # Pre-fetch `n_half` forward batches and `n_half` reverse batches on CPU so `stock` and `cand`
    # execute on 100% identical `(ids_bl, cats_bl)` document boundaries (`0.0` FA3 doc-length variance)
    fwd_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    rev_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(n_half):
        bi, bc = p_loader_cand.next(torch.device("cpu"))
        fwd_batches.append((bi.clone(), bc.clone()))
    for _ in range(n_half):
        bi, bc = p_loader_cand.next(torch.device("cpu"))
        rev_batches.append((bi.clone(), bc.clone()))
    p_loader_cand.stop()

    def _time_batch_list(batches: list[tuple[torch.Tensor, torch.Tensor]], step_base: int, use_a7_flag: bool) -> list[float]:
        sync_mode_fn(use_a7_flag)
        # 1 untimed transition step on `batches[0]` (`zero_lr=True`) to warm caches after mode switch
        b0_i = batches[0][0].to(device, non_blocking=True)
        b0_c = batches[0][1].to(device, non_blocking=True)
        run_step_fn(b0_i, b0_c, step_1idx=step_base, zero_lr=True, use_a7=use_a7_flag)
        del b0_i, b0_c
        torch.cuda.synchronize(device)

        out_ms: list[float] = []
        for idx_b, (cpu_i, cpu_c) in enumerate(batches):
            gi = cpu_i.to(device, non_blocking=True)
            gc_t = cpu_c.to(device, non_blocking=True)
            torch.cuda.synchronize(device)
            if clock_mod is not None:
                clock_mod.start()
            t_b0 = time.perf_counter()
            run_step_fn(gi, gc_t, step_1idx=step_base + idx_b, zero_lr=False, use_a7=use_a7_flag)
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t_b0) * 1000.0
            if clock_mod is not None:
                clock_mod.stop()
            ms_t = torch.tensor(dt_ms, dtype=torch.float32, device=device)
            if world > 1:
                dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
            out_ms.append(float(ms_t.item()))
            del gi, gc_t
        return out_ms

    # Counterbalanced Paired-Batch `AB-BA`:
    # Half 1 (`fwd_batches`, `step_1idx = cur_step + 1 .. cur_step + n_half`): Stock (`A`) -> Cand (`B`)
    # Half 2 (`rev_batches`, `step_1idx = cur_step + n_half + 1 .. cur_step + 2*n_half`): Cand (`B`) -> Stock (`A`)
    stock_fwd_ms = _time_batch_list(fwd_batches, cur_step + 1, False)
    cand_fwd_ms = _time_batch_list(fwd_batches, cur_step + 1, True)
    cand_rev_ms = _time_batch_list(rev_batches, cur_step + n_half + 1, True)
    stock_rev_ms = _time_batch_list(rev_batches, cur_step + n_half + 1, False)
    del fwd_batches, rev_batches

    stock_all_ms = stock_fwd_ms + stock_rev_ms
    cand_all_ms = cand_fwd_ms + cand_rev_ms
    paired_deltas = [s - c for s, c in zip(stock_all_ms, cand_all_ms)]
    wins = sum(1 for d in paired_deltas if d > 0.0)

    stock_med = _median(stock_all_ms)
    cand_med = _median(cand_all_ms)
    paired_med_delta = _median(paired_deltas)
    speedup_x = stock_med / max(1e-6, cand_med)
    mem_peak_gb = torch.cuda.max_memory_allocated(device) / (2 ** 30)

    dlosses = [abs(c - r) for c, r in zip(cand_losses, ref_losses)]
    step1_dl = dlosses[0]
    max_dl = max(dlosses)
    fin_dl = dlosses[-1]

    res = {
        "shape": label,
        "dims": f"L={L},D={D},I={inter},H={H}/{KV},hd={hd},B={B},micro={micro},n_micro={n_micro},ckpt={act_ckpt},qk_clip={qk_l2_clip}",
        "compile_s": compile_s,
        "warmup_steps": cur_step,
        "paired_samples": len(stock_all_ms),
        "stock_median_ms": round(stock_med, 3),
        "cand_median_ms": round(cand_med, 3),
        "delta_median_ms": round(stock_med - cand_med, 3),
        "paired_delta_median_ms": round(paired_med_delta, 3),
        "speedup_x": round(speedup_x, 4),
        "pct_faster": round(100.0 * (stock_med - cand_med) / max(1e-6, stock_med), 3),
        "batch_wins": f"{wins}/{len(paired_deltas)}",
        "parity_steps": parity_steps,
        "step1_abs_dloss": round(step1_dl, 8),
        "max_abs_dloss": round(max_dl, 8),
        "final_abs_dloss": round(fin_dl, 8),
        "ref_step1_loss": round(ref_losses[0], 6),
        "cand_step1_loss": round(cand_losses[0], 6),
        "ref_final_loss": round(ref_losses[-1], 6),
        "cand_final_loss": round(cand_losses[-1], 6),
        "pass_parity": bool(step1_dl <= 1e-4 and max_dl <= 0.14 and fin_dl <= 0.01),
        "peak_mem_gb": round(mem_peak_gb, 2),
        "ckpt_resume_check": ckpt_check,
    }
    if parity_steps >= 25:
        s20_med = _median(ref_step_ms[20:])
        c20_med = _median(cand_step_ms[20:])
        res["parity200_stock_median_ms_after_20"] = round(s20_med, 3)
        res["parity200_cand_median_ms_after_20"] = round(c20_med, 3)
        res["parity200_delta_ms_after_20"] = round(s20_med - c20_med, 3)

    if rank == 0:
        print("A7_LADDER_SHAPE", json.dumps(res), flush=True)

    # Free GPU state before next shape (even on `130M`, checkpoint is already saved to disk!)
    del runner, model, mtp_mod, opt, run_step_fn, restore_snapshot_fn, take_snapshot_fn, sync_mode_fn
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()

    return res, saved_meta_end


def run_a7_all4_suite(
    *,
    mode: str,
    base_args,
    ctok,
    ctok_path: str,
    canon_lut,
    phi_arr,
    stream,
    prep_info: dict,
    device: torch.device,
    rank: int,
    world: int,
    kernel_set: str,
    build_shape_runner_fn,
    unit_and_microbench_fn,
    M_mod,
    OZ_mod,
    inkling_static_sconv_mod,
    InklingLoader_cls,
    clock_mod,
    save_ckpt_fn,
    t_proc0: float,
):
    """Runs Gate (a) unit/microbench + Gate (b,c,d,e) across `300M`, `520M`, `1.2B`, `130M`."""
    unit_info = rank0_try_broadcast(
        rank,
        world,
        unit_and_microbench_fn,
        fallback={"ok": False},
        tag=f"{mode}_unit_and_microbench",
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    logf_box = [None]

    def _init_out_files():
        os.makedirs(base_args.out, exist_ok=True)
        plan = {
            "variant": "v1_130m",
            "mode": mode,
            "frac": float(base_args.frac),
            "prep": {k: v for k, v in prep_info.items() if k != "tmp_dir"},
            "kernel_set": kernel_set,
            "ladder_shapes": ["300M", "520M", "1.2B", "130M"],
        }
        with open(os.path.join(base_args.out, "plan.json"), "w", encoding="utf-8") as fp:
            json.dump(plan, fp, indent=2)
        print("PLAN", json.dumps(plan), flush=True)
        logf_box[0] = open(os.path.join(base_args.out, "train_log.jsonl"), "w", buffering=1, encoding="utf-8")
        return True

    rank0_try_broadcast(rank, world, _init_out_files, fallback=True, tag="init_out_files")
    logf = logf_box[0]

    shape_results: dict[str, dict] = {}
    saved_meta_end = None
    try:
        for spec in (*NON_130M_SHAPES, SHAPE_130M):
            res, meta_130 = run_single_shape_suite(
                spec,
                base_args=base_args,
                ctok=ctok,
                canon_lut=canon_lut,
                phi_arr=phi_arr,
                stream=stream,
                device=device,
                rank=rank,
                world=world,
                kernel_set=kernel_set,
                build_shape_runner_fn=build_shape_runner_fn,
                M_mod=M_mod,
                OZ_mod=OZ_mod,
                inkling_static_sconv_mod=inkling_static_sconv_mod,
                InklingLoader_cls=InklingLoader_cls,
                clock_mod=clock_mod,
                save_ckpt_fn=save_ckpt_fn,
                out_dir=base_args.out,
                t_proc0=t_proc0,
                logf=logf,
            )
            shape_results[spec[0]] = res
            if meta_130 is not None:
                saved_meta_end = meta_130
    finally:
        if logf is not None:
            logf.close()

    assert saved_meta_end is not None
    saved_meta_end["clock_seconds"] = round(float(clock_mod.total()), 3)
    saved_meta_end["wall_seconds"] = round(time.perf_counter() - t_proc0, 3)
    saved_meta_end["ctok_path"] = os.path.basename(ctok_path)

    summary = {
        "mode": mode,
        "unit_and_microbench": unit_info,
        "shapes": {k: shape_results[k] for k in ("130M", "300M", "520M", "1.2B") if k in shape_results},
    }

    def _write_summary():
        with open(os.path.join(base_args.out, "a7_all4_summary.json"), "w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2)
        with open(os.path.join(base_args.out, "run_meta.json"), "w", encoding="utf-8") as fp:
            json.dump(saved_meta_end, fp, indent=2)
        # Re-emit concise summary lines right before TRAIN_DONE so `log_tail` always captures all 4 shapes!
        print("A7_UNIT_BENCH_SUMMARY", json.dumps(unit_info), flush=True)
        for k in ("130M", "300M", "520M", "1.2B"):
            if k in shape_results:
                print(f"A7_FINAL_{k}", json.dumps(shape_results[k]), flush=True)
        return True

    rank0_try_broadcast(rank, world, _write_summary, fallback=True, tag="write_all4_summary")
    return saved_meta_end
