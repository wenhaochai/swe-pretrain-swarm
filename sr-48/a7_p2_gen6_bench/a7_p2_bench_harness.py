"""Self-contained GPU FP32 exactness, standalone operator microbenchmark, 200-step `130M` `seed=0` parity,
and 4-ladder (`130M`, `300M`, `520M`, `1.2B` official Rule 12 shapes) steady-state benchmark for Area A7 Part 2 (`sr-48`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import traceback
from typing import Callable

import numpy as np
import torch
import torch.distributed as dist

import cuda_kernels as CK
import g2b_lexical
import gen5_lexical
import inkling_static_sconv
import lexical as fast_lexical
import model as M
import optim_zero1 as OZ
import stock_lexical


# Exact official Rule 12 ladder shapes:
# (name, layers, hidden, inter, heads, kv_heads, head_dim, qk_l2_clip, batch, micro, act_ckpt, paired_steps, abba_slot)
LADDER_SHAPES_AFTER_130M = (
    ("300M", 12, 768, 2688, 12, 4, 64, 16.0, 16, 2, 0, 200, 12),
    ("520M", 24, 1024, 3328, 16, 4, 64, 16.0, 32, 1, 0, 200, 6),
    ("1.2B", 18, 2048, 5696, 16, 4, 128, 16.0, 32, 1, 1, 200, 5),
)


def run_rank0_safe(fn: Callable[[], object], rank: int, world: int, label: str = "rank0_op", fallback=None):
    """Run `fn()` on rank 0 wrapped in try/except, print traceback immediately on error,
    always participate in `dist.broadcast_object_list` with `fallback`, and raise on all ranks if rank 0 failed."""
    payload = [fallback, None]
    if rank == 0:
        try:
            payload[0] = fn()
        except BaseException as exc:
            print(f"[rank 0] ERROR in {label}: {exc!r}", file=sys.stderr, flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            payload[1] = f"{type(exc).__name__}: {exc}"
    if world > 1 and dist.is_initialized():
        dist.broadcast_object_list(payload, src=0)
    if payload[1] is not None:
        raise RuntimeError(f"[{label}] rank 0 failed: {payload[1]}")
    return payload[0]


def set_lexical_backend(use_fast: bool) -> None:
    mod = fast_lexical if use_fast else stock_lexical
    M.LEX = mod
    CK.LEX = mod
    OZ.LEX = mod


def _cuda_time_ms(fn: Callable[[], None], warmup: int = 40, iters: int = 160, device: torch.device | None = None) -> float:
    if device is not None and device.type != "cuda":
        for _ in range(min(warmup, 1)):
            fn()
        vals = []
        for _ in range(min(iters, 2)):
            t0 = time.perf_counter()
            fn()
            vals.append((time.perf_counter() - t0) * 1000.0)
        vals.sort()
        return float(vals[len(vals) // 2])
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    vals = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return float(vals[len(vals) // 2])


def run_gpu_unit_and_op_bench(
    surf_rows_all: torch.Tensor,
    sample_ids_64k: torch.Tensor,
    device: torch.device,
) -> dict:
    """Runs FP32 & BF16 exactness assertions + standalone CUDA-event per-step microbenchmarks across all 4 ladder widths."""
    if os.environ.get("A7_P2_TEST_RANK0_RAISE") == "1":
        raise RuntimeError("Injected rank-0 failure in run_gpu_unit_and_op_bench for DDP safety verification")
    v = int(surf_rows_all.shape[0])
    ids_flat = sample_ids_64k.reshape(-1).to(device=device, dtype=torch.long)
    if ids_flat.numel() < 65536:
        reps = (65536 + max(1, ids_flat.numel()) - 1) // max(1, ids_flat.numel())
        ids_flat = ids_flat.repeat(reps)
    ids_64k = ids_flat[:65536].contiguous()
    ids_32k_list = [
        ids_64k[:32768].contiguous(),
        ids_64k[32768:65536].contiguous(),
        torch.roll(ids_64k[:32768], shifts=137).contiguous(),
        torch.roll(ids_64k[32768:65536], shifts=509).contiguous(),
    ]
    tgt_64k = torch.roll(ids_64k, shifts=-1).contiguous()
    tgt_32k_list = [torch.roll(x, shifts=-1).contiguous() for x in ids_32k_list]

    unit_report = {}
    op_bench = {}

    shapes_op = (
        ("130M", 512, 1, 65536, 3072),
        ("300M", 768, 1, 65536, 3072),
        ("520M", 1024, 4, 32768, 768),
        ("1.2B", 2048, 4, 32768, 768),
    )
    if os.environ.get("A7_P2_CPU_FAST_UNIT") == "1":
        shapes_op = (("130M", 512, 1, 2048, 256),)

    for s_name, d, n_micro, n_tok, mtp_k in shapes_op:
        gen = torch.Generator(device="cpu").manual_seed(202600 + d)
        w_fp32 = (torch.randn((v, d), generator=gen, dtype=torch.float32) * 0.04).to(device)
        stock_lexical.zero_non_owner_(w_fp32, surf_rows_all)

        # 1. FP32 forward & backward unit test vs pure FP32 reference (`stock_lexical`)
        ids_t = ids_64k[:n_tok]
        dout_fp32 = torch.randn((n_tok, d), generator=gen, dtype=torch.float32).to(device)
        w_ref = w_fp32.detach().clone().requires_grad_(True)
        w_tri = w_fp32.detach().clone().requires_grad_(True)

        y_ref = stock_lexical.embed(ids_t, w_ref, surf_rows_all)
        y_tri = fast_lexical.embed(ids_t, w_tri, surf_rows_all)
        fwd_fp32_max = float((y_tri - y_ref).abs().max().item())
        assert fwd_fp32_max == 0.0, f"{s_name} FP32 embed fwd mismatch: {fwd_fp32_max}"

        (y_ref * dout_fp32).sum().backward()
        (y_tri * dout_fp32).sum().backward()
        bwd_fp32_max = float((w_tri.grad - w_ref.grad).abs().max().item())
        bwd_fp32_rel = float((w_tri.grad - w_ref.grad).norm() / w_ref.grad.norm().clamp(min=1e-12))
        assert bwd_fp32_rel < 1e-5, f"{s_name} FP32 embed bwd rel err too high: {bwd_fp32_rel}"

        # 2. BF16 forward & backward unit test vs true FP32 reference gradient
        # (Note: on real Zipfian 64K token batches with >2,200 surface hits per owner row, PyTorch CUDA's BF16
        # `index_add_` uses 16-bit `gpuAtomicAdd(BFloat16*)` and drifts ~2-3%, whereas our Triton kernel accumulates
        # in exact FP32 registers and casts once to BF16 — matching the true FP32 reference gradient!)
        w_bf16_true_fp32 = w_fp32.to(torch.bfloat16).float().detach().clone().requires_grad_(True)
        w_bf16_tri = w_fp32.to(torch.bfloat16).detach().clone().requires_grad_(True)
        dout_bf16 = dout_fp32.to(torch.bfloat16)
        yb_ref = stock_lexical.embed(ids_t, w_fp32.to(torch.bfloat16).detach(), surf_rows_all)
        yb_true_fp32 = stock_lexical.embed(ids_t, w_bf16_true_fp32, surf_rows_all)
        yb_tri = fast_lexical.embed(ids_t, w_bf16_tri, surf_rows_all)
        fwd_bf16_max = float((yb_tri.float() - yb_ref.float()).abs().max().item())
        assert fwd_bf16_max == 0.0, f"{s_name} BF16 embed fwd mismatch: {fwd_bf16_max}"
        (yb_true_fp32 * dout_bf16.float()).sum().backward()
        (yb_tri * dout_bf16).float().sum().backward()
        true_fp32_grad = w_bf16_true_fp32.grad
        true_bf16_rounded_grad = true_fp32_grad.to(torch.bfloat16).float()
        bwd_bf16_rel = float(
            (w_bf16_tri.grad.float() - true_fp32_grad).norm()
            / true_fp32_grad.norm().clamp(min=1e-12)
        )
        bwd_bf16_rounded_rel = float(
            (w_bf16_tri.grad.float() - true_bf16_rounded_grad).norm()
            / true_bf16_rounded_grad.norm().clamp(min=1e-12)
        )
        assert bwd_bf16_rel < 5e-3, f"{s_name} BF16 embed bwd vs FP32 rel err too high: {bwd_bf16_rel}"
        assert bwd_bf16_rounded_rel < 1e-3, f"{s_name} BF16 embed bwd vs FP32->BF16 rel err too high: {bwd_bf16_rounded_rel}"
        w_bf16_true_fp32 = true_fp32_grad = true_bf16_rounded_grad = None

        # 3. `scatter_surface_grad_` FP32 (including padded `[V + 64, D]` slice like `ce_ws.gW_fp32_pad[:V]` + zero-atomic rerun bit-determinism)
        gw_pad_orig = torch.randn((v + 64, d), generator=gen, dtype=torch.float32).to(device)
        gw_pad_ref = gw_pad_orig.clone()
        gw_pad_tri = gw_pad_orig.clone()
        gw_pad_tri2 = gw_pad_orig.clone()
        stock_lexical.scatter_surface_grad_(gw_pad_ref[:v], surf_rows_all)
        fast_lexical.scatter_surface_grad_(gw_pad_tri[:v], surf_rows_all)
        fast_lexical.scatter_surface_grad_(gw_pad_tri2[:v], surf_rows_all)
        sg_max = float((gw_pad_tri[:v] - gw_pad_ref[:v]).abs().max().item())
        sg_rel = float((gw_pad_tri[:v] - gw_pad_ref[:v]).norm() / gw_pad_ref[:v].norm().clamp(min=1e-12))
        sg_rerun_max = float((gw_pad_tri2[:v] - gw_pad_tri[:v]).abs().max().item())
        assert sg_rel < 1e-6, f"{s_name} scatter_surface_grad_ rel err: {sg_rel}"
        assert sg_rerun_max == 0.0, f"{s_name} scatter_surface_grad_ non-deterministic: {sg_rerun_max}"
        assert torch.equal(gw_pad_tri[v:], gw_pad_ref[v:]), f"{s_name} scatter_surface_grad_ clobbered pad"
        gw_pad_orig = gw_pad_tri2 = None

        # 4. `fold_surface_rows_` & `compose_vocab` bit-exactness (FP32 & BF16) + `inference_mode`
        for dt in (torch.float32, torch.bfloat16):
            wf_ref = w_fp32.to(dt).clone()
            wf_tri = w_fp32.to(dt).clone()
            stock_lexical.fold_surface_rows_(wf_ref, surf_rows_all)
            fast_lexical.fold_surface_rows_(wf_tri, surf_rows_all)
            assert torch.equal(wf_tri, wf_ref), f"{s_name} {dt} fold_surface_rows_ mismatch"
            cv_ref = stock_lexical.compose_vocab(w_fp32.to(dt), surf_rows_all)
            cv_tri = fast_lexical.compose_vocab(w_fp32.to(dt), surf_rows_all)
            assert torch.equal(cv_tri, cv_ref), f"{s_name} {dt} compose_vocab mismatch"

        # 5. `gather_mtp` single & fused `(0, 1)` bit-exactness + `requires_grad == False`
        pos_m = torch.randint(0, n_tok - 4, (mtp_k,), generator=gen, dtype=torch.long).to(device)
        comp_full = stock_lexical.compose_vocab(w_fp32.detach(), surf_rows_all)
        e2_ref = comp_full.index_select(0, tgt_64k[:n_tok].index_select(0, pos_m))
        e3a_ref = comp_full.index_select(0, tgt_64k[:n_tok].index_select(0, pos_m + 0))
        e3b_ref = comp_full.index_select(0, tgt_64k[:n_tok].index_select(0, pos_m + 1))

        e2_tri = fast_lexical.gather_mtp(tgt_64k[:n_tok], pos_m, 0, w_tri, surf_rows_all)
        e3a_tri, e3b_tri = fast_lexical.gather_mtp(tgt_64k[:n_tok], pos_m, (0, 1), w_tri, surf_rows_all)
        assert not e2_tri.requires_grad and not e3a_tri.requires_grad and not e3b_tri.requires_grad
        assert torch.equal(e2_tri, e2_ref) and torch.equal(e3a_tri, e3a_ref) and torch.equal(e3b_tri, e3b_ref)

        # 6. `torch.inference_mode()` check with fresh inference-mode tensors
        with torch.inference_mode():
            sr_inf = surf_rows_all.clone()
            w_inf = w_fp32.to(torch.bfloat16).clone()
            yi = fast_lexical.embed(ids_t, w_inf, sr_inf)
            assert torch.equal(yi, yb_ref.detach())
            fast_lexical.fold_surface_rows_(w_inf, sr_inf)

        # 7. Multi-microbatch (`n_micro`) direct `embed.weight.grad` accumulation (`begin_step_embed_grad(..., n_micro=n_micro)`) + zero-atomic rerun bit-determinism
        w_dir_ref = w_fp32.detach().clone().requires_grad_(True)
        w_dir_ref.grad = torch.zeros_like(w_dir_ref)
        w_dir_tri = w_fp32.detach().clone().requires_grad_(True)
        w_dir_tri.grad = torch.zeros_like(w_dir_tri)
        w_dir_tri2 = w_fp32.detach().clone().requires_grad_(True)
        w_dir_tri2.grad = torch.zeros_like(w_dir_tri2)
        dir_mbs = [ids_64k[:n_tok]] if n_micro == 1 else ids_32k_list[:n_micro]
        dir_dys = [torch.randn((n_tok, d), generator=gen, dtype=torch.float32).to(device) for _ in range(len(dir_mbs))]
        for xm, dym in zip(dir_mbs, dir_dys):
            stock_lexical.embed(xm, w_dir_ref, surf_rows_all).backward(dym)
        fast_lexical.begin_step_embed_grad(w_dir_tri, surf_rows_all, n_micro=len(dir_mbs))
        for xm, dym in zip(dir_mbs, dir_dys):
            fast_lexical.embed(xm, w_dir_tri, surf_rows_all).backward(dym)
        fast_lexical.finish_step_embed_grad()
        fast_lexical.begin_step_embed_grad(w_dir_tri2, surf_rows_all, n_micro=len(dir_mbs))
        for xm, dym in zip(dir_mbs, dir_dys):
            fast_lexical.embed(xm, w_dir_tri2, surf_rows_all).backward(dym)
        fast_lexical.finish_step_embed_grad()
        dir_bwd_rel = float((w_dir_tri.grad - w_dir_ref.grad).norm() / w_dir_ref.grad.norm().clamp(min=1e-12))
        bwd_rerun_max = float((w_dir_tri2.grad - w_dir_tri.grad).abs().max().item())
        assert dir_bwd_rel < 1e-5, f"{s_name} direct n_micro={n_micro} bwd rel err: {dir_bwd_rel}"
        assert bwd_rerun_max == 0.0, f"{s_name} direct n_micro={n_micro} bwd non-deterministic: {bwd_rerun_max}"
        w_dir_ref = w_dir_tri = w_dir_tri2 = dir_dys = None

        unit_report[s_name] = {
            "D": d,
            "fwd_fp32_max_diff": fwd_fp32_max,
            "bwd_fp32_max_diff": round(bwd_fp32_max, 8),
            "bwd_fp32_rel_l2": round(bwd_fp32_rel, 9),
            "direct_nmicro_bwd_rel_l2": round(dir_bwd_rel, 9),
            "bwd_rerun_max_diff": bwd_rerun_max,
            "fwd_bf16_max_diff": fwd_bf16_max,
            "bwd_bf16_rel_l2": round(bwd_bf16_rel, 7),
            "scatter_grad_max_diff": round(sg_max, 8),
            "scatter_grad_rel_l2": round(sg_rel, 9),
            "scatter_grad_rerun_max_diff": sg_rerun_max,
            "fold_and_mtp_ulp": 0.0,
            "inference_mode_ok": True,
        }

        # --- Standalone Per-Step Operator Microbenchmarks (`Stock` vs `G2b` vs `A7-P2`) ---
        # `model.embed.weight` in Inkling2Mini is FP32 (`[V, D]`), `head_act` is BF16 (`[V, D]`), `gW` is FP32 (`[V, D]`).
        mb_ids = [ids_64k[:n_tok]] if n_micro == 1 else ids_32k_list
        mb_tgts = [tgt_64k[:n_tok]] if n_micro == 1 else tgt_32k_list
        mb_douts = [torch.randn((n_tok, d), device=device, dtype=torch.float32) for _ in range(n_micro)]
        mb_pos2 = [torch.randint(0, n_tok - 3, (mtp_k,), device=device, dtype=torch.long) for _ in range(n_micro)]
        mb_pos3 = [torch.randint(0, n_tok - 3, (mtp_k,), device=device, dtype=torch.long) for _ in range(n_micro)]
        surf_tmp = torch.empty((v, d // 4), device=device, dtype=torch.float32)
        gw_work = gw_pad_ref[:v].clone()
        head_act_work = w_fp32.to(torch.bfloat16).clone()

        def _bench_variant(lex_mod, variant_kind: str) -> dict:
            w_emb = w_fp32.detach().clone().requires_grad_(True)
            w_emb_grad_buf = torch.zeros_like(w_emb)
            w_emb.grad = w_emb_grad_buf

            # A. embed training fwd (`n_micro` calls/step, grad enabled)
            def _fn_fwd():
                for x in mb_ids:
                    y = lex_mod.embed(x, w_emb, surf_rows_all)
                    del y

            ms_fwd = _cuda_time_ms(_fn_fwd, warmup=30, iters=120, device=device)

            # B. embed fwd+bwd (`n_micro` calls/step, matching ShardedInklingMuonH pre-bound `w_emb.grad` buffer)
            if variant_kind == "a7_p2_gen6":
                def _fn_fwdbwd():
                    w_emb_grad_buf.zero_()
                    lex_mod.begin_step_embed_grad(w_emb, surf_rows_all, n_micro=len(mb_ids))
                    for x, dy in zip(mb_ids, mb_douts):
                        y = lex_mod.embed(x, w_emb, surf_rows_all)
                        y.backward(dy)
                    lex_mod.finish_step_embed_grad()
            elif variant_kind == "a7_p2":
                def _fn_fwdbwd():
                    w_emb_grad_buf.zero_()
                    lex_mod.begin_step_embed_grad(w_emb, surf_rows_all)
                    for x, dy in zip(mb_ids, mb_douts):
                        y = lex_mod.embed(x, w_emb, surf_rows_all)
                        y.backward(dy)
                    lex_mod.finish_step_embed_grad()
            else:
                def _fn_fwdbwd():
                    w_emb_grad_buf.zero_()
                    for x, dy in zip(mb_ids, mb_douts):
                        y = lex_mod.embed(x, w_emb, surf_rows_all)
                        y.backward(dy)

            ms_fwdbwd = _cuda_time_ms(_fn_fwdbwd, warmup=25, iters=100, device=device)
            ms_bwd = max(0.0, ms_fwdbwd - ms_fwd)

            # C. `scatter_surface_grad_` (`n_micro` calls/step in stock CE; also measure `1` call/step for A7 merged)
            def _fn_sg_nmicro():
                for _ in range(n_micro):
                    lex_mod.scatter_surface_grad_(gw_work, surf_rows_all, surf_tmp)

            def _fn_sg_once():
                lex_mod.scatter_surface_grad_(gw_work, surf_rows_all, surf_tmp)

            ms_sg_nmicro = _cuda_time_ms(_fn_sg_nmicro, warmup=30, iters=120, device=device)
            ms_sg_once = _cuda_time_ms(_fn_sg_once, warmup=30, iters=120, device=device)

            # D. `fold_surface_rows_` on `head_act` (`1` call/step in `optim_zero1.py:951`)
            def _fn_fold():
                lex_mod.fold_surface_rows_(head_act_work, surf_rows_all)

            ms_fold = _cuda_time_ms(_fn_fold, warmup=30, iters=120, device=device)

            # E. MTP token gather (`1` compose_vocab + `3*n_micro` index_selects in stock vs `gather_mtp`)
            if variant_kind == "stock":
                def _fn_mtp():
                    emb_det = lex_mod.compose_vocab(w_emb.detach(), surf_rows_all)
                    for tg, p2, p3 in zip(mb_tgts, mb_pos2, mb_pos3):
                        _ = emb_det.index_select(0, tg.index_select(0, p2))
                        _ = emb_det.index_select(0, tg.index_select(0, p3))
                        _ = emb_det.index_select(0, tg.index_select(0, p3 + 1))
            elif variant_kind == "g2b":
                def _fn_mtp():
                    for tg, p2, p3 in zip(mb_tgts, mb_pos2, mb_pos3):
                        _ = lex_mod.gather_mtp(tg, p2, 0, w_emb, surf_rows_all)
                        _ = lex_mod.gather_mtp(tg, p3, 0, w_emb, surf_rows_all)
                        _ = lex_mod.gather_mtp(tg, p3, 1, w_emb, surf_rows_all)
            else:
                def _fn_mtp():
                    for tg, p2, p3 in zip(mb_tgts, mb_pos2, mb_pos3):
                        _ = lex_mod.gather_mtp(tg, p2, 0, w_emb, surf_rows_all)
                        _ = lex_mod.gather_mtp(tg, p3, (0, 1), w_emb, surf_rows_all)

            ms_mtp = _cuda_time_ms(_fn_mtp, warmup=30, iters=120, device=device)
            tot_step_ms = ms_fwdbwd + ms_sg_nmicro + ms_fold + ms_mtp
            tot_a7merged_ms = ms_fwdbwd + ms_sg_once + ms_fold + ms_mtp
            return {
                "embed_fwd_ms": round(ms_fwd, 4),
                "embed_bwd_ms": round(ms_bwd, 4),
                "embed_fwdbwd_ms": round(ms_fwdbwd, 4),
                "scatter_grad_nmicro_ms": round(ms_sg_nmicro, 4),
                "scatter_grad_once_ms": round(ms_sg_once, 4),
                "fold_head_ms": round(ms_fold, 4),
                "mtp_gather_ms": round(ms_mtp, 4),
                "total_lex_step_ms": round(tot_step_ms, 4),
                "total_lex_a7merged_ms": round(tot_a7merged_ms, 4),
            }

        st_res = _bench_variant(stock_lexical, "stock")
        g2_res = _bench_variant(g2b_lexical, "g2b")
        g5_res = _bench_variant(gen5_lexical, "a7_p2")
        a7_res = _bench_variant(fast_lexical, "a7_p2_gen6")
        op_bench[s_name] = {
            "D": d,
            "n_micro": n_micro,
            "N_micro": n_tok,
            "mtp_k": mtp_k,
            "stock_v1": st_res,
            "sr53_g2b": g2_res,
            "sr48_a7_p2_gen5": g5_res,
            "sr48_a7_p2": a7_res,
            "speedup_vs_stock_x": round(st_res["total_lex_step_ms"] / max(1e-6, a7_res["total_lex_step_ms"]), 3),
            "speedup_vs_g2b_x": round(g2_res["total_lex_step_ms"] / max(1e-6, a7_res["total_lex_step_ms"]), 3),
            "speedup_vs_gen5_x": round(g5_res["total_lex_step_ms"] / max(1e-6, a7_res["total_lex_step_ms"]), 3),
            "saved_ms_vs_stock": round(st_res["total_lex_step_ms"] - a7_res["total_lex_step_ms"], 4),
            "saved_ms_vs_g2b": round(g2_res["total_lex_step_ms"] - a7_res["total_lex_step_ms"], 4),
            "saved_ms_vs_gen5": round(g5_res["total_lex_step_ms"] - a7_res["total_lex_step_ms"], 4),
        }

        _bench_variant = w_fp32 = dout_fp32 = w_ref = w_tri = w_bf16_tri = None
        gw_pad_ref = gw_pad_tri = mb_douts = surf_tmp = gw_work = head_act_work = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"unit_fp32_bf16": unit_report, "op_microbench_ms_per_step": op_bench}


def reduce_max_step_ms(step_ms_local: list[float], device: torch.device, world: int) -> list[float]:
    if not step_ms_local:
        return []
    reduce_dev = device if (device.type == "cuda" and dist.is_initialized() and dist.get_backend() == "nccl") else torch.device("cpu")
    t = torch.tensor(step_ms_local, dtype=torch.float64, device=reduce_dev)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return [float(x) for x in t.cpu().tolist()]


def reduce_avg_losses(loss_tensors: list[torch.Tensor], device: torch.device, world: int) -> list[float]:
    if not loss_tensors:
        return []
    reduce_dev = device if (device.type == "cuda" and dist.is_initialized() and dist.get_backend() == "nccl") else torch.device("cpu")
    vals = [float(x.detach().item()) for x in loss_tensors]
    t = torch.tensor(vals, dtype=torch.float64, device=reduce_dev)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.AVG)
    return [float(x) for x in t.cpu().tolist()]


def summarize_parity_and_timing(
    shape_name: str,
    ref_losses: list[float],
    cand_losses: list[float],
    ref_ms_max: list[float],
    cand_ms_max: list[float],
    warmup_steps: int = 20,
) -> dict:
    assert len(ref_losses) == len(cand_losses) and len(ref_losses) > warmup_steps
    diffs = [abs(c - r) for c, r in zip(cand_losses, ref_losses)]
    signed = [c - r for c, r in zip(cand_losses, ref_losses)]
    rms = math.sqrt(sum(d * d for d in diffs) / max(1, len(diffs)))

    ref_post = sorted(ref_ms_max[warmup_steps:])
    cand_post = sorted(cand_ms_max[warmup_steps:])
    ref_med = ref_post[len(ref_post) // 2]
    cand_med = cand_post[len(cand_post) // 2]

    return {
        "shape": shape_name,
        "n_steps": len(ref_losses),
        "warmup_steps": warmup_steps,
        "timed_steps": len(ref_post),
        "ref_s1_loss": round(ref_losses[0], 6),
        "cand_s1_loss": round(cand_losses[0], 6),
        "step1_abs_dloss": round(diffs[0], 8),
        "max_abs_dloss": round(max(diffs), 6),
        "final_abs_dloss": round(diffs[-1], 6),
        "rms_dloss": round(rms, 6),
        "mean_signed_dloss": round(sum(signed) / len(signed), 6),
        "ref_final_loss": round(ref_losses[-1], 6),
        "cand_final_loss": round(cand_losses[-1], 6),
        "ref_med_ms_post20": round(ref_med, 3),
        "cand_med_ms_post20": round(cand_med, 3),
        "delta_ms": round(cand_med - ref_med, 3),
        "speedup_x": round(ref_med / max(1e-6, cand_med), 4),
    }


def _sync_dev(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_interleaved_abba(
    run_one_fn: Callable[[bool, torch.Tensor, torch.Tensor, int], None],
    fixed_batches: list[tuple[torch.Tensor, torch.Tensor]],
    slot_steps: int,
    rounds: int,
    device: torch.device,
    world: int,
) -> dict:
    """Counterbalanced paired-batch `(Ref->Cand, Cand->Ref)` (`AB-BA`, `zero_lr=True`).

    Within each pair, `Ref` and `Cand` execute on the 100% identical sequence of `(xb, cb)`
    batches and identical per-pair RNG seed (`0.0` varlen FA3 document-length variance),
    while alternating `(Ref, Cand)` and `(Cand, Ref)` across pairs cancels GPU thermal/clock drift
    and within-pair cache/allocator ordering bias.
    """
    ref_times: list[float] = []
    cand_times: list[float] = []
    nb = len(fixed_batches)
    assert nb >= 1
    non_block = (device.type == "cuda")
    rank_id = dist.get_rank() if (world > 1 and dist.is_initialized()) else 0

    def _run_slot(use_fast: bool, b_start: int, pair_seed: int) -> list[float]:
        set_lexical_backend(use_fast)
        torch.manual_seed(pair_seed)
        np.random.seed(pair_seed & 0x7FFFFFFF)
        if device.type == "cuda":
            torch.cuda.manual_seed(pair_seed)
        # 1 untimed transition step on `fixed_batches[b_start % nb]`
        xb0_src, cb0_src = fixed_batches[b_start % nb]
        xb0 = xb0_src if xb0_src.device == device else xb0_src.to(device, non_blocking=non_block)
        cb0 = cb0_src if cb0_src.device == device else cb0_src.to(device, non_blocking=non_block)
        _sync_dev(device)
        run_one_fn(use_fast, xb0, cb0, 10)
        _sync_dev(device)
        del xb0, cb0

        slot_ts: list[float] = []
        for j in range(slot_steps):
            xb_src, cb_src = fixed_batches[(b_start + 1 + j) % nb]
            xb = xb_src if xb_src.device == device else xb_src.to(device, non_blocking=non_block)
            cb = cb_src if cb_src.device == device else cb_src.to(device, non_blocking=non_block)
            _sync_dev(device)
            t0 = time.perf_counter()
            run_one_fn(use_fast, xb, cb, 10 + j)
            _sync_dev(device)
            slot_ts.append((time.perf_counter() - t0) * 1000.0)
            del xb, cb
        return slot_ts

    b_cursor = 0
    pair_idx = 0
    for _ in range(rounds):
        for cand_first in (False, True):
            p_seed = 990000 + pair_idx * 100 + rank_id
            if not cand_first:
                r_slot = _run_slot(False, b_cursor, p_seed)
                c_slot = _run_slot(True, b_cursor, p_seed)
            else:
                c_slot = _run_slot(True, b_cursor, p_seed)
                r_slot = _run_slot(False, b_cursor, p_seed)
            ref_times.extend(r_slot)
            cand_times.extend(c_slot)
            b_cursor += 1 + slot_steps
            pair_idx += 1

    ref_max_seq = reduce_max_step_ms(ref_times, device, world)
    cand_max_seq = reduce_max_step_ms(cand_times, device, world)
    paired_deltas = sorted(c - r for r, c in zip(ref_max_seq, cand_max_seq))
    wins = sum(1 for r, c in zip(ref_max_seq, cand_max_seq) if c < r)
    ref_max = sorted(ref_max_seq)
    cand_max = sorted(cand_max_seq)
    r_med = ref_max[len(ref_max) // 2]
    c_med = cand_max[len(cand_max) // 2]
    p_med = paired_deltas[len(paired_deltas) // 2]
    return {
        "abba_samples_per_mode": len(ref_max),
        "abba_ref_med_ms": round(r_med, 3),
        "abba_cand_med_ms": round(c_med, 3),
        "abba_delta_ms": round(c_med - r_med, 3),
        "abba_paired_med_delta_ms": round(p_med, 3),
        "abba_wins": f"{wins}/{len(ref_max_seq)}",
        "abba_speedup_x": round(r_med / max(1e-6, c_med), 4),
    }


def run_remaining_ladder_shapes(
    base_args,
    ctok,
    stream,
    surf_rows_all: torch.Tensor,
    phi_arr: np.ndarray,
    build_model_config_fn,
    ink_loader_cls,
    mtp_adapter_cls,
    step_wsd_fn,
    compute_aux_fn,
    rank: int,
    world: int,
    device: torch.device,
    t_proc0: float,
    wall_stop_s: float,
) -> list[dict]:
    """Benchmarks `gd_g1` vs `gd_g1 + A7-P2` across `300M`, `520M`, and `1.2B` official Rule 12 shapes."""
    results = []
    eos_id = int(ctok.eos_id)
    T = int(base_args.seq_len)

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

    steps_override_env = os.environ.get("A7_P2_STEPS_OVERRIDE")
    shapes_override_env = os.environ.get("A7_P2_SHAPES_OVERRIDE")
    if shapes_override_env == "tiny":
        shapes_iter = (
            ("300M", 2, 128, 256, 4, 2, 32, 16.0, 4, 2, 0, 3, 1),
        )
    else:
        shapes_iter = LADDER_SHAPES_AFTER_130M

    for (s_name, L, D, I, H, KV, hd, qk_clip, B_cfg, micro_cfg, ckpt_cfg, n_paired_cfg, abba_slot_cfg) in shapes_iter:
        n_paired = int(steps_override_env) if steps_override_env else int(n_paired_cfg)
        abba_slot = max(1, min(int(abba_slot_cfg), n_paired))
        # Broadcast wall-time check across all ranks
        bcast_dev = device if (device.type == "cuda" and dist.is_initialized() and dist.get_backend() == "nccl") else torch.device("cpu")
        go_flag = torch.tensor(
            [1 if (rank == 0 and (time.perf_counter() - t_proc0) < max(30.0, wall_stop_s - 600.0)) else 0],
            dtype=torch.int32,
            device=bcast_dev,
        )
        if world > 1 and dist.is_initialized():
            dist.broadcast(go_flag, src=0)
        if not bool(go_flag.item()):
            break

        _iaf = getattr(M, "inkling_attn_fused", None)
        if _iaf is not None:
            if hasattr(_iaf, "_GL_STATE"):
                _iaf._GL_STATE.clear()
            if hasattr(_iaf, "_BOUNDS_CACHE"):
                _iaf._BOUNDS_CACHE.clear()
            if hasattr(_iaf, "_BOUNDS_OWNER"):
                _iaf._BOUNDS_OWNER = (None, None, -1, -1)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch._dynamo.reset()

        B = max(world, int(B_cfg))
        if B % world != 0:
            B = ((B + world - 1) // world) * world
        bl = B // world
        micro = min(bl, max(1, int(micro_cfg)))
        while bl % micro != 0 and micro > 1:
            micro -= 1
        n_micro = bl // micro
        N_micro = micro * T
        total_steps = max(1, stream.n // B)

        ns = argparse.Namespace(**vars(base_args))
        ns.layers = L
        ns.hidden = D
        ns.inter = I
        ns.heads = H
        ns.kv_heads = KV
        ns.head_dim = hd
        ns.qk_l2_clip = qk_clip
        ns.batch = B
        ns.micro = micro
        ns.act_ckpt = ckpt_cfg

        if device.type == "cuda" and hasattr(inkling_static_sconv, "select_bwd_impl"):
            cs_list = sorted({int(D), int(KV) * int(hd)})
            ch = run_rank0_safe(
                lambda: inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=15)[0],
                rank=rank,
                world=world,
                label=f"select_bwd_impl[{s_name}]",
                fallback={},
            )
            inkling_static_sconv.BWD_IMPL.clear()
            inkling_static_sconv.BWD_IMPL.update(ch)

        if base_args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        set_lexical_backend(True)
        mcfg = build_model_config_fn(ns, ctok)
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(ns.seed)
        model.surface_rows = surf_rows_all
        fast_lexical.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        model.head_surface_rows = surf_rows_all
        fast_lexical.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
        if device.type == "cuda":
            CK.verify_dense_bf16_ce(ctok.vocab_size, D, device)

        batch_mult = float(B) / 16.0
        sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
        base_scale = ((512.0 / float(D)) ** 0.5) * float(ns.lr_mult) * sde_mult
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
        opt.warmup_compiled_helpers()

        mtp_cap_micro = max(16, min(int(ns.mtp_cap) // n_micro, N_micro))
        mtp_mod = mtp_adapter_cls(D, eps=mcfg["eps"]).to(device)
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
            return torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=(device.type == "cuda")
            )

        mtp_opt = _make_mtp_opt()
        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=D, device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)
        ce_chunk_eff = min(int(ns.ce_chunk), N_micro)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=D, device=device, world=world, surf_rows=model.head_surface_rows
        )
        gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]
        head_works: list = []

        def _step_fn(use_fast_lex: bool, ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
            set_lexical_backend(use_fast_lex)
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
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_fn(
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
            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

            opt.zero_grads()
            if use_fast_lex:
                fast_lexical.begin_step_embed_grad(model.embed.weight, model.surface_rows, n_micro=n_micro)
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
            head_works.clear()
            if gW_acc is not None:
                gW_acc.zero_()

            loss_step = torch.zeros((), dtype=torch.float32, device=device)
            args_nll_sum = torch.zeros((), dtype=torch.float32, device=device)
            args_cnt_sum = torch.zeros((), dtype=torch.float32, device=device)

            emb_det = None
            if mtp_active and not use_fast_lex:
                emb_det = stock_lexical.compose_vocab(model.embed.weight.detach(), model.surface_rows)
            W_det = opt.head_act.detach() if mtp_active else None

            for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
                is_last = (m_i == n_micro - 1)
                h = model.hidden(ids_1d, cu, mx)
                if head_drop_cur > 0.0 and model.training:
                    h = torch.nn.functional.dropout(h, p=head_drop_cur, training=True)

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

                args_nll_sum = args_nll_sum + args_stats_out[0]
                args_cnt_sum = args_cnt_sum + args_stats_out[1]
                loss_step = loss_step + loss_m.detach()

                tot_m = loss_m
                if mtp_active:
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        if use_fast_lex:
                            e1_2 = fast_lexical.gather_mtp(tgt_1d, idx2, 0, model.embed.weight, model.surface_rows)
                        else:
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
                        if use_fast_lex:
                            e1_3, e2_3 = fast_lexical.gather_mtp(tgt_1d, idx3, (0, 1), model.embed.weight, model.surface_rows)
                        else:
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

            if use_fast_lex:
                fast_lexical.finish_step_embed_grad()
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

            _ = float((args_nll_sum / args_cnt_sum.clamp(min=1.0)).item())
            return loss_step.detach()

        # Untimed compile warmup for BOTH backends (`zero_lr=True`), keeping `fixed_batches` on CPU (`0` extra GPU HBM)
        warm_loader = ink_loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=(device.type == "cuda"))
        fixed_batches = [warm_loader.next(torch.device("cpu")) for _ in range(8)]
        warm_loader.stop()

        if base_args.compile and device.type == "cuda":
            wb_ids = fixed_batches[0][0].to(device, non_blocking=True)
            wb_cats = fixed_batches[0][1].to(device, non_blocking=True)
            _sync_dev(device)
            _step_fn(False, wb_ids, wb_cats, 1, zero_lr=True)
            _step_fn(True, wb_ids, wb_cats, 1, zero_lr=True)
            _sync_dev(device)
            del wb_ids, wb_cats

        def _reset_state():
            nonlocal mtp_opt
            model.init_weights(ns.seed)
            fast_lexical.zero_non_owner_(model.embed.weight.data, surf_rows_all)
            fast_lexical.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
            mtp_mod.init_weights(ns.seed)
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()
            torch.manual_seed(133700 + ns.seed * 100 + rank)
            np.random.seed(133700 + ns.seed * 100 + rank)
            if device.type == "cuda":
                torch.cuda.manual_seed(133700 + ns.seed * 100 + rank)

        w_skip = min(20, max(1, n_paired - 1))

        # 1. Run `gd_g1` / `gd_g1h128` (stock lexical) for `n_paired` steps from `seed=0`
        set_lexical_backend(False)
        _reset_state()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        ref_loader = ink_loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=(device.type == "cuda"))
        ref_loss_ts, ref_ms_loc = [], []
        for s_i in range(n_paired):
            xb, cb = ref_loader.next(device)
            _sync_dev(device)
            t0 = time.perf_counter()
            lv = _step_fn(False, xb, cb, s_i + 1, zero_lr=False)
            _sync_dev(device)
            ref_ms_loc.append((time.perf_counter() - t0) * 1000.0)
            ref_loss_ts.append(lv)
            del xb, cb
        ref_loader.stop()
        ref_losses = reduce_avg_losses(ref_loss_ts, device, world)
        ref_loss_ts = []
        ref_peak_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        ref_rsv_gb = (torch.cuda.max_memory_reserved(device) / (2 ** 30)) if device.type == "cuda" else 0.0

        # 2. Run `gd_g1` / `gd_g1h128` + `A7-P2` (fast lexical) for `n_paired` steps from identical `seed=0`
        set_lexical_backend(True)
        _reset_state()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        cand_loader = ink_loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=(device.type == "cuda"))
        cand_loss_ts, cand_ms_loc = [], []
        for s_i in range(n_paired):
            xb, cb = cand_loader.next(device)
            _sync_dev(device)
            t0 = time.perf_counter()
            lv = _step_fn(True, xb, cb, s_i + 1, zero_lr=False)
            _sync_dev(device)
            cand_ms_loc.append((time.perf_counter() - t0) * 1000.0)
            cand_loss_ts.append(lv)
            del xb, cb
        cand_loader.stop()
        cand_losses = reduce_avg_losses(cand_loss_ts, device, world)
        cand_loss_ts = []
        cand_peak_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        cand_rsv_gb = (torch.cuda.max_memory_reserved(device) / (2 ** 30)) if device.type == "cuda" else 0.0

        ref_ms_max = reduce_max_step_ms(ref_ms_loc, device, world)
        cand_ms_max = reduce_max_step_ms(cand_ms_loc, device, world)
        summary = summarize_parity_and_timing(s_name, ref_losses, cand_losses, ref_ms_max, cand_ms_max, warmup_steps=w_skip)

        # 3. Interleaved ABBA check (`zero_lr=True`) to eliminate any GPU thermal drift
        abba = run_interleaved_abba(
            lambda uf, xb, cb, st_i: _step_fn(uf, xb, cb, st_i, zero_lr=True),
            fixed_batches,
            slot_steps=abba_slot,
            rounds=2,
            device=device,
            world=world,
        )
        pc = model.param_counts()
        summary.update(abba)
        summary.update({
            "layers": L,
            "hidden": D,
            "inter": I,
            "heads": H,
            "kv_heads": KV,
            "head_dim": hd,
            "batch": B,
            "micro": micro,
            "n_micro": n_micro,
            "act_ckpt": ckpt_cfg,
            "total_params": pc["total_params"],
            "non_embed_params": pc["non_embed_params"],
            "ref_peak_mem_gb": round(ref_peak_gb, 3),
            "cand_peak_mem_gb": round(cand_peak_gb, 3),
            "ref_rsv_mem_gb": round(ref_rsv_gb, 3),
            "cand_rsv_mem_gb": round(cand_rsv_gb, 3),
            "saved_mem_mb": round((ref_peak_gb - cand_peak_gb) * 1024.0, 1),
        })
        if rank == 0:
            print("A7_P2_LADDER_SHAPE", json.dumps(summary), flush=True)
        results.append(summary)

        fixed_batches = mtp_flat_views = mtp_params = mtp_zero_amask = args_stats_out = head_works = None
        _step_fn = _reset_state = None
        model = opt = mtp_mod = mtp_opt = mtp_ws = ce_ws = gW_acc = mtp_flat_buf = None
        if _iaf is not None:
            if hasattr(_iaf, "_GL_STATE"):
                _iaf._GL_STATE.clear()
            if hasattr(_iaf, "_BOUNDS_CACHE"):
                _iaf._BOUNDS_CACHE.clear()
            if hasattr(_iaf, "_BOUNDS_OWNER"):
                _iaf._BOUNDS_OWNER = (None, None, -1, -1)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    set_lexical_backend(True)
    return results
