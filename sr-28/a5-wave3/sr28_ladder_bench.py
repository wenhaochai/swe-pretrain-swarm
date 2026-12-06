"""Full 8-GPU SM90 verification & 4-shape DDP benchmark for Unified Area A5 (`sr-28` Part A + `sr-37` Part B + `sr-38` Part C).

Covers all 5 kernel acceptance gates in a single 8xH100 run:
  (a) On-GPU SM90 unit tests (with `allow_tf32=False`) across `D in (512, 768, 1024, 2048)` and `NB in (0, 1, 3, 7)`:
      - FP32 `rms_norm_bf16` / `unweighted_rms_norm_bf16` (`Part B` fwd + `Part A` bwd),
      - FP32 1-way & 3-way `block_attn_res` / `block_attn_res_rms_norm` / `block_attn_res_rms_norm_3way`
        (`Part B` interleaved fwd + `Part A` zero-spill bwd, including `query_3=None` `_TritonRMSNorm3WayFn`),
      - FP32 `Part B` `embed_norm_and_smear` forward & backward vs exact PyTorch reference,
      - FP32 `Part C` `fused_q_rel_clip` & `fused_kv_clip_norm` forward & backward across all 4 ladder head geometries,
      - SM90 hardware BF16 `G8` in-kernel multi-consumer gradient accumulation (`G8Tap`, `g8_tap`, `g8_sink`) vs
        eager PyTorch autograd across a 3-stage transformer block chain,
      - `torch.inference_mode()` & `torch.no_grad()` (`STORE_AUX=False`) exact `0.0` byte match vs `enable_grad()`,
      - Isolated SM90 CUDA-event per-microbatch kernel benchmark (`STOCK` vs `A5`) across all 4 ladder topologies.
  (b) 200-step `seed=0` loss-curve parity on `130M` (`step1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`,
      `final |dLoss| <= 0.01`) + 3-step exact optimizer-step parity (`steps 1..3`) on `300M`, `520M`, `1.2B` (`ckpt=1`).
  (c) Post-20-warmup-step max-over-8-ranks `ms/step` median (paired-batch interleaved `ABBA`: `STOCK -> A5 -> A5 -> STOCK`)
      across all 4 official ladder shapes (`130M`, `300M`, `520M`, `1.2B` with `gd_g1h128`) under full 8-rank NCCL DDP.
  (d) Real `130M` checkpoint saved at step 200 for live judge `torch.inference_mode()` scoring.
  (e) On-GPU `state_dict()` and `rank_state_dict()` / `load_rank_state_dict()` key & value round-trip verification.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib
import json
import math
import os
import statistics
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_attnres_v2 as A5_IAR2
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import stock_inkling_attnres_v2 as STOCK_IAR2

try:
    import sr37_attnres_fwd_smear as _SR37
except Exception:
    _SR37 = None

try:
    import sr38_qk_clip_norm as _SR38
except Exception:
    _SR38 = None

# Official 4 ladder shapes:
# (name, layers, hidden, inter, heads, kv_heads, head_dim, batch, micro, act_ckpt, qk_l2_clip, warmup_steps, leg_steps)
OFFICIAL_LADDER = (
    ("130M", 12,  512,  576,  8, 2,  64, 16, 2, 0, 16.0, 20, 15),
    ("300M", 12,  768, 2688, 12, 4,  64, 16, 2, 0, 16.0, 20, 15),
    ("520M", 24, 1024, 3328, 16, 4,  64, 32, 1, 0, 16.0, 20, 10),
    ("1.2B", 18, 2048, 5696, 16, 4, 128, 32, 1, 1, 16.0, 20,  8),
)


def set_a5_mode(enabled: bool) -> None:
    """Switches Unified Area A5 (`Part A` + `Part B` + `Part C`) vs stock `gd_g1` / `gd_g1h128`."""
    iar = A5_IAR2 if enabled else STOCK_IAR2
    M._IAR2 = iar
    M._BLOCK_AR = iar.block_attn_res if iar is not None else M._block_attn_res_impl
    M.A5_EAGER_RMS = bool(enabled)
    M.G2_EPILOGUE = bool(enabled or getattr(M, "G2_KERNEL", False))
    M.G8_ACCUM = bool(enabled)
    if A5_IAR2 is not None and hasattr(A5_IAR2, "G9_BOUNDARY"):
        A5_IAR2.G9_BOUNDARY = bool(enabled)
    if _SR37 is not None:
        _SR37.ENABLED = bool(enabled)
    if _SR38 is not None:
        _SR38.set_enabled(bool(enabled))


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def summarize_ms(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "median": float("nan"), "mean": float("nan"), "p10": float("nan"), "p90": float("nan")}
    return {
        "n": len(vals),
        "median": round(statistics.median(vals), 2),
        "mean": round(statistics.mean(vals), 2),
        "p10": round(_pct(vals, 0.10), 2),
        "p90": round(_pct(vals, 0.90), 2),
    }


def _cuda_median_ms(fn, warmup: int = 8, reps: int = 25, is_cuda: bool = True) -> float:
    if not is_cuda:
        fn()
        t0 = time.perf_counter()
        fn()
        return round((time.perf_counter() - t0) * 1000.0, 3)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        times.append(float(e0.elapsed_time(e1)))
    return round(statistics.median(times), 3)


def run_gpu_sm90_unit_tests(device: torch.device) -> dict:
    """Gate 12(a)/(d) SM90 unit tests + isolated per-microbatch `STOCK` vs `Unified A5` kernel timings.

    Temporarily disables CUDA TF32 matmuls so PyTorch FP32 reference `F.linear` in `_block_attn_res_impl`
    computes true IEEE-754 FP32 rather than 10-bit-mantissa TF32.
    """
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        return _run_gpu_sm90_unit_tests_inner(device)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _run_gpu_sm90_unit_tests_inner(device: torch.device) -> dict:
    set_a5_mode(True)
    if os.environ.get("TRITON_INTERPRET") == "1" and _SR37 is not None:
        _SR37._FORCE_TRITON = True

    g = torch.Generator(device=device).manual_seed(20261204)
    eps = 1e-6
    N_u = 9 if device.type != "cuda" else 513  # non-multiple of CTA chunk to exercise tail rows

    max_fp32_fwd = 0.0
    max_fp32_bwd = 0.0
    max_fp32_param_rel = 0.0
    max_inf_diff = 0.0
    fp32_cases = 0

    def _upd_param_rel(gr: torch.Tensor, gt: torch.Tensor) -> None:
        nonlocal max_fp32_param_rel
        rel = float((gr - gt).abs().max().item()) / max(1.0, float(gr.abs().max().item()))
        if rel > max_fp32_param_rel:
            max_fp32_param_rel = rel

    # 1. FP32 forward & backward parity vs PyTorch reference across D in (512, 768, 1024, 2048) & NB in (0, 1, 3, 7)
    for D in (512, 768, 1024, 2048):
        # 1a. rms_norm_bf16 + unweighted_rms_norm_bf16 (`Part B` fwd + `Part A` bwd)
        for weighted in (True, False):
            x0 = torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32)
            w0 = torch.randn((D,), generator=g, device=device, dtype=torch.float32) if weighted else None
            dy = torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32)

            xr = x0.clone().requires_grad_(True)
            wr = w0.clone().requires_grad_(True) if w0 is not None else None
            yr = F.rms_norm(xr, (D,), weight=wr, eps=eps)
            yr.backward(dy)

            xt = x0.clone().requires_grad_(True)
            wt = w0.clone().requires_grad_(True) if w0 is not None else None
            yt = (
                A5_IAR2.rms_norm_bf16(xt, wt, eps, out_dtype=torch.float32)
                if weighted
                else A5_IAR2.unweighted_rms_norm_bf16(xt, eps, out_dtype=torch.float32)
            )
            yt.backward(dy)

            fd = float((yr - yt).abs().max().item())
            bd = float((xr.grad - xt.grad).abs().max().item())
            if wr is not None:
                _upd_param_rel(wr.grad, wt.grad)
            max_fp32_fwd = max(max_fp32_fwd, fd)
            max_fp32_bwd = max(max_fp32_bwd, bd)
            fp32_cases += 1

            xb = x0.to(torch.bfloat16)
            wb = w0.to(torch.bfloat16) if w0 is not None else None
            if weighted:
                y_eg = A5_IAR2.rms_norm_bf16(xb.detach().requires_grad_(True), wb, eps, out_dtype=torch.bfloat16).detach()
                with torch.no_grad():
                    y_ng = A5_IAR2.rms_norm_bf16(xb, wb, eps, out_dtype=torch.bfloat16)
                with torch.inference_mode():
                    y_im = A5_IAR2.rms_norm_bf16(xb.clone(), wb.clone(), eps, out_dtype=torch.bfloat16)
            else:
                y_eg = A5_IAR2.unweighted_rms_norm_bf16(xb.detach().requires_grad_(True), eps, out_dtype=torch.bfloat16).detach()
                with torch.no_grad():
                    y_ng = A5_IAR2.unweighted_rms_norm_bf16(xb, eps, out_dtype=torch.bfloat16)
                with torch.inference_mode():
                    y_im = A5_IAR2.unweighted_rms_norm_bf16(xb.clone(), eps, out_dtype=torch.bfloat16)
            max_inf_diff = max(
                max_inf_diff,
                float((y_eg.float() - y_ng.float()).abs().max().item()),
                float((y_eg.float() - y_im.float()).abs().max().item()),
            )

        # 1b. `query_3=None` 3-way RMSNorm (`_TritonRMSNorm3WayFn`: `Part B` 3-way fwd + `Part A` bwd)
        x3w = torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32)
        w3w = tuple(torch.randn((D,), generator=g, device=device, dtype=torch.float32) for _ in range(3))
        dy3w = tuple(torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32) for _ in range(3))
        xr3w = x3w.clone().requires_grad_(True)
        wr3w = tuple(w.clone().requires_grad_(True) for w in w3w)
        or0, or1, or2 = F.rms_norm(xr3w, (D,), weight=wr3w[0], eps=eps), F.rms_norm(xr3w, (D,), weight=wr3w[1], eps=eps), F.rms_norm(xr3w, (D,), weight=wr3w[2], eps=eps)
        torch.autograd.backward((or0, or1, or2), dy3w)
        xt3w = x3w.clone().requires_grad_(True)
        wt3w = tuple(w.clone().requires_grad_(True) for w in w3w)
        ot0, ot1, ot2 = A5_IAR2.block_attn_res_rms_norm_3way([], xt3w, None, wt3w[0], wt3w[1], wt3w[2], eps, torch.float32)
        torch.autograd.backward((ot0, ot1, ot2), dy3w)
        max_fp32_fwd = max(max_fp32_fwd, float((or0 - ot0).abs().max().item()), float((or1 - ot1).abs().max().item()), float((or2 - ot2).abs().max().item()))
        max_fp32_bwd = max(
            max_fp32_bwd,
            float((xr3w.grad - xt3w.grad).abs().max().item()),
        )
        for wr_i, wt_i in zip(wr3w, wt3w):
            _upd_param_rel(wr_i.grad, wt_i.grad)
        fp32_cases += 1

        # 1c. `Part B` `embed_norm_and_smear` FP32 fwd & bwd + BF16 `inference_mode`
        if _SR37 is not None and _SR37.use_triton(x3w, 0):
            sm_w = torch.randn((D,), generator=g, device=device, dtype=torch.float32)
            sm_p = torch.randn((D,), generator=g, device=device, dtype=torch.float32) * 0.1
            sm_b = torch.randn((1,), generator=g, device=device, dtype=torch.float32)
            same1 = (torch.rand((N_u - 1, 1), generator=g, device=device, dtype=torch.float32) > 0.15).to(torch.float32)
            dy_sm = torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32)

            xs_r = x3w.clone().requires_grad_(True)
            ws_r = sm_w.clone().requires_grad_(True)
            ps_r = sm_p.clone().requires_grad_(True)
            bs_r = sm_b.clone().requires_grad_(True)
            hn_r = F.rms_norm(xs_r, (D,), weight=ws_r, eps=eps)
            gsm_r = 0.20 * torch.sigmoid(F.linear(hn_r, ps_r.unsqueeze(0)) + bs_r)
            prev_r = F.pad(hn_r[:-1] * same1, (0, 0, 1, 0))
            ysm_r = (1.0 - gsm_r) * hn_r + gsm_r * prev_r
            ysm_r.backward(dy_sm)

            xs_t = x3w.clone().requires_grad_(True)
            ws_t = sm_w.clone().requires_grad_(True)
            ps_t = sm_p.clone().requires_grad_(True)
            bs_t = sm_b.clone().requires_grad_(True)
            ysm_t = _SR37.embed_norm_and_smear(xs_t, ws_t, ps_t, bs_t, same1, eps, torch.float32)
            ysm_t.backward(dy_sm)

            max_fp32_fwd = max(max_fp32_fwd, float((ysm_r - ysm_t).abs().max().item()))
            max_fp32_bwd = max(
                max_fp32_bwd,
                float((xs_r.grad - xs_t.grad).abs().max().item()),
            )
            _upd_param_rel(ws_r.grad, ws_t.grad)
            _upd_param_rel(ps_r.grad, ps_t.grad)
            _upd_param_rel(bs_r.grad, bs_t.grad)
            fp32_cases += 1

            xb_sm = x3w.to(torch.bfloat16)
            ysm_eg = _SR37.embed_norm_and_smear(xb_sm.detach().requires_grad_(True), sm_w, sm_p, sm_b, same1, eps, torch.bfloat16).detach()
            with torch.no_grad():
                ysm_ng = _SR37.embed_norm_and_smear(xb_sm, sm_w, sm_p, sm_b, same1, eps, torch.bfloat16)
            with torch.inference_mode():
                ysm_im = _SR37.embed_norm_and_smear(xb_sm.clone(), sm_w.clone(), sm_p.clone(), sm_b.clone(), same1.clone(), eps, torch.bfloat16)
            max_inf_diff = max(
                max_inf_diff,
                float((ysm_eg.float() - ysm_ng.float()).abs().max().item()),
                float((ysm_eg.float() - ysm_im.float()).abs().max().item()),
            )

        # 1d. 1-way & 3-way BlockAttnRes (`Part B` fwd + `Part A` bwd) across NB in (0, 1, 3, 7)
        for nb in (0, 1, 3, 7):
            p0 = torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32)
            blks0 = [torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32) for _ in range(nb)]
            for fuse_ln in (False, True):
                # 1-way
                q1_0 = torch.randn((D,), generator=g, device=device, dtype=torch.float32) * 0.25
                w1_0 = torch.randn((D,), generator=g, device=device, dtype=torch.float32) if fuse_ln else None
                dy1 = torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32)

                pr = p0.clone().requires_grad_(True)
                br = [b.clone().requires_grad_(True) for b in blks0]
                qr = q1_0.clone().requires_grad_(True)
                wr = w1_0.clone().requires_grad_(True) if fuse_ln else None
                ar_r = M._block_attn_res_impl(br, pr, qr, eps)
                yr = F.rms_norm(ar_r, (D,), weight=wr, eps=eps) if fuse_ln else ar_r
                yr.backward(dy1)

                pt = p0.clone().requires_grad_(True)
                bt = [b.clone().requires_grad_(True) for b in blks0]
                qt = q1_0.clone().requires_grad_(True)
                wt = w1_0.clone().requires_grad_(True) if fuse_ln else None
                yt = (
                    A5_IAR2.block_attn_res_rms_norm(bt, pt, qt, wt, eps, torch.float32)
                    if fuse_ln
                    else A5_IAR2.block_attn_res(bt, pt, qt, eps)
                )
                yt.backward(dy1)

                fd = float((yr - yt).abs().max().item())
                bd = float((pr.grad - pt.grad).abs().max().item())
                _upd_param_rel(qr.grad, qt.grad)
                if wr is not None:
                    _upd_param_rel(wr.grad, wt.grad)
                for b_r, b_t in zip(br, bt):
                    bd = max(bd, float((b_r.grad - b_t.grad).abs().max().item()))
                max_fp32_fwd = max(max_fp32_fwd, fd)
                max_fp32_bwd = max(max_fp32_bwd, bd)
                fp32_cases += 1

                # 3-way
                q3_0 = torch.randn((3, 1, D), generator=g, device=device, dtype=torch.float32) * 0.25
                w3_0 = tuple(torch.randn((D,), generator=g, device=device, dtype=torch.float32) for _ in range(3)) if fuse_ln else None
                dy3 = tuple(torch.randn((N_u, D), generator=g, device=device, dtype=torch.float32) for _ in range(3))

                pr3 = p0.clone().requires_grad_(True)
                br3 = [b.clone().requires_grad_(True) for b in blks0]
                qr3 = q3_0.clone().requires_grad_(True)
                wr3 = tuple(w.clone().requires_grad_(True) for w in w3_0) if fuse_ln else None
                o0_r, o1_r, o2_r = M._block_attn_res_impl(br3, pr3, qr3, eps)
                if fuse_ln:
                    o0_r = F.rms_norm(o0_r, (D,), weight=wr3[0], eps=eps)
                    o1_r = F.rms_norm(o1_r, (D,), weight=wr3[1], eps=eps)
                    o2_r = F.rms_norm(o2_r, (D,), weight=wr3[2], eps=eps)
                torch.autograd.backward((o0_r, o1_r, o2_r), dy3)

                pt3 = p0.clone().requires_grad_(True)
                bt3 = [b.clone().requires_grad_(True) for b in blks0]
                qt3 = q3_0.clone().requires_grad_(True)
                wt3 = tuple(w.clone().requires_grad_(True) for w in w3_0) if fuse_ln else None
                o0_t, o1_t, o2_t = (
                    A5_IAR2.block_attn_res_rms_norm_3way(bt3, pt3, qt3, wt3[0], wt3[1], wt3[2], eps, torch.float32)
                    if fuse_ln
                    else A5_IAR2.block_attn_res(bt3, pt3, qt3, eps)
                )
                torch.autograd.backward((o0_t, o1_t, o2_t), dy3)

                fd3 = max(
                    float((o0_r - o0_t).abs().max().item()),
                    float((o1_r - o1_t).abs().max().item()),
                    float((o2_r - o2_t).abs().max().item()),
                )
                bd3 = float((pr3.grad - pt3.grad).abs().max().item())
                _upd_param_rel(qr3.grad, qt3.grad)
                if wr3 is not None:
                    for w_r, w_t in zip(wr3, wt3):
                        _upd_param_rel(w_r.grad, w_t.grad)
                for b_r, b_t in zip(br3, bt3):
                    bd3 = max(bd3, float((b_r.grad - b_t.grad).abs().max().item()))
                max_fp32_fwd = max(max_fp32_fwd, fd3)
                max_fp32_bwd = max(max_fp32_bwd, bd3)
                fp32_cases += 1

                if fuse_ln and nb in (0, 3, 7):
                    pb = p0.to(torch.bfloat16)
                    bb = [b.to(torch.bfloat16) for b in blks0]
                    qb = q3_0.clone()
                    wb3 = tuple(w.clone() for w in w3_0)
                    eg3 = A5_IAR2.block_attn_res_rms_norm_3way(
                        bb, pb.detach().requires_grad_(True), qb, wb3[0], wb3[1], wb3[2], eps, torch.bfloat16
                    )
                    with torch.no_grad():
                        ng3 = A5_IAR2.block_attn_res_rms_norm_3way(bb, pb, qb, wb3[0], wb3[1], wb3[2], eps, torch.bfloat16)
                    with torch.inference_mode():
                        im3 = A5_IAR2.block_attn_res_rms_norm_3way(
                            [b.clone() for b in bb], pb.clone(), qb.clone(), wb3[0].clone(), wb3[1].clone(), wb3[2].clone(), eps, torch.bfloat16
                        )
                    for e_i, n_i, m_i in zip(eg3, ng3, im3):
                        max_inf_diff = max(
                            max_inf_diff,
                            float((e_i.float() - n_i.float()).abs().max().item()),
                            float((e_i.float() - m_i.float()).abs().max().item()),
                        )

    # 1e. `Part C` (`sr38_qk_clip_norm` v2 unified `fused_qkv_rel_clip_norm` + standalone ops) FP32 fwd/bwd + BF16 `inference_mode`
    if _SR38 is not None:
        for H_c, KV_c, hd_c, qk_c in ((8, 2, 64, 16.0), (12, 4, 64, 16.0), (16, 4, 64, 16.0), (16, 4, 128, 16.0)):
            dr_c = 16
            rel_c = 4.0
            for use_ls in (False, True):
                q0 = torch.randn((N_u, H_c, hd_c), generator=g, device=device, dtype=torch.float32) * 3.5
                qs0 = torch.randn((1, H_c, hd_c), generator=g, device=device, dtype=torch.float32)
                r0 = torch.randn((N_u, H_c, dr_c), generator=g, device=device, dtype=torch.float32) * 2.0
                rs0 = torch.randn((1, H_c, dr_c), generator=g, device=device, dtype=torch.float32)
                k0 = torch.randn((N_u, KV_c, hd_c), generator=g, device=device, dtype=torch.float32) * 3.5
                v0 = torch.randn((N_u, KV_c, hd_c), generator=g, device=device, dtype=torch.float32)
                ls0 = (torch.rand((N_u,), generator=g, device=device, dtype=torch.float32) + 0.8) if use_ls else None
                dq0 = torch.randn((N_u, H_c, hd_c), generator=g, device=device, dtype=torch.float32)
                dr0 = torch.randn((N_u, H_c, dr_c), generator=g, device=device, dtype=torch.float32)
                dk0 = torch.randn((N_u, KV_c, hd_c), generator=g, device=device, dtype=torch.float32)
                dv0 = torch.randn((N_u, KV_c, hd_c), generator=g, device=device, dtype=torch.float32)

                _SR38.set_enabled(False)
                q_r = q0.clone().requires_grad_(True)
                qs_r = qs0.clone().requires_grad_(True)
                rl_r = r0.clone().requires_grad_(True)
                rs_r = rs0.clone().requires_grad_(True)
                k_r = k0.clone().requires_grad_(True)
                v_r = v0.clone().requires_grad_(True)
                qo_r, ko_r, vo_r, ro_r = _SR38.fused_qkv_rel_clip_norm(
                    q_r, qs_r, rl_r, rs_r, k_r, v_r, qk_c, rel_c, eps, ls0
                )
                torch.autograd.backward((qo_r, ko_r, vo_r, ro_r), (dq0, dk0, dv0, dr0))

                _SR38.set_enabled(True)
                q_t = q0.clone().requires_grad_(True)
                qs_t = qs0.clone().requires_grad_(True)
                rl_t = r0.clone().requires_grad_(True)
                rs_t = rs0.clone().requires_grad_(True)
                k_t = k0.clone().requires_grad_(True)
                v_t = v0.clone().requires_grad_(True)
                qo_t, ko_t, vo_t, ro_t = _SR38.fused_qkv_rel_clip_norm(
                    q_t, qs_t, rl_t, rs_t, k_t, v_t, qk_c, rel_c, eps, ls0
                )
                torch.autograd.backward((qo_t, ko_t, vo_t, ro_t), (dq0, dk0, dv0, dr0))

                max_fp32_fwd = max(
                    max_fp32_fwd,
                    float((qo_r - qo_t).abs().max().item()),
                    float((ro_r - ro_t).abs().max().item()),
                    float((ko_r - ko_t).abs().max().item()),
                    float((vo_r - vo_t).abs().max().item()),
                )
                max_fp32_bwd = max(
                    max_fp32_bwd,
                    float((q_r.grad - q_t.grad).abs().max().item()),
                    float((rl_r.grad - rl_t.grad).abs().max().item()),
                    float((k_r.grad - k_t.grad).abs().max().item()),
                    float((v_r.grad - v_t.grad).abs().max().item()),
                )
                _upd_param_rel(qs_r.grad, qs_t.grad)
                _upd_param_rel(rs_r.grad, rs_t.grad)
                fp32_cases += 1

                qb_c = q0.to(torch.bfloat16)
                rb_c = r0.to(torch.bfloat16)
                kb_c = k0.to(torch.bfloat16)
                vb_c = v0.to(torch.bfloat16)
                eg_qkv = _SR38.fused_qkv_rel_clip_norm(
                    qb_c.detach().requires_grad_(True), qs0, rb_c, rs0, kb_c, vb_c, qk_c, rel_c, eps, ls0
                )
                with torch.inference_mode():
                    im_qkv = _SR38.fused_qkv_rel_clip_norm(
                        qb_c.clone(), qs0.clone(), rb_c.clone(), rs0.clone(),
                        kb_c.clone(), vb_c.clone(), qk_c, rel_c, eps,
                        ls0.clone() if ls0 is not None else None,
                    )
                for e_i, m_i in zip(eg_qkv, im_qkv):
                    max_inf_diff = max(max_inf_diff, float((e_i.float() - m_i.float()).abs().max().item()))

    if max_fp32_fwd > 5e-5 or max_fp32_bwd > 1e-4 or max_fp32_param_rel > 5e-5 or max_inf_diff > 0.0:
        raise RuntimeError(
            f"SM90 Gate 12(a)/(d) unit test failed: fp32_fwd={max_fp32_fwd:.3e}, "
            f"fp32_bwd={max_fp32_bwd:.3e}, fp32_param_rel={max_fp32_param_rel:.3e}, inf_diff={max_inf_diff:.3e}"
        )

    # 2. Exact FP32 & SM90 BF16 G8 in-kernel multi-consumer gradient accumulation vs eager autograd
    max_g8_fp32_diff = 0.0
    max_g8_fp32_param_rel = 0.0
    max_g8_bf16_diff = 0.0
    N_g = 8 if device.type != "cuda" else 1024

    def _acc_g8_diff(t_e: torch.Tensor, t_g: torch.Tensor, dt_cur: torch.dtype):
        nonlocal max_g8_fp32_diff, max_g8_fp32_param_rel, max_g8_bf16_diff
        diff_v = float((t_e.float() - t_g.float()).abs().max().item())
        if dt_cur == torch.float32:
            if t_e.ndim == 2 and t_e.shape[0] == N_g:
                max_g8_fp32_diff = max(max_g8_fp32_diff, diff_v)
            else:
                rel_v = diff_v / max(1.0, float(t_e.float().abs().max().item()))
                max_g8_fp32_param_rel = max(max_g8_fp32_param_rel, rel_v)
        else:
            max_g8_bf16_diff = max(max_g8_bf16_diff, diff_v)

    for D in (512, 768, 1024, 2048):
        for dt_g in (torch.float32, torch.bfloat16):
            h_init = torch.randn((N_g, D), generator=g, device=device, dtype=dt_g)
            wq1 = torch.randn((D, D), generator=g, device=device, dtype=dt_g) * (D ** -0.5)
            wog1 = torch.randn((D, D), generator=g, device=device, dtype=dt_g) * (D ** -0.5)
            wm1 = torch.randn((D, D), generator=g, device=device, dtype=dt_g) * (D ** -0.5)
            wq3 = torch.randn((D, D), generator=g, device=device, dtype=dt_g) * (D ** -0.5)
            wk3 = torch.randn((D, D), generator=g, device=device, dtype=dt_g) * (D ** -0.5)
            wv3 = torch.randn((D, D), generator=g, device=device, dtype=dt_g) * (D ** -0.5)
            wog3 = torch.randn((D, D), generator=g, device=device, dtype=dt_g) * (D ** -0.5)
            wm3 = torch.randn((D, D), generator=g, device=device, dtype=dt_g) * (D ** -0.5)
            q_s = torch.randn((D,), generator=g, device=device, dtype=torch.float32) * 0.2
            q_m1 = torch.randn((D,), generator=g, device=device, dtype=torch.float32) * 0.2
            q_f3 = torch.randn((3, 1, D), generator=g, device=device, dtype=torch.float32) * 0.2
            q_m3 = torch.randn((D,), generator=g, device=device, dtype=torch.float32) * 0.2
            ln_in1 = torch.ones((D,), device=device, dtype=torch.float32)
            ln_p1 = torch.ones((D,), device=device, dtype=torch.float32)
            ln_q3 = torch.ones((D,), device=device, dtype=torch.float32)
            ln_k3 = torch.ones((D,), device=device, dtype=torch.float32)
            ln_v3 = torch.ones((D,), device=device, dtype=torch.float32)
            ln_p3 = torch.ones((D,), device=device, dtype=torch.float32)
            dout = torch.randn((N_g, D), generator=g, device=device, dtype=dt_g)

            def _chain(use_g8: bool):
                h0 = h_init.clone().requires_grad_(True)
                q_s_p = q_s.clone().requires_grad_(True)
                q_m1_p = q_m1.clone().requires_grad_(True)
                q_f3_p = q_f3.clone().requires_grad_(True)
                q_m3_p = q_m3.clone().requires_grad_(True)
                nbr0 = A5_IAR2.unweighted_rms_norm_bf16(h0, eps, dt_g)
                if use_g8:
                    nbr0 = A5_IAR2.g8_sink(nbr0)
                blocks = [nbr0]
                th1 = A5_IAR2.G8Tap() if use_g8 else None
                tq1 = A5_IAR2.G8Tap() if use_g8 else None
                qin1 = A5_IAR2.block_attn_res_rms_norm(blocks, h0, q_s_p, ln_in1, eps, dt_g, dp_tap=th1, dy_tap=tq1)
                a1 = F.linear(qin1, wq1).float()
                qg1 = A5_IAR2.g8_tap(qin1, tq1) if use_g8 else qin1
                br1 = A5_IAR2.g8_tap(h0, th1) if use_g8 else h0
                res1 = br1.float() + a1 * torch.sigmoid(F.linear(qg1, wog1).float())
                tr1 = A5_IAR2.G8Tap() if use_g8 else None
                mh1 = A5_IAR2.block_attn_res_rms_norm(blocks, res1, q_m1_p, ln_p1, eps, dt_g, dp_tap=tr1)
                res1_g = A5_IAR2.g8_tap(res1, tr1) if use_g8 else res1
                h1 = (res1_g + F.linear(mh1, wm1).float()).to(dt_g)
                th2 = A5_IAR2.G8Tap() if use_g8 else None
                tq2 = A5_IAR2.G8Tap() if use_g8 else None
                qi, ki, vi = A5_IAR2.block_attn_res_rms_norm_3way(
                    blocks, h1, q_f3_p, ln_q3, ln_k3, ln_v3, eps, dt_g, dp_tap=th2, dy_tap=tq2
                )
                a2 = (F.linear(qi, wq3) + F.linear(ki, wk3) + F.linear(vi, wv3)).float()
                qg2 = A5_IAR2.g8_tap(qi, tq2) if use_g8 else qi
                br2 = A5_IAR2.g8_tap(h1, th2) if use_g8 else h1
                res2 = a2 * torch.sigmoid(F.linear(qg2, wog3).float())
                nbr2 = A5_IAR2.unweighted_rms_norm_bf16(br2, eps, dt_g)
                if use_g8:
                    nbr2 = A5_IAR2.g8_sink(nbr2)
                blocks2 = [*blocks, nbr2]
                tr2 = A5_IAR2.G8Tap() if use_g8 else None
                mh2 = A5_IAR2.block_attn_res_rms_norm(blocks2, res2, q_m3_p, ln_p3, eps, dt_g, dp_tap=tr2)
                res2_g = A5_IAR2.g8_tap(res2, tr2) if use_g8 else res2
                out = (res2_g + F.linear(mh2, wm3).float()).to(dt_g)
                out.backward(dout)
                return out.detach(), h0.grad.detach(), q_s_p.grad.detach(), q_m1_p.grad.detach(), q_f3_p.grad.detach(), q_m3_p.grad.detach()

            r_eag = _chain(False)
            r_g8 = _chain(True)
            for t_e, t_g in zip(r_eag, r_g8):
                _acc_g8_diff(t_e, t_g, dt_g)

            # Layer-0 `query=None` (1-way) and `query_3=None` (3-way) G8 `dp_tap` + `dy_tap` parity
            def _layer0_g8(use_g8: bool, three_way: bool):
                h0 = h_init.clone().requires_grad_(True)
                l1 = ln_in1.clone().requires_grad_(True)
                lq = ln_q3.clone().requires_grad_(True)
                lk = ln_k3.clone().requires_grad_(True)
                lv = ln_v3.clone().requires_grad_(True)
                th0 = A5_IAR2.G8Tap() if use_g8 else None
                tq0 = A5_IAR2.G8Tap() if use_g8 else None
                if not three_way:
                    qin0 = A5_IAR2.block_attn_res_rms_norm([], h0, None, l1, eps, dt_g, dp_tap=th0, dy_tap=tq0)
                    if use_g8 and (not th0.armed or not tq0.armed):
                        raise RuntimeError("Layer-0 1-way G8Tap failed to arm on query=None")
                    a0 = F.linear(qin0, wq1).float()
                    qg0 = A5_IAR2.g8_tap(qin0, tq0) if use_g8 else qin0
                    br0 = A5_IAR2.g8_tap(h0, th0) if use_g8 else h0
                    nbr = A5_IAR2.unweighted_rms_norm_bf16(br0, eps, dt_g)
                    if use_g8:
                        nbr = A5_IAR2.g8_sink(nbr)
                    out0 = (nbr.float() + a0 * torch.sigmoid(F.linear(qg0, wog1).float())).to(dt_g)
                    out0.backward(dout)
                    return out0.detach(), h0.grad.detach(), l1.grad.detach()
                qi0, ki0, vi0 = A5_IAR2.block_attn_res_rms_norm_3way(
                    [], h0, None, lq, lk, lv, eps, dt_g, dp_tap=th0, dy_tap=tq0
                )
                if use_g8 and _SR37 is not None and (not th0.armed or not tq0.armed):
                    raise RuntimeError("Layer-0 3-way G8Tap failed to arm on query_3=None")
                a0 = (F.linear(qi0, wq3) + F.linear(ki0, wk3) + F.linear(vi0, wv3)).float()
                qg0 = A5_IAR2.g8_tap(qi0, tq0) if use_g8 else qi0
                br0 = A5_IAR2.g8_tap(h0, th0) if use_g8 else h0
                nbr = A5_IAR2.unweighted_rms_norm_bf16(br0, eps, dt_g)
                if use_g8:
                    nbr = A5_IAR2.g8_sink(nbr)
                out0 = (nbr.float() + a0 * torch.sigmoid(F.linear(qg0, wog3).float())).to(dt_g)
                out0.backward(dout)
                return out0.detach(), h0.grad.detach(), lq.grad.detach(), lk.grad.detach(), lv.grad.detach()

            for three_way in (False, True):
                l0_eag = _layer0_g8(False, three_way)
                l0_g8 = _layer0_g8(True, three_way)
                for t_e, t_g in zip(l0_eag, l0_g8):
                    _acc_g8_diff(t_e, t_g, dt_g)

            # Verify non-reentrant full-G8 split-checkpoint (`1.2B` `forward_split_ckpt`: `tap_h` + `tap_q` + `g8_sink` + `tap_r`) vs uncheckpointed eager
            def _split_full_g8(use_ckpt_g8: bool):
                h_in = h_init.clone().requires_grad_(True)
                b_in = h_init.clone().requires_grad_(True)
                q_s_p = q_s.clone().requires_grad_(True)
                q_m_p = q_m1.clone().requires_grad_(True)
                w_s_p = ln_in1.clone().requires_grad_(True)
                w_m_p = ln_p1.clone().requires_grad_(True)
                wq_p = wq1.clone().requires_grad_(True)
                wog_p = wog1.clone().requires_grad_(True)
                wm_p = wm1.clone().requires_grad_(True)
                if not use_ckpt_g8:
                    b0 = b_in
                    qin = A5_IAR2.block_attn_res_rms_norm([b0], h_in, q_s_p, w_s_p, eps, dt_g)
                    ao = F.linear(qin, wq_p).float()
                    res = ao * torch.sigmoid(F.linear(qin, wog_p).float())
                    nbr = A5_IAR2.unweighted_rms_norm_bf16(h_in, eps, dt_g)
                    mh_p = A5_IAR2.block_attn_res_rms_norm([b0, nbr], res, q_m_p, w_m_p, eps, dt_g)
                    o_p = (res + F.linear(mh_p, wm_p).float()).to(dt_g)
                else:
                    b0 = A5_IAR2.g8_sink(b_in)

                    def _pre_fn(hh, bb, qs, ws, wqp, th, tq):
                        qin = A5_IAR2.block_attn_res_rms_norm([bb], hh, qs, ws, eps, dt_g, dp_tap=th, dy_tap=tq)
                        ao = F.linear(qin, wqp).float()
                        return ao, qin

                    def _post_fn(ao, qg, br, bb, qm, wm_ln, wogp, wmp):
                        res = ao * torch.sigmoid(F.linear(qg, wogp).float())
                        nbr = A5_IAR2.g8_sink(A5_IAR2.unweighted_rms_norm_bf16(br, eps, dt_g))
                        tr_p = A5_IAR2.G8Tap()
                        mh_p = A5_IAR2.block_attn_res_rms_norm([bb, nbr], res, qm, wm_ln, eps, dt_g, dp_tap=tr_p)
                        rr_g = A5_IAR2.g8_tap(res, tr_p)
                        return (rr_g + F.linear(mh_p, wmp).float()).to(dt_g), nbr

                    th_s = A5_IAR2.G8Tap()
                    tq_s = A5_IAR2.G8Tap()
                    ao_s, qin_s = M._torch_ckpt(_pre_fn, h_in, b0, q_s_p, w_s_p, wq_p, th_s, tq_s, use_reentrant=False)
                    qg_s = A5_IAR2.g8_tap(qin_s, tq_s)
                    br_s = A5_IAR2.g8_tap(h_in, th_s)
                    o_p, nbr_s = M._torch_ckpt(_post_fn, ao_s, qg_s, br_s, b0, q_m_p, w_m_p, wog_p, wm_p, use_reentrant=False)
                    # Consume `nbr_s` downstream (as `final_input_query` / subsequent layers do) so `g8_sink(nbr)` accumulates!
                    o_p = (o_p.float() + nbr_s.float() * 0.25).to(dt_g)
                if not use_ckpt_g8:
                    o_p = (o_p.float() + nbr.float() * 0.25).to(dt_g)
                o_p.backward(dout)
                return (
                    o_p.detach(), h_in.grad.detach(), b_in.grad.detach(),
                    q_s_p.grad.detach(), q_m_p.grad.detach(), w_s_p.grad.detach(), w_m_p.grad.detach(),
                )

            sp_eag = _split_full_g8(False)
            sp_ck = _split_full_g8(True)
            for t_e, t_g in zip(sp_eag, sp_ck):
                _acc_g8_diff(t_e, t_g, dt_g)

            # Verify G9 boundary dual-output fusion (`emit_nbr=True` on 1-way/3-way nb=0 & nb>0 + split-ckpt + inference_mode)
            def _boundary_g9(three_way: bool, with_blocks: bool):
                h_in = h_init.clone().requires_grad_(True)
                b_in = h_init.clone().requires_grad_(True)
                b_list = [A5_IAR2.g8_sink(b_in)] if with_blocks else []
                tq_g9 = A5_IAR2.G8Tap()
                if not three_way:
                    qs_p = q_s.clone().requires_grad_(True) if with_blocks else None
                    l1 = ln_in1.clone().requires_grad_(True)
                    qin, nbr = A5_IAR2.block_attn_res_rms_norm(
                        b_list, h_in, qs_p, l1, eps, dt_g, dy_tap=tq_g9, emit_nbr=True
                    )
                    with torch.inference_mode():
                        qin_i, nbr_i = A5_IAR2.block_attn_res_rms_norm(
                            [b_in.detach()] if with_blocks else [], h_in.detach(),
                            qs_p.detach() if qs_p is not None else None, l1.detach(), eps, dt_g, emit_nbr=True,
                        )
                    if not torch.equal(qin.detach(), qin_i) or not torch.equal(nbr.detach(), nbr_i):
                        raise RuntimeError("G9 1-way inference_mode mismatch vs training forward")
                    a0 = F.linear(qin, wq1).float()
                    qg0 = A5_IAR2.g8_tap(qin, tq_g9)
                    nbr_s = A5_IAR2.g8_sink(nbr)
                    qm_p = q_m1.clone().requires_grad_(True)
                    wm_ln = ln_p1.clone().requires_grad_(True)
                    res = a0 * torch.sigmoid(F.linear(qg0, wog1).float())
                    tr_g9 = A5_IAR2.G8Tap()
                    mh = A5_IAR2.block_attn_res_rms_norm([*b_list, nbr_s], res, qm_p, wm_ln, eps, dt_g, dp_tap=tr_g9)
                    res_g = A5_IAR2.g8_tap(res, tr_g9)
                    o_g9 = (res_g + F.linear(mh, wm1).float() + nbr_s.float() * 0.25).to(dt_g)
                    o_g9.backward(dout)
                    outs = [o_g9.detach(), h_in.grad.detach(), l1.grad.detach(), qm_p.grad.detach(), wm_ln.grad.detach()]
                    if with_blocks:
                        outs.extend([b_in.grad.detach(), qs_p.grad.detach()])
                    return outs
                q3_p = q_f3.clone().requires_grad_(True) if with_blocks else None
                lq = ln_q3.clone().requires_grad_(True)
                lk = ln_k3.clone().requires_grad_(True)
                lv = ln_v3.clone().requires_grad_(True)
                qi, ki, vi, nbr = A5_IAR2.block_attn_res_rms_norm_3way(
                    b_list, h_in, q3_p, lq, lk, lv, eps, dt_g, dy_tap=tq_g9, emit_nbr=True
                )
                with torch.inference_mode():
                    qi_i, ki_i, vi_i, nbr_i = A5_IAR2.block_attn_res_rms_norm_3way(
                        [b_in.detach()] if with_blocks else [], h_in.detach(),
                        q3_p.detach() if q3_p is not None else None,
                        lq.detach(), lk.detach(), lv.detach(), eps, dt_g, emit_nbr=True,
                    )
                if (
                    not torch.equal(qi.detach(), qi_i)
                    or not torch.equal(ki.detach(), ki_i)
                    or not torch.equal(vi.detach(), vi_i)
                    or not torch.equal(nbr.detach(), nbr_i)
                ):
                    raise RuntimeError("G9 3-way inference_mode mismatch vs training forward")
                a0 = (F.linear(qi, wq3) + F.linear(ki, wk3) + F.linear(vi, wv3)).float()
                qg0 = A5_IAR2.g8_tap(qi, tq_g9)
                nbr_s = A5_IAR2.g8_sink(nbr)
                qm_p = q_m1.clone().requires_grad_(True)
                wm_ln = ln_p1.clone().requires_grad_(True)
                res = a0 * torch.sigmoid(F.linear(qg0, wog3).float())
                tr_g9 = A5_IAR2.G8Tap()
                mh = A5_IAR2.block_attn_res_rms_norm([*b_list, nbr_s], res, qm_p, wm_ln, eps, dt_g, dp_tap=tr_g9)
                res_g = A5_IAR2.g8_tap(res, tr_g9)
                o_g9 = (res_g + F.linear(mh, wm1).float() + nbr_s.float() * 0.25).to(dt_g)
                o_g9.backward(dout)
                outs = [
                    o_g9.detach(), h_in.grad.detach(),
                    lq.grad.detach(), lk.grad.detach(), lv.grad.detach(),
                    qm_p.grad.detach(), wm_ln.grad.detach(),
                ]
                if with_blocks:
                    outs.extend([b_in.grad.detach(), q3_p.grad.detach()])
                return outs

            def _boundary_ref(three_way: bool, with_blocks: bool):
                h_in = h_init.clone().requires_grad_(True)
                b_in = h_init.clone().requires_grad_(True)
                b_list = [b_in] if with_blocks else []
                if not three_way:
                    qs_p = q_s.clone().requires_grad_(True) if with_blocks else None
                    l1 = ln_in1.clone().requires_grad_(True)
                    qin = A5_IAR2.block_attn_res_rms_norm(b_list, h_in, qs_p, l1, eps, dt_g)
                    nbr = A5_IAR2.unweighted_rms_norm_bf16(h_in, eps, dt_g)
                    a0 = F.linear(qin, wq1).float()
                    qm_p = q_m1.clone().requires_grad_(True)
                    wm_ln = ln_p1.clone().requires_grad_(True)
                    res = a0 * torch.sigmoid(F.linear(qin, wog1).float())
                    mh = A5_IAR2.block_attn_res_rms_norm([*b_list, nbr], res, qm_p, wm_ln, eps, dt_g)
                    o_r = (res + F.linear(mh, wm1).float() + nbr.float() * 0.25).to(dt_g)
                    o_r.backward(dout)
                    outs = [o_r.detach(), h_in.grad.detach(), l1.grad.detach(), qm_p.grad.detach(), wm_ln.grad.detach()]
                    if with_blocks:
                        outs.extend([b_in.grad.detach(), qs_p.grad.detach()])
                    return outs
                q3_p = q_f3.clone().requires_grad_(True) if with_blocks else None
                lq = ln_q3.clone().requires_grad_(True)
                lk = ln_k3.clone().requires_grad_(True)
                lv = ln_v3.clone().requires_grad_(True)
                qi, ki, vi = A5_IAR2.block_attn_res_rms_norm_3way(b_list, h_in, q3_p, lq, lk, lv, eps, dt_g)
                nbr = A5_IAR2.unweighted_rms_norm_bf16(h_in, eps, dt_g)
                a0 = (F.linear(qi, wq3) + F.linear(ki, wk3) + F.linear(vi, wv3)).float()
                qm_p = q_m1.clone().requires_grad_(True)
                wm_ln = ln_p1.clone().requires_grad_(True)
                res = a0 * torch.sigmoid(F.linear(qi, wog3).float())
                mh = A5_IAR2.block_attn_res_rms_norm([*b_list, nbr], res, qm_p, wm_ln, eps, dt_g)
                o_r = (res + F.linear(mh, wm1).float() + nbr.float() * 0.25).to(dt_g)
                o_r.backward(dout)
                outs = [
                    o_r.detach(), h_in.grad.detach(),
                    lq.grad.detach(), lk.grad.detach(), lv.grad.detach(),
                    qm_p.grad.detach(), wm_ln.grad.detach(),
                ]
                if with_blocks:
                    outs.extend([b_in.grad.detach(), q3_p.grad.detach()])
                return outs

            for tw_g9 in (False, True):
                for wb_g9 in (False, True):
                    r_outs = _boundary_ref(tw_g9, wb_g9)
                    g9_outs = _boundary_g9(tw_g9, wb_g9)
                    for t_e, t_g in zip(r_outs, g9_outs):
                        _acc_g8_diff(t_e, t_g, dt_g)
                    if dt_g == torch.float32:
                        fp32_cases += 1

    if max_g8_fp32_diff > 1e-5 or max_g8_fp32_param_rel > 5e-5 or max_g8_bf16_diff > 0.25:
        raise RuntimeError(
            f"SM90 G8 accumulation mismatch: fp32_act_diff={max_g8_fp32_diff:.3e}, "
            f"fp32_param_rel={max_g8_fp32_param_rel:.3e}, bf16_diff={max_g8_bf16_diff:.3e}"
        )

    # 3. Isolated per-microbatch SM90 kernel benchmark (N=32768 on CUDA, N=4 smoke on CPU) across the 4 ladder shapes
    microbench = {}
    is_cuda = (device.type == "cuda")
    N_mb = 32768 if is_cuda else 4
    for s_name, L_s, D_s, ckpt_s in (("130M", 12, 512, 0), ("300M", 12, 768, 0), ("520M", 24, 1024, 0), ("1.2B", 18, 2048, 1)):
        max_nb = (L_s // 3)
        h_leaf = torch.randn((N_mb, D_s), generator=g, device=device, dtype=torch.bfloat16, requires_grad=True)
        blks_leaf = [torch.randn((N_mb, D_s), generator=g, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in range(max_nb)]
        q1_mb = (torch.randn((D_s,), generator=g, device=device, dtype=torch.float32) * 0.2).requires_grad_(True)
        q3_mb = (torch.randn((3, 1, D_s), generator=g, device=device, dtype=torch.float32) * 0.2).requires_grad_(True)
        w1_mb = torch.ones((D_s,), device=device, dtype=torch.float32, requires_grad=True)
        w3_mb = tuple(torch.ones((D_s,), device=device, dtype=torch.float32, requires_grad=True) for _ in range(3))
        dy_bf = torch.randn((N_mb, D_s), generator=g, device=device, dtype=torch.bfloat16)
        dy_f32 = torch.randn((N_mb, D_s), generator=g, device=device, dtype=torch.float32)

        def _zero_mb():
            for t in (h_leaf, q1_mb, q3_mb, w1_mb, *w3_mb, *blks_leaf):
                t.grad = None

        nb_test = max_nb - 1
        if ckpt_s == 0:
            def _run_stock():
                _zero_mb()
                h_mb = h_leaf.clone()
                b_sub = [b.clone() for b in blks_leaf[:nb_test]]
                o0, o1, o2 = STOCK_IAR2.block_attn_res_rms_norm_3way(b_sub, h_mb, q3_mb, w3_mb[0], w3_mb[1], w3_mb[2], eps, torch.bfloat16)
                res = h_mb.float() + (o0 * 2.0).float() + (o0 * 0.5).float() + o1.float() + o2.float()
                nbr = STOCK_IAR2.unweighted_rms_norm_bf16(h_mb, eps, torch.bfloat16)
                mh = STOCK_IAR2.block_attn_res_rms_norm([*b_sub, nbr], res, q1_mb, w1_mb, eps, torch.bfloat16)
                out = (res + (mh * 2.0).float()).to(torch.bfloat16)
                out.backward(dy_bf)

            def _run_a5():
                _zero_mb()
                h_mb = h_leaf.clone()
                b_sub = [A5_IAR2.g8_sink(b.clone()) for b in blks_leaf[:nb_test]]
                tq = A5_IAR2.G8Tap()
                o0, o1, o2, nbr_raw = A5_IAR2.block_attn_res_rms_norm_3way(
                    b_sub, h_mb, q3_mb, w3_mb[0], w3_mb[1], w3_mb[2], eps, torch.bfloat16, dy_tap=tq, emit_nbr=True
                )
                qg = A5_IAR2.g8_tap(o0, tq)
                res = h_mb.float() + (o0 * 2.0).float() + (qg * 0.5).float() + o1.float() + o2.float()
                nbr = A5_IAR2.g8_sink(nbr_raw)
                tr = A5_IAR2.G8Tap()
                mh = A5_IAR2.block_attn_res_rms_norm([*b_sub, nbr], res, q1_mb, w1_mb, eps, torch.bfloat16, dp_tap=tr)
                res_g = A5_IAR2.g8_tap(res, tr)
                out = (res_g + (mh * 2.0).float()).to(torch.bfloat16)
                out.backward(dy_bf)
        else:
            def _run_stock():
                _zero_mb()
                h_mb = h_leaf.clone()
                b_sub = [b.clone() for b in blks_leaf[:nb_test]]
                with torch.no_grad():
                    qh0, kh0, vh0 = STOCK_IAR2.block_attn_res(b_sub, h_mb, q3_mb, eps)
                    q0 = F.rms_norm(qh0, (D_s,), weight=w3_mb[0], eps=eps).to(torch.bfloat16)
                    k0 = F.rms_norm(kh0, (D_s,), weight=w3_mb[1], eps=eps).to(torch.bfloat16)
                    v0 = F.rms_norm(vh0, (D_s,), weight=w3_mb[2], eps=eps).to(torch.bfloat16)
                    res0 = h_mb.float() + (q0 * 2.0).float() + (q0 * 0.5).float() + k0.float() + v0.float()
                    nbr0 = F.rms_norm(h_mb.float(), (D_s,), eps=eps).to(torch.bfloat16)
                    min0 = STOCK_IAR2.block_attn_res([*b_sub, nbr0], res0, q1_mb, eps)
                    _ = F.rms_norm(min0, (D_s,), weight=w1_mb, eps=eps).to(torch.bfloat16)
                qh, kh, vh = STOCK_IAR2.block_attn_res(b_sub, h_mb, q3_mb, eps)
                o0 = F.rms_norm(qh, (D_s,), weight=w3_mb[0], eps=eps).to(torch.bfloat16)
                o1 = F.rms_norm(kh, (D_s,), weight=w3_mb[1], eps=eps).to(torch.bfloat16)
                o2 = F.rms_norm(vh, (D_s,), weight=w3_mb[2], eps=eps).to(torch.bfloat16)
                res = h_mb.float() + (o0 * 2.0).float() + (o0 * 0.5).float() + o1.float() + o2.float()
                nbr = F.rms_norm(h_mb.float(), (D_s,), eps=eps).to(torch.bfloat16)
                m_in = STOCK_IAR2.block_attn_res([*b_sub, nbr], res, q1_mb, eps)
                mh = F.rms_norm(m_in, (D_s,), weight=w1_mb, eps=eps).to(torch.bfloat16)
                out = (res + (mh * 2.0).float()).to(torch.bfloat16)
                out.backward(dy_bf)

            def _run_a5():
                _zero_mb()
                h_mb = h_leaf.clone()
                b_sub = [A5_IAR2.g8_sink(b.clone()) for b in blks_leaf[:nb_test]]
                with torch.no_grad():
                    q0, k0, v0, nbr0 = A5_IAR2.block_attn_res_rms_norm_3way(
                        b_sub, h_mb, q3_mb, w3_mb[0], w3_mb[1], w3_mb[2], eps, torch.bfloat16, emit_nbr=True
                    )
                    res0 = h_mb.float() + (q0 * 2.0).float() + (q0 * 0.5).float() + k0.float() + v0.float()
                    _ = A5_IAR2.block_attn_res_rms_norm(
                        [*b_sub, nbr0], res0, q1_mb, w1_mb, eps, torch.bfloat16
                    )
                tq = A5_IAR2.G8Tap()
                o0, o1, o2, nbr_raw = A5_IAR2.block_attn_res_rms_norm_3way(
                    b_sub, h_mb, q3_mb, w3_mb[0], w3_mb[1], w3_mb[2], eps, torch.bfloat16, dy_tap=tq, emit_nbr=True
                )
                qg = A5_IAR2.g8_tap(o0, tq)
                res = h_mb.float() + (o0 * 2.0).float() + (qg * 0.5).float() + o1.float() + o2.float()
                nbr = A5_IAR2.g8_sink(nbr_raw)
                tr = A5_IAR2.G8Tap()
                mh = A5_IAR2.block_attn_res_rms_norm(
                    [*b_sub, nbr], res, q1_mb, w1_mb, eps, torch.bfloat16, dp_tap=tr
                )
                res_g = A5_IAR2.g8_tap(res, tr)
                out = (res_g + (mh * 2.0).float()).to(torch.bfloat16)
                out.backward(dy_bf)

        t_stock = _cuda_median_ms(_run_stock, is_cuda=is_cuda)
        t_a5 = _cuda_median_ms(_run_a5, is_cuda=is_cuda)
        microbench[s_name] = {
            "stock_ms": t_stock,
            "a5_ms": t_a5,
            "speedup_x": round(t_stock / max(1e-6, t_a5), 3),
        }
        del h_leaf, blks_leaf, q1_mb, q3_mb, w1_mb, w3_mb, dy_bf, dy_f32
        if is_cuda:
            torch.cuda.empty_cache()

    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    return {
        "status": "PASS",
        "fp32_cases": fp32_cases,
        "max_fp32_fwd_diff": round(max_fp32_fwd, 9),
        "max_fp32_bwd_diff": round(max_fp32_bwd, 9),
        "max_fp32_param_rel": round(max_fp32_param_rel, 9),
        "max_g8_fp32_diff": round(max_g8_fp32_diff, 9),
        "max_g8_fp32_param_rel": round(max_g8_fp32_param_rel, 9),
        "max_g8_bf16_diff": round(max_g8_bf16_diff, 9),
        "max_inference_mode_diff": round(max_inf_diff, 9),
        "kernel_microbench_32k": microbench,
    }


def verify_gpu_resume_roundtrip(model: M.Inkling2Mini, opt: OZ.ShardedInklingMuonH, rank: int, world: int, device: torch.device) -> dict:
    """Gate 12(e): verifies `model.state_dict()` and `opt.rank_state_dict()` keys & values across `STOCK`/`A5` and reload."""
    set_a5_mode(True)
    msd_on = list(model.state_dict().keys())
    rsd_on = opt.rank_state_dict()
    set_a5_mode(False)
    msd_off = list(model.state_dict().keys())
    rsd_off = opt.rank_state_dict()
    set_a5_mode(True)

    keys_match = (msd_on == msd_off) and (list(rsd_on.keys()) == list(rsd_off.keys()))
    if not keys_match:
        raise RuntimeError("Checkpoint key mismatch between STOCK and A5")

    snap_params = {k: p.detach().clone() for k, p in opt.model.named_parameters()}
    snap_head = opt.head_act.detach().clone()

    def _to_cpu_tree(obj):
        if torch.is_tensor(obj):
            return obj.detach().cpu().clone()
        if isinstance(obj, dict):
            return {k: _to_cpu_tree(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_cpu_tree(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_to_cpu_tree(v) for v in obj)
        return copy.deepcopy(obj)

    shared_list = [_to_cpu_tree(rsd_on) if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(shared_list, src=0)
    opt.load_rank_state_dict(_to_cpu_tree(rsd_on), shared_list[0])
    torch.cuda.synchronize(device)

    max_p_diff = 0.0
    for k, p in opt.model.named_parameters():
        d = float((p.float() - snap_params[k].float()).abs().max().item())
        if d > max_p_diff:
            max_p_diff = d
    head_diff = float((opt.head_act.float() - snap_head.float()).abs().max().item())
    del snap_params, snap_head, rsd_on, rsd_off, shared_list
    flag = torch.tensor([max(max_p_diff, head_diff)], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    worst = float(flag.item())
    return {"status": "PASS" if (keys_match and worst == 0.0) else "FAIL", "keys_unchanged": keys_match, "max_abs_diff": worst}


def _bench_single_shape(
    shape_spec: tuple,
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
    name, L, D, I, H, KV, hd, B_nom, micro_nom, ckpt, qk_clip, warm_n, leg_n = shape_spec
    t_shape0 = time.perf_counter()

    torch._dynamo.reset()
    torch._dynamo.config.cache_size_limit = 1024
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = 4096
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    T = int(base_args.seq_len)
    micro = int(micro_nom)
    B = max(world * micro, (int(B_nom) // (world * micro)) * (world * micro))
    bl = B // world
    n_micro = bl // micro
    N_micro = micro * T

    ns = argparse.Namespace(**vars(base_args))
    ns.layers = int(L)
    ns.hidden = int(D)
    ns.inter = int(I)
    ns.heads = int(H)
    ns.kv_heads = int(KV)
    ns.head_dim = int(hd)
    ns.batch = int(B)
    ns.micro = int(micro)
    ns.act_ckpt = int(ckpt)
    ns.qk_l2_clip = float(qk_clip)

    if hasattr(inkling_static_sconv, "select_bwd_impl"):
        cs_list = sorted({int(D), int(KV) * int(hd)})
        obj = [None]
        if rank == 0:
            ch, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=15)
            obj = [ch]
        if world > 1:
            dist.broadcast_object_list(obj, src=0)
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(obj[0])
        torch.cuda.empty_cache()

    for _iaf in (getattr(M, "inkling_attn_fused", None), getattr(M, "_FA", None)):
        if _iaf is not None:
            if hasattr(_iaf, "_GL_STATE"):
                _iaf._GL_STATE.clear()
            if hasattr(_iaf, "_BOUNDS_CACHE"):
                _iaf._BOUNDS_CACHE.clear()
    if base_args.compile:
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        M.compile_blocks()
        OZ.compile_optim_helpers()

    total_steps = max(1, stream.n // B)
    mcfg = build_model_config_fn(ns, ctok)
    set_a5_mode(True)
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
    if base_args.compile:
        opt.warmup_compiled_helpers()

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

    mtp_opt = _make_mtp_opt()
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

    def run_step_shape(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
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
                        w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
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
                        w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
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

    model.train()
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

    def _restore_exact():
        nonlocal mtp_opt
        torch.cuda.synchronize(device)
        model.load_state_dict(init_sd)
        mtp_mod.load_state_dict(init_mtp_sd)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()

    # 1. Compile warmup for BOTH modes (`STOCK` and `Unified A5`) before parity & timing
    warm_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
    w_ids, w_cats = warm_ld.next(device)
    warm_ld.stop()
    for warm_on in (False, True):
        set_a5_mode(warm_on)
        run_step_shape(w_ids, w_cats, step_1idx=1, zero_lr=True)
    del w_ids, w_cats
    _restore_exact()

    # 2. Exact 3-step (`steps 1, 2, 3`) optimizer + `act_ckpt` parity check (`STOCK` vs `Unified A5` from identical `seed=0`)
    parity_losses = {False: [], True: []}
    for mode_on in (False, True):
        _restore_exact()
        set_a5_mode(mode_on)
        torch.manual_seed(133700 + ns.seed * 100 + rank)
        np.random.seed(133700 + ns.seed * 100 + rank)
        torch.cuda.manual_seed(133700 + ns.seed * 100 + rank)
        p_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
        for p_s in range(1, 4):
            p_ids, p_cats = p_ld.next(device)
            p_loss = run_step_shape(p_ids, p_cats, step_1idx=p_s, zero_lr=False)
            parity_losses[mode_on].append(float(p_loss.item()))
            del p_ids, p_cats, p_loss
        p_ld.stop()
    del init_sd, init_mtp_sd
    torch.cuda.empty_cache()

    d_steps = [abs(a - b) for a, b in zip(parity_losses[True], parity_losses[False])]

    # 3. 20 warmup steps + paired-batch interleaved `ABBA` (`STOCK -> A5 -> A5 -> STOCK`) timing (`max over all 8 ranks`)
    t_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
    step_counter = 0

    def _timed_step_batch(mode_on: bool, cpu_pair: tuple[torch.Tensor, torch.Tensor]) -> float:
        nonlocal step_counter
        set_a5_mode(mode_on)
        b_ids = cpu_pair[0].to(device, non_blocking=True)
        b_cats = cpu_pair[1].to(device, non_blocking=True)
        step_counter += 1
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        run_step_shape(b_ids, b_cats, step_1idx=step_counter, zero_lr=False)
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        del b_ids, b_cats
        dt_t = torch.tensor([dt_ms], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(dt_t, op=dist.ReduceOp.MAX)
        return float(dt_t.item())

    for w_i in range(warm_n):
        w_pair = t_ld.q.get()
        _timed_step_batch(bool(w_i % 2), w_pair)
        del w_pair

    leg1_pairs = [t_ld.q.get() for _ in range(leg_n)]
    leg2_pairs = [t_ld.q.get() for _ in range(leg_n)]
    t_ld.stop()

    ms_off: list[float] = []
    ms_on: list[float] = []
    alloc_max = {False: 0.0, True: 0.0}
    resv_max = {False: 0.0, True: 0.0}
    for leg_mode, leg_pairs in ((False, leg1_pairs), (True, leg1_pairs), (True, leg2_pairs), (False, leg2_pairs)):
        bucket = ms_on if leg_mode else ms_off
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        for pair in leg_pairs:
            bucket.append(_timed_step_batch(leg_mode, pair))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            leg_mem = torch.tensor(
                [
                    torch.cuda.max_memory_allocated(device) / (2 ** 30),
                    torch.cuda.max_memory_reserved(device) / (2 ** 30),
                ],
                dtype=torch.float64,
                device=device,
            )
            if world > 1:
                dist.all_reduce(leg_mem, op=dist.ReduceOp.MAX)
            alloc_max[leg_mode] = max(alloc_max[leg_mode], float(leg_mem[0].item()))
            resv_max[leg_mode] = max(resv_max[leg_mode], float(leg_mem[1].item()))
    del leg1_pairs, leg2_pairs

    set_a5_mode(True)
    stock_alloc_gb = round(alloc_max[False], 2)
    a5_alloc_gb = round(alloc_max[True], 2)
    stock_resv_gb = round(resv_max[False], 2)
    a5_resv_gb = round(resv_max[True], 2)
    peak_gb = a5_alloc_gb
    pc = model.param_counts()

    run_step_shape = _restore_exact = _make_mtp_opt = _timed_step_batch = None
    del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, mtp_flat_buf, mtp_flat_views
    gc.collect()
    torch.cuda.empty_cache()

    s_off = summarize_ms(ms_off)
    s_on = summarize_ms(ms_on)
    med_off = s_off["median"]
    med_on = s_on["median"]
    speedup = round(med_off / max(1e-6, med_on), 4)
    delta_ms = round(med_on - med_off, 2)

    return {
        "shape": name,
        "geom": f"L{L} D{D} I{I} H{H}/{KV} hd{hd} B{B} m{micro} nm{n_micro} ckpt={ckpt}",
        "params_m": round(pc["total_params"] / 1e6, 1),
        "stock_off_ms": s_off,
        "a5_on_ms": s_on,
        "delta_ms": delta_ms,
        "speedup_x": speedup,
        "step1_abs_dloss": round(d_steps[0], 8),
        "step2_abs_dloss": round(d_steps[1], 8),
        "step3_abs_dloss": round(d_steps[2], 8),
        "peak_gb": peak_gb,
        "stock_alloc_gb": stock_alloc_gb,
        "a5_alloc_gb": a5_alloc_gb,
        "stock_reserved_gb": stock_resv_gb,
        "a5_reserved_gb": a5_resv_gb,
        "wall_s": round(time.perf_counter() - t_shape0, 1),
    }


def run_all_ladder_shapes(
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
) -> list[dict]:
    results = []
    for spec in OFFICIAL_LADDER:
        if rank == 0:
            print(f"[sr28-ladder] starting shape {spec[0]} ...", flush=True)
        r = _bench_single_shape(
            spec,
            base_args=base_args,
            ctok=ctok,
            stream=stream,
            surf_rows_all=surf_rows_all,
            phi_lut_gpu=phi_lut_gpu,
            has_conj_vocab=has_conj_vocab,
            eos_id=eos_id,
            device=device,
            rank=rank,
            world=world,
            build_model_config_fn=build_model_config_fn,
            loader_cls=loader_cls,
            mtp_cls=mtp_cls,
            step_wsd_fn=step_wsd_fn,
            aux_sched_fn=aux_sched_fn,
        )
        results.append(r)
        if rank == 0:
            print("SR28_SHAPE_RESULT", json.dumps(r), flush=True)
    return results


_LIVE_12B_PEER_MODS = (
    "inkling_static_sconv",
    "inkling_sconv",
    "sr35_static_sconv_kv",
    "sr19_a2_fwd",
    "sr19_attn_fwd128",
    "sr53_attn_dq128",
    "sr53_attn_gl128",
    "sr70_a2_dkv",
    "sr70_attn_dkv128",
    "sr72_attn_gl",
    "sr72_attn_gl2",
    "sr72_attn_gl2h",
    "inkling_attn_fused",
    "inkling_ckpt",
    "sr43_sac_ckpt",
)


def _git_blob_sha1(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read()
    h = hashlib.sha1(f"blob {len(data)}\0".encode("ascii"))
    h.update(data)
    return h.hexdigest()[:9]


def install_live_12b_peers(peers_dir: str, compile_sac: bool = True) -> tuple:
    """Dynamically loads verbatim `gd_a2` + `A4` (`ea0ce6adb`) + `A10` (`sac_full`) peer modules."""
    global inkling_static_sconv
    if not os.path.isdir(peers_dir):
        raise FileNotFoundError(f"live12b_peers directory not found: {peers_dir}")

    root_dir = os.path.dirname(os.path.abspath(__file__))
    blob_hashes: dict[str, str] = {}
    for fn in sorted(os.listdir(peers_dir)):
        if fn.endswith(".py"):
            blob_hashes[fn] = _git_blob_sha1(os.path.join(peers_dir, fn))
    for own_fn in ("inkling_attnres_v2.py", "sr37_attnres_fwd_smear.py", "sr38_qk_clip_norm.py", "model.py"):
        own_p = os.path.join(root_dir, own_fn)
        if os.path.isfile(own_p):
            blob_hashes[own_fn] = _git_blob_sha1(own_p)

    if sys.path[:1] != [peers_dir]:
        while peers_dir in sys.path:
            sys.path.remove(peers_dir)
        sys.path.insert(0, peers_dir)

    for mname in _LIVE_12B_PEER_MODS:
        sys.modules.pop(mname, None)
    importlib.invalidate_caches()

    isc = importlib.import_module("inkling_static_sconv")
    isconv = importlib.import_module("inkling_sconv")
    sr35 = importlib.import_module("sr35_static_sconv_kv")
    iaf = importlib.import_module("inkling_attn_fused")
    ic = importlib.import_module("inkling_ckpt")
    sac = importlib.import_module("sr43_sac_ckpt")

    inkling_static_sconv = isc
    M.inkling_static_sconv = isc
    M.static_sconv = isc.static_sconv
    M.static_sconv_res = getattr(isc, "static_sconv_res", None)
    M.static_sconv_scale = getattr(isc, "static_sconv_scale", None)

    M.inkling_sconv = isconv
    if hasattr(isconv, "dynamic_sconv"):
        M.dynamic_sconv = isconv.dynamic_sconv
    M.dynamic_sconv_kv = getattr(isconv, "dynamic_sconv_kv", None)
    M.dynamic_sconv_kv_proj = getattr(isconv, "dynamic_sconv_kv_proj", None)

    M._SR35_KV = sr35
    M.static_sconv_kv = getattr(sr35, "static_sconv_kv", None)
    M.static_sconv_kv_proj = getattr(sr35, "static_sconv_kv_proj", None)

    M.inkling_attn_fused = iaf
    M._InklingTritonAttn = getattr(iaf, "ACTIVE_ATTN_CLS", iaf.InklingAttnFused)

    ic.patch(M)
    sac.install(ic, compile_helpers=bool(compile_sac))
    ic.set_mode("sac_full")
    M.configure_kernel_set("gd_a5")
    return iaf, isc, isconv, sr35, ic, sac, blob_hashes


def run_live_12b_gda2_sac_a4_abba(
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
    smoke_only: bool = False,
) -> dict:
    """Runs live `1.2B` (`gd_a2` + `sac_full` + Unified `A4`) 4-arm `ABBA` (`gd_a4` vs `gd_a5`)."""
    t_live0 = time.perf_counter()
    peers_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live12b_peers")
    iaf, isc, _isconv, _sr35, ic, sac, blob_hashes = install_live_12b_peers(
        peers_dir, compile_sac=bool(base_args.compile)
    )

    L, D, I, H, KV, hd = 18, 2048, 5696, 16, 4, 128
    B_nom, micro_nom, ckpt, qk_clip = 32, 1, 1, 16.0
    traj_steps = 3 if smoke_only else 40
    warm_in_arm = 1 if smoke_only else 10

    T = int(base_args.seq_len)
    micro = int(micro_nom)
    B = max(world * micro, (int(B_nom) // (world * micro)) * (world * micro))
    bl = B // world
    n_micro = bl // micro
    N_micro = micro * T

    ns = argparse.Namespace(**vars(base_args))
    ns.layers = int(L)
    ns.hidden = int(D)
    ns.inter = int(I)
    ns.heads = int(H)
    ns.kv_heads = int(KV)
    ns.head_dim = int(hd)
    ns.batch = int(B)
    ns.micro = int(micro)
    ns.act_ckpt = int(ckpt)
    ns.qk_l2_clip = float(qk_clip)

    if _isconv is not None and hasattr(_isconv, "BWD_IMPL") and isinstance(_isconv.BWD_IMPL, dict):
        _isconv.BWD_IMPL.clear()
        _isconv.BWD_IMPL[("kv", int(KV), int(hd))] = "scan_r32_u1_w1"
        _isconv.BWD_IMPL[(int(KV), int(hd))] = "scan_r32_u1_w1"

    if hasattr(isc, "select_bwd_impl"):
        cs_list = sorted({int(D), int(KV) * int(hd)})
        obj = [None]
        if rank == 0:
            ch, _ = isc.select_bwd_impl(device, cs_list, N=N_micro, iters=(3 if smoke_only else 15))
            obj = [ch]
        if world > 1:
            dist.broadcast_object_list(obj, src=0)
        isc.BWD_IMPL.clear()
        isc.BWD_IMPL.update(obj[0])
        torch.cuda.empty_cache()

    for _iaf in (iaf, getattr(M, "_FA", None)):
        if _iaf is not None:
            if hasattr(_iaf, "_GL_STATE"):
                _iaf._GL_STATE.clear()
            if hasattr(_iaf, "_BOUNDS_CACHE"):
                _iaf._BOUNDS_CACHE.clear()

    if base_args.compile:
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        M.compile_blocks()
        OZ.compile_optim_helpers()
        sac.reset_sac_compiled_helpers()
        sac.compile_sac_helpers()

    def _set_live_arm(use_a5: bool) -> None:
        M.configure_kernel_set("gd_a5" if use_a5 else "gd_a4")

    total_steps = max(1, stream.n // B)
    mcfg = build_model_config_fn(ns, ctok)
    _set_live_arm(True)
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
    if base_args.compile:
        opt.warmup_compiled_helpers()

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

    mtp_opt = _make_mtp_opt()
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

    def run_step_live(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False, capture_h: bool = False):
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

        h_cap = None
        for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
            is_last = (m_i == n_micro - 1)
            h = model.hidden(ids_1d, cu, mx)
            if capture_h and is_last:
                h_cap = h.detach().cpu().clone()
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
                        w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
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
                        w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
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
        if world > 1:
            dist.all_reduce(loss_step, op=dist.ReduceOp.AVG)
        return loss_step, h_cap

    model.train()
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

    def _restore_exact():
        nonlocal mtp_opt
        torch.cuda.synchronize(device)
        model.load_state_dict(init_sd)
        mtp_mod.load_state_dict(init_mtp_sd)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()

    # 1. Compile warmup + SAC execution & gd_a2/A4 flag verification
    warm_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
    w_ids, w_cats = warm_ld.next(device)
    warm_ld.stop()

    ic.reset_stats()
    sac.reset_sac_stats()
    _set_live_arm(False)
    run_step_live(w_ids, w_cats, step_1idx=1, zero_lr=True, capture_h=False)
    sac_stats_a4 = {**dict(ic.STATS), **dict(sac.SAC_STATS)}
    attn_cls = getattr(iaf, "InklingAttnFused", None)
    attn_flags = {
        "ACTIVE_KERNEL_SET": getattr(iaf, "ACTIVE_KERNEL_SET", None),
        "GL_DQ128": bool(getattr(attn_cls, "GL_DQ128", False)),
        "GL_DKV_A2": bool(getattr(attn_cls, "GL_DKV_A2", False)),
        "GL_FWD_A2": bool(getattr(attn_cls, "GL_FWD_A2", False)),
    }
    a4_flags = {
        "G2_KERNEL": bool(getattr(M, "G2_KERNEL", False)),
        "G2_BOUNDARY": bool(getattr(M, "G2_BOUNDARY", False)),
        "G2_BWD2": int(getattr(M, "G2_BWD2", 0)),
        "USE_KV_SCONV": bool(getattr(M, "USE_KV_SCONV", False)),
    }

    ic.reset_stats()
    sac.reset_sac_stats()
    _set_live_arm(True)
    run_step_live(w_ids, w_cats, step_1idx=1, zero_lr=True, capture_h=False)
    sac_stats_a5 = {**dict(ic.STATS), **dict(sac.SAC_STATS)}
    del w_ids, w_cats

    assert sac_stats_a4.get("sac_full_visits", 0) == L * n_micro, f"Expected {L * n_micro} sac_full visits on gd_a4, got {sac_stats_a4}"
    assert sac_stats_a5.get("sac_full_visits", 0) == L * n_micro, f"Expected {L * n_micro} sac_full visits on gd_a5, got {sac_stats_a5}"
    assert sac_stats_a4.get("split_visits", 0) == 0 and sac_stats_a5.get("split_visits", 0) == 0
    assert attn_flags["GL_DQ128"] and attn_flags["GL_DKV_A2"] and attn_flags["GL_FWD_A2"], f"gd_a2 not active: {attn_flags}"

    # 2. Untimed 1-step 4-arm ABBA (`A=gd_a4, B=gd_a5, C=gd_a5, D=gd_a4`) 6-pair parity matrix
    p0_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
    p0_ids, p0_cats = p0_ld.next(device)
    p0_ld.stop()

    arm_snaps: dict[str, dict] = {}
    for arm_lbl, arm_a5 in (("A", False), ("B", True), ("C", True), ("D", False)):
        _restore_exact()
        _set_live_arm(arm_a5)
        torch.manual_seed(133700 + ns.seed * 100 + rank)
        np.random.seed(133700 + ns.seed * 100 + rank)
        torch.cuda.manual_seed(133700 + ns.seed * 100 + rank)
        l_t, h_cpu = run_step_live(p0_ids, p0_cats, step_1idx=1, zero_lr=False, capture_h=True)
        g_chunks = [g.detach().cpu().reshape(-1) for g in opt.g_sh_buf.values()] + [opt.g_head_sh.detach().cpu().reshape(-1)]
        w_chunks = [p.detach().cpu().reshape(-1) for p in opt.P_sh.values()] + [opt.head_sh.detach().cpu().reshape(-1)]
        if rank == 0:
            g_chunks.append(opt.adam_flat_buf.detach().cpu().reshape(-1))
            w_chunks.append(torch.cat([p.detach().float().cpu().reshape(-1) for p in opt.adam_params]))
        arm_snaps[arm_lbl] = {
            "loss": float(l_t.item()),
            "h": h_cpu,
            "g": torch.cat(g_chunks),
            "w": torch.cat(w_chunks),
        }
        del l_t, h_cpu, g_chunks, w_chunks
    del p0_ids, p0_cats

    six_pair_parity: dict[str, dict] = {}
    for k1, k2 in (("A", "D"), ("B", "C"), ("A", "B"), ("A", "C"), ("D", "B"), ("D", "C")):
        s1, s2 = arm_snaps[k1], arm_snaps[k2]
        dh = (s1["h"].float() - s2["h"].float())
        dg = (s1["g"] - s2["g"])
        dw = (s1["w"] - s2["w"])
        max_vec = torch.tensor(
            [
                float(dh.abs().max().item()),
                float(dg.abs().max().item()),
                float(dw.abs().max().item()),
            ],
            dtype=torch.float64,
            device=device,
        )
        sum_vec = torch.tensor(
            [
                float(dh.double().square().sum().item()),
                float(s2["h"].double().square().sum().item()),
                float(dg.double().square().sum().item()),
                float(s2["g"].double().square().sum().item()),
                float(dw.double().square().sum().item()),
                float(s2["w"].double().square().sum().item()),
            ],
            dtype=torch.float64,
            device=device,
        )
        if world > 1:
            dist.all_reduce(max_vec, op=dist.ReduceOp.MAX)
            dist.all_reduce(sum_vec, op=dist.ReduceOp.SUM)
        six_pair_parity[f"{k1}{k2}"] = {
            "abs_dloss": round(abs(s1["loss"] - s2["loss"]), 8),
            "max_abs_dh": round(float(max_vec[0].item()), 6),
            "rel_l2_dh": round(float((sum_vec[0].sqrt() / sum_vec[1].sqrt().clamp(min=1e-12)).item()), 6),
            "max_abs_dgrad": round(float(max_vec[1].item()), 6),
            "rel_l2_dgrad": round(float((sum_vec[2].sqrt() / sum_vec[3].sqrt().clamp(min=1e-12)).item()), 6),
            "max_abs_dweight": round(float(max_vec[2].item()), 8),
            "rel_l2_dweight": round(float((sum_vec[4].sqrt() / sum_vec[5].sqrt().clamp(min=1e-12)).item()), 8),
        }
        del dh, dg, dw
    step1_ab_dloss = six_pair_parity["AB"]["abs_dloss"]
    del arm_snaps
    gc.collect()

    # 3. Full `traj_steps`-step (`40` on bench200, `3` on smoke) 4-arm ABBA (`A=gd_a4, B=gd_a5, C=gd_a5, D=gd_a4`):
    #    - Identical initial weights, optimizer state, RNG seed, and batch stream across all 4 arms
    #    - Steps `1..warm_in_arm` warm up each arm; steps `(warm_in_arm+1)..traj_steps` measure `max`-rank `ms/step`
    #      and steady-state `[allocated_gb, reserved_gb]` across every rank (`0..world-1`)
    #    - Full `1..traj_steps` per-step loss trajectories measure 6-pair (`AD, BC, AB, AC, DB, DC`) parity
    arm_ms: dict[str, list[float]] = {"A_a4": [], "B_a5": [], "C_a5": [], "D_a4": []}
    arm_losses: dict[str, list[float]] = {"A": [], "B": [], "C": [], "D": []}
    rank_mem_max = {
        False: torch.zeros((world, 2), dtype=torch.float64, device=device),
        True: torch.zeros((world, 2), dtype=torch.float64, device=device),
    }

    for arm_lbl, arm_name, leg_mode in (
        ("A", "A_a4", False),
        ("B", "B_a5", True),
        ("C", "C_a5", True),
        ("D", "D_a4", False),
    ):
        _restore_exact()
        _set_live_arm(leg_mode)
        torch.manual_seed(133700 + ns.seed * 100 + rank)
        np.random.seed(133700 + ns.seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + ns.seed * 100 + rank)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        arm_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=(device.type == "cuda"))
        for s_idx in range(1, traj_steps + 1):
            if s_idx == warm_in_arm + 1 and device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            b_ids, b_cats = arm_ld.next(device)
            if world > 1:
                dist.barrier()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            l_step, _ = run_step_live(b_ids, b_cats, step_1idx=s_idx, zero_lr=False, capture_h=False)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            del b_ids, b_cats
            arm_losses[arm_lbl].append(float(l_step.item()))
            del l_step
            if s_idx > warm_in_arm:
                dt_t = torch.tensor([dt_ms], dtype=torch.float64, device=device)
                if world > 1:
                    dist.all_reduce(dt_t, op=dist.ReduceOp.MAX)
                arm_ms[arm_name].append(float(dt_t.item()))
        arm_ld.stop()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            loc_mem = torch.tensor(
                [
                    torch.cuda.max_memory_allocated(device) / (2 ** 30),
                    torch.cuda.max_memory_reserved(device) / (2 ** 30),
                ],
                dtype=torch.float64,
                device=device,
            )
            if world > 1:
                g_mem = torch.zeros((world, 2), dtype=torch.float64, device=device)
                dist.all_gather_into_tensor(g_mem, loc_mem)
            else:
                g_mem = loc_mem.unsqueeze(0)
            rank_mem_max[leg_mode] = torch.maximum(rank_mem_max[leg_mode], g_mem)

    del init_sd, init_mtp_sd
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    traj_six_pair_parity: dict[str, dict] = {}
    for k1, k2 in (("A", "D"), ("B", "C"), ("A", "B"), ("A", "C"), ("D", "B"), ("D", "C")):
        t1, t2 = arm_losses[k1], arm_losses[k2]
        abs_d = [abs(x - y) for x, y in zip(t1, t2)]
        sq_d = [(x - y) * (x - y) for x, y in zip(t1, t2)]
        mx_d = max(abs_d)
        mx_s = abs_d.index(mx_d) + 1
        tail_k = min(10, len(abs_d))
        traj_six_pair_parity[f"{k1}{k2}"] = {
            "steps": len(abs_d),
            "step1_abs_dloss": round(abs_d[0], 8),
            "max_abs_dloss": round(mx_d, 8),
            "max_step": int(mx_s),
            "rms_dloss": round(math.sqrt(sum(sq_d) / max(1, len(sq_d))), 8),
            "final_abs_dloss": round(abs_d[-1], 8),
            "tail10_mean_abs_dloss": round(sum(abs_d[-tail_k:]) / max(1, tail_k), 8),
        }

    d_steps = [abs(a - b) for a, b in zip(arm_losses["B"][:3], arm_losses["A"][:3])]
    while len(d_steps) < 3:
        d_steps.append(d_steps[-1] if d_steps else 0.0)

    _set_live_arm(True)
    pc = model.param_counts()
    off_rank_mem = [[round(float(x[0]), 2), round(float(x[1]), 2)] for x in rank_mem_max[False].cpu().tolist()]
    on_rank_mem = [[round(float(x[0]), 2), round(float(x[1]), 2)] for x in rank_mem_max[True].cpu().tolist()]
    a4_alloc_gb = round(float(rank_mem_max[False][:, 0].max().item()), 2)
    a5_alloc_gb = round(float(rank_mem_max[True][:, 0].max().item()), 2)
    a4_resv_gb = round(float(rank_mem_max[False][:, 1].max().item()), 2)
    a5_resv_gb = round(float(rank_mem_max[True][:, 1].max().item()), 2)

    a4_bwd_pin = (
        {str(k): v for k, v in _isconv.BWD_IMPL.items()}
        if (_isconv is not None and hasattr(_isconv, "BWD_IMPL") and isinstance(_isconv.BWD_IMPL, dict))
        else {}
    )

    run_step_live = _restore_exact = _make_mtp_opt = None
    del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, mtp_flat_buf, mtp_flat_views
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ms_off = arm_ms["A_a4"] + arm_ms["D_a4"]
    ms_on = arm_ms["B_a5"] + arm_ms["C_a5"]
    paired_deltas = [round(b - a, 2) for a, b in zip(arm_ms["A_a4"], arm_ms["B_a5"])] + [
        round(c - d, 2) for c, d in zip(arm_ms["C_a5"], arm_ms["D_a4"])
    ]
    s_off = summarize_ms(ms_off)
    s_on = summarize_ms(ms_on)
    s_paired = summarize_ms(paired_deltas)
    med_off = s_off["median"]
    med_on = s_on["median"]
    speedup = round(med_off / max(1e-6, med_on), 4)
    delta_ms = round(med_on - med_off, 2)

    res = {
        "shape": "1.2B_live_gda2_sac_a4",
        "smoke_only": bool(smoke_only),
        "traj_steps": int(traj_steps),
        "timed_steps_per_arm": int(traj_steps - warm_in_arm),
        "geom": f"L{L} D{D} I{I} H{H}/{KV} hd{hd} B{B} m{micro} nm{n_micro} ckpt=sac_full",
        "params_m": round(pc["total_params"] / 1e6, 1),
        "peer_blob_sha1": blob_hashes,
        "a4_part_b_bwd_pin": a4_bwd_pin,
        "attn_flags": attn_flags,
        "a4_flags": a4_flags,
        "sac_stats_a4": sac_stats_a4,
        "sac_stats_a5": sac_stats_a5,
        "six_pair_abba_parity": six_pair_parity,
        "traj_six_pair_parity": traj_six_pair_parity,
        "arm_losses": {k: [round(v, 6) for v in vals] for k, vals in arm_losses.items()},
        "step1_abs_dloss": round(d_steps[0], 8),
        "step2_abs_dloss": round(d_steps[1], 8),
        "step3_abs_dloss": round(d_steps[2], 8),
        "arm_A_a4_ms": summarize_ms(arm_ms["A_a4"]),
        "arm_B_a5_ms": summarize_ms(arm_ms["B_a5"]),
        "arm_C_a5_ms": summarize_ms(arm_ms["C_a5"]),
        "arm_D_a4_ms": summarize_ms(arm_ms["D_a4"]),
        "a4_off_ms": s_off,
        "a5_on_ms": s_on,
        "paired_delta_ms": s_paired,
        "paired_deltas_raw_ms": paired_deltas,
        "delta_ms": delta_ms,
        "speedup_x": speedup,
        "a4_alloc_gb": a4_alloc_gb,
        "a5_alloc_gb": a5_alloc_gb,
        "a4_reserved_gb": a4_resv_gb,
        "a5_reserved_gb": a5_resv_gb,
        "a4_rank_mem_gb": off_rank_mem,
        "a5_rank_mem_gb": on_rank_mem,
        "wall_s": round(time.perf_counter() - t_live0, 1),
    }
    if rank == 0:
        print("SR28_LIVE_12B_RESULT", json.dumps(res), flush=True)
    return res
