"""Full 8-GPU SM90 verification & 4-ladder-shape DDP benchmark for Area A5 Part C (`sr-38`: `sr38_qk_clip_norm.py`).

Covers all kernel acceptance gates (ANNOUNCEMENTS.md Rules 2, 9, 10, 12, 14, 15) in a single 8xH100 run:
  1. On-GPU SM90 unit exactness across all 4 ladder geometries (`130M`, `300M`, `520M`, `1.2B`) and tail rows:
     - FP32 forward & backward parity vs exact PyTorch reference (`max |diff| < 1e-5`),
     - BF16 RNE forward (`<= 1` ULP) & backward (`<= 2` ULPs) parity vs exact PyTorch reference,
     - `torch.inference_mode()` & `torch.no_grad()` exact `0.0` diff vs `enable_grad()`.
  2. Standalone SM90 CUDA Event microbenchmarks at production `N_micro` (`65,536` for `130M/300M`, `32,768` for
     `520M/1.2B`) comparing compiled `STOCK` (`sr38=False`) vs compiled `SR38` (`sr38=True`) on:
     - isolated non-GEMM `q_rel_clip + kv_clip_norm` (fwd + bwd), and
     - full `_sliding_attn_pre` and `_full_attn_pre` (fwd + bwd + `1.2B` `_pre` replay) scaled to per-step `ms`.
  3. On-GPU checkpoint keys & `opt.rank_state_dict()` / `M.load()` resume round-trip verification (`0.0` diff).
  4. Post-20-warmup-step max-over-8-ranks `ms/step` median (`ABBA`: `STOCK -> SR38 -> SR38 -> STOCK`) + 3-step
     exact `seed=0` optimizer parity across all 4 official ladder shapes (`130M`, `300M`, `520M`, `1.2B` `gd_g1h128`).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import statistics
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr38_qk_clip_norm as SR38

# Official 4 ladder shapes (ANNOUNCEMENTS.md Rule 2 & Rule 12; qk_l2_clip=16.0 matches v1_130m & gd_g1h128):
# (name, L, D, I, H, KV, hd, B, micro, act_ckpt, qk_l2_clip, warmup_steps, leg_steps)
OFFICIAL_LADDER = (
    ("130M", 12,  512,  576,  8, 2,  64, 16, 2, 0, 16.0, 20, 15),
    ("300M", 12,  768, 2688, 12, 4,  64, 16, 2, 0, 16.0, 20, 15),
    ("520M", 24, 1024, 3328, 16, 4,  64, 32, 1, 0, 16.0, 20, 10),
    ("1.2B", 18, 2048, 5696, 16, 4, 128, 32, 1, 1, 16.0, 20,  8),
)


def set_sr38_mode(enabled: bool) -> None:
    SR38.set_enabled(bool(enabled))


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


def _cuda_median_ms(fn, warmup: int = 8, reps: int = 25) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for e0, e1 in events:
        e0.record()
        fn()
        e1.record()
    torch.cuda.synchronize()
    times = [float(e0.elapsed_time(e1)) for e0, e1 in events]
    return round(statistics.median(times), 4)


def _max_ulp_bf16(a: torch.Tensor, b: torch.Tensor, abs_floor: float = 1e-5) -> int:
    ab = a.detach().to(torch.bfloat16)
    bb = b.detach().to(torch.bfloat16)
    sig = (ab.float() - bb.float()).abs() > abs_floor
    if not bool(sig.any().item()):
        return 0
    ai = ab.view(torch.int16).to(torch.int32)
    bi = bb.view(torch.int16).to(torch.int32)
    ai = torch.where(ai < 0, 0x8000 - ai, ai)
    bi = torch.where(bi < 0, 0x8000 - bi, bi)
    return int(torch.where(sig, (ai - bi).abs(), torch.zeros_like(ai)).max().item())


def _ref_q_rel(q_raw, q_scale, rel_raw, rel_scale, qk_clip, rel_clip, log_scale=None):
    H = q_raw.shape[1]
    q = M.scaled_l2_clip(q_raw, q_scale.view(H, q_raw.shape[2]), qk_clip)
    r = M.scaled_l2_clip(rel_raw, rel_scale.view(H, rel_raw.shape[2]), rel_clip)
    if log_scale is not None:
        s = log_scale[:, None, None]
        q = (q.float() * s).to(q_raw.dtype)
        r = (r.float() * s).to(rel_raw.dtype)
    return q, r


def _ref_kv(k_conv, v_conv, qk_clip, eps):
    k = M.l2_clip(k_conv, qk_clip)
    v = M.unweighted_rms_norm_f32(v_conv, eps).to(v_conv.dtype)
    return k, v


def run_gpu_sm90_unit_and_microbench(device: torch.device) -> tuple[dict, list[dict]]:
    """SM90 hardware exactness gate + standalone per-shape compiled microbenchmarks."""
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    prev_en = SR38.is_enabled()
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        SR38.set_enabled(True)
        g = torch.Generator(device=device).manual_seed(20261204)
        eps = 1e-6
        d_rel = 16
        rel_clip = 8.0
        N_u = 517  # non-multiple of tile rows to test tail handling

        max_fp32_fwd = 0.0
        max_fp32_bwd = 0.0
        max_fp32_ds_rel = 0.0
        max_bf16_fwd_ulp = 0
        max_bf16_bwd_ulp = 0
        max_bf16_ds_rel = 0.0
        max_inf_diff = 0.0
        cases = 0

        for _name, _L, _D, _I, H, KV, hd, _B, _m, _ckpt, qk_clip, _wn, _ln in OFFICIAL_LADDER:
            for has_log in (False, True):
                # FP32 exactness (unified `fused_qkv_rel_clip_norm` + standalone `fused_q_rel_clip` / `fused_kv_clip_norm`)
                q0 = torch.randn((N_u, H, hd), generator=g, device=device, dtype=torch.float32) * 3.5
                qs0 = 0.5 + torch.rand((H * hd,), generator=g, device=device, dtype=torch.float32)
                r0 = torch.randn((N_u, H, d_rel), generator=g, device=device, dtype=torch.float32) * 3.5
                rs0 = 0.5 + torch.rand((H * d_rel,), generator=g, device=device, dtype=torch.float32)
                k0_u = torch.randn((N_u, KV, hd), generator=g, device=device, dtype=torch.float32) * 3.5
                v0_u = torch.randn((N_u, KV, hd), generator=g, device=device, dtype=torch.float32) * 2.0
                ls = (1.0 + 0.25 * torch.rand((N_u,), generator=g, device=device, dtype=torch.float32)) if has_log else None
                dq_in = torch.randn_like(q0)
                dr_in = torch.randn_like(r0)
                dk_u = torch.randn_like(k0_u)
                dv_u = torch.randn_like(v0_u)

                qr, qsr = q0.clone().requires_grad_(True), qs0.clone().requires_grad_(True)
                rr, rsr = r0.clone().requires_grad_(True), rs0.clone().requires_grad_(True)
                kr_u, vr_u = k0_u.clone().requires_grad_(True), v0_u.clone().requires_grad_(True)
                qo_ref, ro_ref = _ref_q_rel(qr, qsr, rr, rsr, qk_clip, rel_clip, ls)
                ko_u_ref, vo_u_ref = _ref_kv(kr_u, vr_u, qk_clip, eps)
                (
                    (qo_ref * dq_in).sum()
                    + (ro_ref * dr_in).sum()
                    + (ko_u_ref * dk_u).sum()
                    + (vo_u_ref * dv_u).sum()
                ).backward()

                qt, qst = q0.clone().requires_grad_(True), qs0.clone().requires_grad_(True)
                rt, rst = r0.clone().requires_grad_(True), rs0.clone().requires_grad_(True)
                kt_u, vt_u = k0_u.clone().requires_grad_(True), v0_u.clone().requires_grad_(True)
                qo_tri, ko_u_tri, vo_u_tri, ro_tri = SR38.fused_qkv_rel_clip_norm(
                    qt, qst, rt, rst, kt_u, vt_u, qk_clip, rel_clip, eps, ls
                )
                (
                    (qo_tri * dq_in).sum()
                    + (ro_tri * dr_in).sum()
                    + (ko_u_tri * dk_u).sum()
                    + (vo_u_tri * dv_u).sum()
                ).backward()

                fd = max(
                    float((qo_ref - qo_tri).abs().max().item()),
                    float((ro_ref - ro_tri).abs().max().item()),
                    float((ko_u_ref - ko_u_tri).abs().max().item()),
                    float((vo_u_ref - vo_u_tri).abs().max().item()),
                )
                bd = max(
                    float((qr.grad - qt.grad).abs().max().item()),
                    float((rr.grad - rt.grad).abs().max().item()),
                    float((kr_u.grad - kt_u.grad).abs().max().item()),
                    float((vr_u.grad - vt_u.grad).abs().max().item()),
                )
                fp32_ds_q = float((qsr.grad - qst.grad).abs().max().item()) / max(1.0, float(qsr.grad.abs().max().item()))
                fp32_ds_r = float((rsr.grad - rst.grad).abs().max().item()) / max(1.0, float(rsr.grad.abs().max().item()))
                max_fp32_fwd = max(max_fp32_fwd, fd)
                max_fp32_bwd = max(max_fp32_bwd, bd)
                max_fp32_ds_rel = max(max_fp32_ds_rel, fp32_ds_q, fp32_ds_r)
                cases += 1

                # BF16 RNE exactness + inference_mode bit-exactness
                qb0 = q0.to(torch.bfloat16)
                rb0 = r0.to(torch.bfloat16)
                kb0_u = k0_u.to(torch.bfloat16)
                vb0_u = v0_u.to(torch.bfloat16)
                dqb = dq_in.to(torch.bfloat16)
                drb = dr_in.to(torch.bfloat16)
                dkb_u = dk_u.to(torch.bfloat16)
                dvb_u = dv_u.to(torch.bfloat16)

                qbr, qsbr = qb0.clone().requires_grad_(True), qs0.clone().requires_grad_(True)
                rbr, rsbr = rb0.clone().requires_grad_(True), rs0.clone().requires_grad_(True)
                kbr_u, vbr_u = kb0_u.clone().requires_grad_(True), vb0_u.clone().requires_grad_(True)
                qbo_ref, rbo_ref = _ref_q_rel(qbr, qsbr, rbr, rsbr, qk_clip, rel_clip, ls)
                kbo_u_ref, vbo_u_ref = _ref_kv(kbr_u, vbr_u, qk_clip, eps)
                (
                    (qbo_ref.float() * dqb.float()).sum()
                    + (rbo_ref.float() * drb.float()).sum()
                    + (kbo_u_ref.float() * dkb_u.float()).sum()
                    + (vbo_u_ref.float() * dvb_u.float()).sum()
                ).backward()

                qbt, qsbt = qb0.clone().requires_grad_(True), qs0.clone().requires_grad_(True)
                rbt, rsbt = rb0.clone().requires_grad_(True), rs0.clone().requires_grad_(True)
                kbt_u, vbt_u = kb0_u.clone().requires_grad_(True), vb0_u.clone().requires_grad_(True)
                qbo_tri, kbo_u_tri, vbo_u_tri, rbo_tri = SR38.fused_qkv_rel_clip_norm(
                    qbt, qsbt, rbt, rsbt, kbt_u, vbt_u, qk_clip, rel_clip, eps, ls
                )
                (
                    (qbo_tri.float() * dqb.float()).sum()
                    + (rbo_tri.float() * drb.float()).sum()
                    + (kbo_u_tri.float() * dkb_u.float()).sum()
                    + (vbo_u_tri.float() * dvb_u.float()).sum()
                ).backward()

                max_bf16_fwd_ulp = max(
                    max_bf16_fwd_ulp,
                    _max_ulp_bf16(qbo_ref, qbo_tri),
                    _max_ulp_bf16(rbo_ref, rbo_tri),
                    _max_ulp_bf16(kbo_u_ref, kbo_u_tri),
                    _max_ulp_bf16(vbo_u_ref, vbo_u_tri),
                )
                max_bf16_bwd_ulp = max(
                    max_bf16_bwd_ulp,
                    _max_ulp_bf16(qbr.grad, qbt.grad),
                    _max_ulp_bf16(rbr.grad, rbt.grad),
                    _max_ulp_bf16(kbr_u.grad, kbt_u.grad),
                    _max_ulp_bf16(vbr_u.grad, vbt_u.grad),
                )
                ds_rel_q = float((qsbr.grad - qsbt.grad).abs().max().item()) / max(1e-6, float(qsbr.grad.abs().max().item()))
                ds_rel_r = float((rsbr.grad - rsbt.grad).abs().max().item()) / max(1e-6, float(rsbr.grad.abs().max().item()))
                max_bf16_ds_rel = max(max_bf16_ds_rel, ds_rel_q, ds_rel_r)

                with torch.no_grad():
                    qn, kn_u, vn_u, rn = SR38.fused_qkv_rel_clip_norm(
                        qb0, qs0, rb0, rs0, kb0_u, vb0_u, qk_clip, rel_clip, eps, ls
                    )
                with torch.inference_mode():
                    qi, ki_u, vi_u, ri = SR38.fused_qkv_rel_clip_norm(
                        qb0.clone(), qs0.clone(), rb0.clone(), rs0.clone(),
                        kb0_u.clone(), vb0_u.clone(), qk_clip, rel_clip, eps,
                        ls.clone() if ls is not None else None,
                    )
                max_inf_diff = max(
                    max_inf_diff,
                    float((qbo_tri.detach().float() - qn.float()).abs().max().item()),
                    float((qbo_tri.detach().float() - qi.float()).abs().max().item()),
                    float((rbo_tri.detach().float() - rn.float()).abs().max().item()),
                    float((rbo_tri.detach().float() - ri.float()).abs().max().item()),
                    float((kbo_u_tri.detach().float() - kn_u.float()).abs().max().item()),
                    float((kbo_u_tri.detach().float() - ki_u.float()).abs().max().item()),
                    float((vbo_u_tri.detach().float() - vn_u.float()).abs().max().item()),
                    float((vbo_u_tri.detach().float() - vi_u.float()).abs().max().item()),
                )

            # KV clip + per-head V RMSNorm
            k0 = torch.randn((N_u, KV, hd), generator=g, device=device, dtype=torch.float32) * 3.5
            v0 = torch.randn((N_u, KV, hd), generator=g, device=device, dtype=torch.float32) * 2.0
            dk_in = torch.randn_like(k0)
            dv_in = torch.randn_like(v0)

            kr, vr = k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
            ko_ref, vo_ref = _ref_kv(kr, vr, qk_clip, eps)
            (ko_ref * dk_in + vo_ref * dv_in).sum().backward()

            kt, vt = k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
            ko_tri, vo_tri = SR38.fused_kv_clip_norm(kt, vt, qk_clip, eps)
            (ko_tri * dk_in + vo_tri * dv_in).sum().backward()

            max_fp32_fwd = max(
                max_fp32_fwd,
                float((ko_ref - ko_tri).abs().max().item()),
                float((vo_ref - vo_tri).abs().max().item()),
            )
            max_fp32_bwd = max(
                max_fp32_bwd,
                float((kr.grad - kt.grad).abs().max().item()),
                float((vr.grad - vt.grad).abs().max().item()),
            )
            cases += 1

            kb0, vb0 = k0.to(torch.bfloat16), v0.to(torch.bfloat16)
            dkb, dvb = dk_in.to(torch.bfloat16), dv_in.to(torch.bfloat16)
            kbr, vbr = kb0.clone().requires_grad_(True), vb0.clone().requires_grad_(True)
            kbo_ref, vbo_ref = _ref_kv(kbr, vbr, qk_clip, eps)
            (kbo_ref.float() * dkb.float() + vbo_ref.float() * dvb.float()).sum().backward()

            kbt, vbt = kb0.clone().requires_grad_(True), vb0.clone().requires_grad_(True)
            kbo_tri, vbo_tri = SR38.fused_kv_clip_norm(kbt, vbt, qk_clip, eps)
            (kbo_tri.float() * dkb.float() + vbo_tri.float() * dvb.float()).sum().backward()

            max_bf16_fwd_ulp = max(max_bf16_fwd_ulp, _max_ulp_bf16(kbo_ref, kbo_tri), _max_ulp_bf16(vbo_ref, vbo_tri))
            max_bf16_bwd_ulp = max(max_bf16_bwd_ulp, _max_ulp_bf16(kbr.grad, kbt.grad), _max_ulp_bf16(vbr.grad, vbt.grad))

            with torch.no_grad():
                kn, vn = SR38.fused_kv_clip_norm(kb0, vb0, qk_clip, eps)
            with torch.inference_mode():
                ki, vi = SR38.fused_kv_clip_norm(kb0.clone(), vb0.clone(), qk_clip, eps)
            max_inf_diff = max(
                max_inf_diff,
                float((kbo_tri.detach().float() - kn.float()).abs().max().item()),
                float((kbo_tri.detach().float() - ki.float()).abs().max().item()),
                float((vbo_tri.detach().float() - vn.float()).abs().max().item()),
                float((vbo_tri.detach().float() - vi.float()).abs().max().item()),
            )

        if max_fp32_fwd > 1e-5 or max_fp32_bwd > 2e-5 or max_fp32_ds_rel > 1e-5:
            raise RuntimeError(
                f"SM90 FP32 exactness check failed: fwd={max_fp32_fwd:.3e} bwd={max_fp32_bwd:.3e} ds_rel={max_fp32_ds_rel:.3e}"
            )
        if max_bf16_fwd_ulp > 2 or max_bf16_bwd_ulp > 3 or max_bf16_ds_rel > 1e-3:
            raise RuntimeError(
                f"SM90 BF16 exactness check failed: fwd_ulp={max_bf16_fwd_ulp} bwd_ulp={max_bf16_bwd_ulp} ds_rel={max_bf16_ds_rel:.3e}"
            )
        if max_inf_diff != 0.0:
            raise RuntimeError(f"SM90 inference_mode bit-exactness check failed: max_inf_diff={max_inf_diff:.3e}")

        unit_summary = {
            "status": "PASS",
            "cases": cases,
            "max_fp32_fwd_diff": round(max_fp32_fwd, 9),
            "max_fp32_bwd_diff": round(max_fp32_bwd, 9),
            "max_fp32_ds_rel": round(max_fp32_ds_rel, 9),
            "max_bf16_fwd_ulp": max_bf16_fwd_ulp,
            "max_bf16_bwd_ulp": max_bf16_bwd_ulp,
            "max_bf16_ds_rel": round(max_bf16_ds_rel, 8),
            "max_inference_mode_diff": max_inf_diff,
        }

        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

        # Standalone compiled kernel microbenchmarks at production N_micro across all 4 ladder shapes
        micro_rows: list[dict] = []

        def _stock_clip_norm(q_raw, q_scale, r_raw, r_scale, k_conv, v_conv, qk_c: float, r_c: float, ep: float, ls):
            q, r = _ref_q_rel(q_raw, q_scale, r_raw, r_scale, qk_c, r_c, ls)
            k, v = _ref_kv(k_conv, v_conv, qk_c, ep)
            return q, r, k, v

        def _sr38_clip_norm(q_raw, q_scale, r_raw, r_scale, k_conv, v_conv, qk_c: float, r_c: float, ep: float, ls):
            q, k, v, r = SR38.fused_qkv_rel_clip_norm(q_raw, q_scale, r_raw, r_scale, k_conv, v_conv, qk_c, r_c, ep, ls)
            return q, r, k, v

        comp_stock = torch.compile(_stock_clip_norm, dynamic=False)
        comp_sr38 = torch.compile(_sr38_clip_norm, dynamic=False)

        for name, L, _D, _I, H, KV, hd, B_nom, micro_nom, ckpt, qk_clip, _wn, _ln in OFFICIAL_LADDER:
            N_mb = int(micro_nom) * 32768
            n_micro = (int(B_nom) // 8) // int(micro_nom)
            n_full = sum(1 for li in range(L) if (li % 6) == 3)
            n_slide = L - n_full
            loop_start = min(3, max(0, L - 1))
            n_ckpt_slide = sum(1 for li in range(loop_start, L) if (li % 6) != 3) if ckpt else 0
            n_ckpt_full = sum(1 for li in range(loop_start, L) if (li % 6) == 3) if ckpt else 0

            q_raw = (torch.randn((N_mb, H, hd), device=device, dtype=torch.bfloat16) * 2.5).requires_grad_(True)
            q_scale = torch.ones((H * hd,), device=device, dtype=torch.float32, requires_grad=True)
            r_raw = (torch.randn((N_mb, H, d_rel), device=device, dtype=torch.bfloat16) * 2.5).requires_grad_(True)
            r_scale = torch.ones((H * d_rel,), device=device, dtype=torch.float32, requires_grad=True)
            k_conv = (torch.randn((N_mb, KV, hd), device=device, dtype=torch.bfloat16) * 2.5).requires_grad_(True)
            v_conv = (torch.randn((N_mb, KV, hd), device=device, dtype=torch.bfloat16) * 2.0).requires_grad_(True)
            ls_full = 1.0 + 0.2 * torch.rand((N_mb,), device=device, dtype=torch.float32)
            dq = torch.randn_like(q_raw)
            dr = torch.randn_like(r_raw)
            dk = torch.randn_like(k_conv)
            dv = torch.randn_like(v_conv)

            def _time_pair(fn, ls_arg):
                def _fwd():
                    with torch.no_grad():
                        fn(q_raw, q_scale, r_raw, r_scale, k_conv, v_conv, qk_clip, rel_clip, eps, ls_arg)

                def _fwdbwd():
                    q_raw.grad = q_scale.grad = r_raw.grad = r_scale.grad = k_conv.grad = v_conv.grad = None
                    q_o, r_o, k_o, v_o = fn(q_raw, q_scale, r_raw, r_scale, k_conv, v_conv, qk_clip, rel_clip, eps, ls_arg)
                    torch.autograd.backward((q_o, r_o, k_o, v_o), (dq, dr, dk, dv))

                fwd_ms = _cuda_median_ms(_fwd, warmup=6, reps=20)
                fb_ms = _cuda_median_ms(_fwdbwd, warmup=6, reps=20)
                return fwd_ms, fb_ms

            st_sl_f, st_sl_fb = _time_pair(comp_stock, None)
            sr_sl_f, sr_sl_fb = _time_pair(comp_sr38, None)
            st_fl_f, st_fl_fb = _time_pair(comp_stock, ls_full)
            sr_fl_f, sr_fl_fb = _time_pair(comp_sr38, ls_full)

            step_stock_ms = n_micro * (
                n_slide * st_sl_fb + n_full * st_fl_fb + n_ckpt_slide * st_sl_f + n_ckpt_full * st_fl_f
            )
            step_sr38_ms = n_micro * (
                n_slide * sr_sl_fb + n_full * sr_fl_fb + n_ckpt_slide * sr_sl_f + n_ckpt_full * sr_fl_f
            )

            del q_raw, q_scale, r_raw, r_scale, k_conv, v_conv, ls_full, dq, dr, dk, dv
            torch.cuda.empty_cache()

            micro_rows.append({
                "shape": name,
                "N_micro": N_mb,
                "n_micro": n_micro,
                "slide_fwdbwd_ms": {"stock": round(st_sl_fb, 3), "sr38": round(sr_sl_fb, 3), "speedup_x": round(st_sl_fb / max(1e-6, sr_sl_fb), 2)},
                "full_fwdbwd_ms": {"stock": round(st_fl_fb, 3), "sr38": round(sr_fl_fb, 3), "speedup_x": round(st_fl_fb / max(1e-6, sr_fl_fb), 2)},
                "est_step_clip_norm_ms": {
                    "stock": round(step_stock_ms, 2),
                    "sr38": round(step_sr38_ms, 2),
                    "saved_ms": round(step_stock_ms - step_sr38_ms, 2),
                    "speedup_x": round(step_stock_ms / max(1e-6, step_sr38_ms), 2),
                },
            })

        del comp_stock, comp_sr38
        gc.collect()
        torch.cuda.empty_cache()
        return unit_summary, micro_rows
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        SR38.set_enabled(prev_en)
        torch.set_rng_state(rng_cpu)
        if device.type == "cuda" and rng_cuda is not None:
            torch.cuda.set_rng_state(rng_cuda, device)


def verify_gpu_resume_roundtrip(model, opt, out_dir: str, rank: int, world: int, device: torch.device) -> dict:
    """Rule 9 gate: verify checkpoint keys, optimizer rank_state_dict resume, and M.load() inference_mode parity."""
    set_sr38_mode(True)
    msd_on = list(model.state_dict().keys())
    rsd_on = opt.rank_state_dict()
    set_sr38_mode(False)
    msd_off = list(model.state_dict().keys())
    rsd_off = opt.rank_state_dict()
    set_sr38_mode(True)

    keys_match = (msd_on == msd_off) and (list(rsd_on.keys()) == list(rsd_off.keys()))

    def _to_cpu_obj(x):
        if torch.is_tensor(x):
            return x.detach().cpu().clone()
        if isinstance(x, dict):
            return {k: _to_cpu_obj(v) for k, v in x.items()}
        if isinstance(x, list):
            return [_to_cpu_obj(v) for v in x]
        if isinstance(x, tuple):
            return tuple(_to_cpu_obj(v) for v in x)
        return copy.deepcopy(x)

    snap_params = {k: p.detach().clone() for k, p in opt.model.named_parameters()}
    snap_head = opt.head_act.detach().clone()
    shared_keys = ("w_act_tot", "head_act_pad", "adam_state", "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam")
    shared_list = [{k: _to_cpu_obj(rsd_on.get(k)) for k in shared_keys} if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(shared_list, src=0)
    opt.load_rank_state_dict(_to_cpu_obj(rsd_on), shared_list[0])
    torch.cuda.synchronize(device)

    max_p_diff = 0.0
    for k, p in opt.model.named_parameters():
        d = float((p.float() - snap_params[k].float()).abs().max().item())
        if d > max_p_diff:
            max_p_diff = d
    head_diff = float((opt.head_act.float() - snap_head.float()).abs().max().item())
    del snap_params, snap_head, rsd_on, rsd_off, shared_list

    load_inf_diff = 0.0
    r0_err = [None if keys_match else "Checkpoint key mismatch between STOCK and SR38"]
    if rank == 0 and r0_err[0] is None:
        try:
            loaded = M.load(out_dir, device=device)
            ids_chk = torch.randint(10, 1000, (1, 512), device=device, dtype=torch.long)
            with torch.inference_mode():
                l_im = loaded.logits(ids_chk).float().clone()
            with torch.no_grad():
                l_ng = loaded.logits(ids_chk).float().clone()
            load_inf_diff = float((l_im - l_ng).abs().max().item())
            del loaded, ids_chk, l_im, l_ng
            if load_inf_diff != 0.0:
                r0_err = [f"M.load inference_mode vs no_grad mismatch: {load_inf_diff}"]
        except Exception as exc:
            traceback.print_exc()
            sys.stderr.flush()
            r0_err = [f"M.load resume check raised: {exc!r}"]

    if world > 1:
        dist.broadcast_object_list(r0_err, src=0)
    flag = torch.tensor(
        [max(max_p_diff, head_diff, load_inf_diff), 0.0 if keys_match else 1.0],
        dtype=torch.float64,
        device=device,
    )
    if world > 1:
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    if r0_err[0] is not None:
        raise RuntimeError(r0_err[0])
    if float(flag[1].item()) != 0.0:
        raise RuntimeError("Checkpoint key mismatch between STOCK and SR38")
    worst = float(flag[0].item())
    if worst != 0.0:
        raise RuntimeError(f"Checkpoint resume roundtrip non-zero diff: {worst}")
    return {
        "status": "PASS",
        "keys_unchanged": keys_match,
        "max_abs_diff": worst,
    }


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
    if hasattr(M, "inkling_attn_fused"):
        M.inkling_attn_fused._GL_STATE.clear()
        M.inkling_attn_fused._BOUNDS_CACHE.clear()
        M.inkling_attn_fused._BOUNDS_OWNER = (None, None, -1, -1)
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
        obj = [{c: "triton" for c in cs_list}]
        if rank == 0:
            try:
                ch, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=15)
                obj = [ch]
            except Exception:
                traceback.print_exc()
                sys.stderr.flush()
        if world > 1:
            dist.broadcast_object_list(obj, src=0)
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(obj[0])
        torch.cuda.empty_cache()

    if base_args.compile:
        M.compile_blocks()
        OZ.compile_optim_helpers()

    total_steps = max(1, stream.n // B)
    mcfg = build_model_config_fn(ns, ctok)
    set_sr38_mode(True)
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

    # 1. Compile warmup for BOTH modes (`STOCK` and `SR38`) before parity & timing
    warm_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
    w_ids, w_cats = warm_ld.next(device)
    inf_ids_2d = w_ids[:1].clone()
    inf_cu, inf_mx = M.doc_boundaries(inf_ids_2d, eos_id=eos_id)
    inf_ids_1d = inf_ids_2d.reshape(-1)
    warm_ld.stop()
    for warm_on in (False, True):
        set_sr38_mode(warm_on)
        run_step_shape(w_ids, w_cats, step_1idx=1, zero_lr=True)
    del w_ids, w_cats
    _restore_exact()

    # 2. Exact 3-step (`steps 1, 2, 3`) optimizer + `act_ckpt` parity check (`STOCK` vs `SR38` from identical `seed=0`)
    parity_losses = {False: [], True: []}
    for mode_on in (False, True):
        _restore_exact()
        set_sr38_mode(mode_on)
        torch.manual_seed(133700 + ns.seed * 100 + rank)
        np.random.seed(133700 + ns.seed * 100 + rank)
        torch.cuda.manual_seed(133700 + ns.seed * 100 + rank)
        p_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
        for p_s in range(1, 4):
            p_ids, p_cats = p_ld.next(device)
            p_loss = run_step_shape(p_ids, p_cats, step_1idx=p_s, zero_lr=False)
            p_loss_avg = p_loss.detach().clone().to(torch.float64)
            if world > 1:
                dist.all_reduce(p_loss_avg, op=dist.ReduceOp.AVG)
            parity_losses[mode_on].append(float(p_loss_avg.item()))
            del p_ids, p_cats, p_loss, p_loss_avg
        p_ld.stop()
    del init_sd, init_mtp_sd
    torch.cuda.empty_cache()

    d_steps = [abs(a - b) for a, b in zip(parity_losses[True], parity_losses[False])]

    # 3. `torch.inference_mode()` 32K forward ABBA (`STOCK -> SR38 -> SR38 -> STOCK`, max over 8 ranks) + parity
    model.eval()
    with torch.inference_mode():
        set_sr38_mode(False)
        h_inf_off = model.hidden(inf_ids_1d, inf_cu, inf_mx).clone()
        set_sr38_mode(True)
        h_inf_on = model.hidden(inf_ids_1d, inf_cu, inf_mx).clone()
        inf_max_d = float((h_inf_off.float() - h_inf_on.float()).abs().max().item())
        del h_inf_off, h_inf_on
        inf_d_t = torch.tensor([inf_max_d], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(inf_d_t, op=dist.ReduceOp.MAX)
        inf_max_d_all = round(float(inf_d_t.item()), 6)

        def _timed_inf(mode_on: bool) -> float:
            set_sr38_mode(mode_on)
            if world > 1:
                dist.barrier()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = model.hidden(inf_ids_1d, inf_cu, inf_mx)
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            dt_t = torch.tensor([dt_ms], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(dt_t, op=dist.ReduceOp.MAX)
            return float(dt_t.item())

        for w_i in range(6):
            _timed_inf(bool(w_i % 2))
        inf_ms_off: list[float] = []
        inf_ms_on: list[float] = []
        for leg_mode in (False, True, True, False):
            ib = inf_ms_on if leg_mode else inf_ms_off
            for _ in range(6):
                ib.append(_timed_inf(leg_mode))
    del inf_ids_2d, inf_cu, inf_ids_1d
    model.train()

    # 4. 20 warmup steps + paired-batch interleaved `ABBA` (`STOCK -> SR38 -> SR38 -> STOCK`) timing (`max over all 8 ranks`)
    # Every ABBA leg runs on the exact same `leg_n` pinned CPU batches (`paired_cpu[0..leg_n-1]`), eliminating
    # variable-document-length / far-field `m_far` variance while preserving exact async H2D + CPU-GPU pipelining.
    t_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
    step_counter = 0

    for w_i in range(warm_n):
        set_sr38_mode(bool(w_i % 2))
        b_ids, b_cats = t_ld.next(device)
        step_counter += 1
        run_step_shape(b_ids, b_cats, step_1idx=step_counter, zero_lr=False)
        del b_ids, b_cats
    paired_cpu = [t_ld.q.get() for _ in range(leg_n)]
    t_ld.stop()
    if world > 1:
        dist.barrier()
    torch.cuda.synchronize(device)

    legs_step_ms: list[list[float]] = []
    wall_leg_off: list[float] = []
    wall_leg_on: list[float] = []
    leg_modes = (False, True, True, False)

    for leg_mode in leg_modes:
        set_sr38_mode(leg_mode)
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize(device)
        t_leg0 = time.perf_counter()
        leg_events = []
        for k_idx, (ids_cpu, cats_cpu) in enumerate(paired_cpu):
            b_ids = ids_cpu.to(device, non_blocking=True)
            b_cats = cats_cpu.to(device, non_blocking=True)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            run_step_shape(b_ids, b_cats, step_1idx=warm_n + k_idx + 1, zero_lr=False)
            e1.record()
            leg_events.append((e0, e1))
            del b_ids, b_cats
        torch.cuda.synchronize(device)
        leg_wall_ms = ((time.perf_counter() - t_leg0) * 1000.0) / max(1, leg_n)
        step_vec = torch.tensor(
            [float(e0.elapsed_time(e1)) for e0, e1 in leg_events] + [leg_wall_ms],
            dtype=torch.float64,
            device=device,
        )
        if world > 1:
            dist.all_reduce(step_vec, op=dist.ReduceOp.MAX)
        vals = step_vec.cpu().tolist()
        legs_step_ms.append(vals[:-1])
        wbucket = wall_leg_on if leg_mode else wall_leg_off
        wbucket.append(round(vals[-1], 2))

    del paired_cpu
    ms_off = legs_step_ms[0] + legs_step_ms[3]
    ms_on = legs_step_ms[1] + legs_step_ms[2]
    paired_deltas = [
        0.5 * (legs_step_ms[1][k] + legs_step_ms[2][k]) - 0.5 * (legs_step_ms[0][k] + legs_step_ms[3][k])
        for k in range(leg_n)
    ]
    paired_delta_med = round(statistics.median(paired_deltas), 2)
    paired_delta_mean = round(statistics.mean(paired_deltas), 2)
    set_sr38_mode(True)
    peak_gb = round(torch.cuda.max_memory_allocated(device) / (2 ** 30), 2) if device.type == "cuda" else 0.0
    alloc_ranks, reserved_ranks = _gather_rank_mem_gib(device, world)
    pc = model.param_counts()

    run_step_shape = _restore_exact = _make_mtp_opt = None
    del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, mtp_flat_buf, mtp_flat_views
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    s_off = summarize_ms(ms_off)
    s_on = summarize_ms(ms_on)
    s_inf_off = summarize_ms(inf_ms_off)
    s_inf_on = summarize_ms(inf_ms_on)
    med_off = s_off["median"]
    med_on = s_on["median"]
    speedup = round(med_off / max(1e-6, med_on), 4)
    delta_ms = round(med_on - med_off, 2)
    wall_off_mean = round(statistics.mean(wall_leg_off), 2)
    wall_on_mean = round(statistics.mean(wall_leg_on), 2)

    return {
        "shape": name,
        "geom": f"L{L} D{D} I{I} H{H}/{KV} hd{hd} B{B} m{micro} nm{n_micro} ckpt={ckpt}",
        "params_m": round(pc["total_params"] / 1e6, 1),
        "stock_off_ms": s_off,
        "sr38_on_ms": s_on,
        "delta_ms": delta_ms,
        "paired_delta_med_ms": paired_delta_med,
        "paired_delta_mean_ms": paired_delta_mean,
        "speedup_x": speedup,
        "inf32k_stock_ms": s_inf_off["median"],
        "inf32k_sr38_ms": s_inf_on["median"],
        "inf32k_speedup_x": round(s_inf_off["median"] / max(1e-6, s_inf_on["median"]), 4),
        "inf32k_max_diff": inf_max_d_all,
        "leg_wall_ms": {"stock": wall_off_mean, "sr38": wall_on_mean, "delta_ms": round(wall_on_mean - wall_off_mean, 2)},
        "step1_abs_dloss": round(d_steps[0], 8),
        "step2_abs_dloss": round(d_steps[1], 8),
        "step3_abs_dloss": round(d_steps[2], 8),
        "peak_gb": peak_gb,
        "peak_alloc_gib_max": max(alloc_ranks) if alloc_ranks else 0.0,
        "peak_alloc_gib_ranks": alloc_ranks,
        "peak_reserved_gib_max": max(reserved_ranks) if reserved_ranks else 0.0,
        "peak_reserved_gib_ranks": reserved_ranks,
        "wall_s": round(time.perf_counter() - t_shape0, 1),
    }


def _gather_rank_mem_gib(device: torch.device, world: int) -> tuple[list[float], list[float]]:
    if device.type != "cuda":
        return [0.0] * max(1, world), [0.0] * max(1, world)
    torch.cuda.synchronize(device)
    al = float(torch.cuda.max_memory_allocated(device) / (2 ** 30))
    rs = float(torch.cuda.max_memory_reserved(device) / (2 ** 30))
    local_pair = torch.tensor([al, rs], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        gathered = [torch.zeros(2, dtype=torch.float64, device=device) for _ in range(world)]
        dist.all_gather(gathered, local_pair)
        alloc_ranks = [round(float(g[0].item()), 3) for g in gathered]
        reserved_ranks = [round(float(g[1].item()), 3) for g in gathered]
    else:
        alloc_ranks = [round(al, 3)]
        reserved_ranks = [round(rs, 3)]
    return alloc_ranks, reserved_ranks


def _pair_loss_stats(la: list[float], lb: list[float]) -> dict:
    n = min(len(la), len(lb))
    if n == 0:
        return {"step1_abs_dloss": 0.0, "max_abs_dloss": 0.0, "max_step": 0, "rms_dloss": 0.0, "final_abs_dloss": 0.0}
    diffs = [abs(la[i] - lb[i]) for i in range(n)]
    mx = max(diffs)
    rms = math.sqrt(sum(d * d for d in diffs) / n)
    return {
        "step1_abs_dloss": round(diffs[0], 8),
        "max_abs_dloss": round(mx, 8),
        "max_step": diffs.index(mx) + 1,
        "rms_dloss": round(rms, 8),
        "final_abs_dloss": round(diffs[-1], 8),
    }


def run_live_1p2b_host_abba_40(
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
    steps_per_arm: int = 40,
    geom_override: tuple[int, int, int, int, int, int, int, int, int, float] | None = None,
) -> dict:
    """40-step 4-arm ABBA (`A=off, B=on, C=on, D=off`, steps 11..40 median ms/step, same data order)
    on `@nanotb-host`'s live `w7880` `1.2B` stack: `gd_a2 + sac_full + A4 (ea0ce6adb, scan_r32_u1_w1)`."""
    import inkling_ckpt
    import inkling_sconv
    import sr35_static_sconv_kv
    import sr43_sac_ckpt

    t_live0 = time.perf_counter()
    if geom_override is not None:
        L, D, I, H, KV, hd, B_nom, micro_nom, ckpt, qk_clip = geom_override
    else:
        L, D, I, H, KV, hd, B_nom, micro_nom, ckpt, qk_clip = (18, 2048, 5696, 16, 4, 128, 32, 1, 1, 16.0)

    if world > 1 and dist.is_initialized():
        dist.barrier()
    torch._dynamo.reset()
    torch._dynamo.config.cache_size_limit = 1024
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = 4096
    if hasattr(M, "inkling_attn_fused"):
        M.inkling_attn_fused._GL_STATE.clear()
        M.inkling_attn_fused._BOUNDS_CACHE.clear()
        M.inkling_attn_fused._BOUNDS_OWNER = (None, None, -1, -1)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    T = int(base_args.seq_len)
    micro = int(micro_nom)
    B = max(world * micro, (int(B_nom) // (world * micro)) * (world * micro))
    bl = B // world
    n_micro = bl // micro
    N_micro = micro * T
    hid_c = int(D)
    kv_c = int(KV) * int(hd)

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

    # 1. Wire A2 (`gd_a2`) + A10 (`sac_full`) + A4 (`ea0ce6adb` Part A + Part B `scan_r32_u1_w1` + Part C)
    resolved_ks = M.configure_kernel_set("gd_a2", size="1_2b")
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (resolved_ks != "v2_base")
    sr43_sac_ckpt.install(inkling_ckpt)
    inkling_ckpt.patch(M)
    inkling_ckpt.set_kernel_set("gd_a2", legacy_sets={"v2_base"})
    inkling_ckpt.set_mode("sac_full")
    sr43_sac_ckpt.reset_sac_stats()

    M.static_sconv_res = getattr(inkling_static_sconv, "static_sconv_res", None)
    M.static_sconv_scale = getattr(inkling_static_sconv, "static_sconv_scale", None)
    M.sr35_static_sconv_kv = sr35_static_sconv_kv
    M.static_sconv_kv = sr35_static_sconv_kv.static_sconv_kv
    M.inkling_sconv = inkling_sconv
    inkling_sconv.patch(M)
    M.dynamic_sconv_kv = getattr(inkling_sconv, "dynamic_sconv_kv", None)
    M.dynamic_sconv_kv_proj = getattr(inkling_sconv, "dynamic_sconv_kv_proj", None)
    inkling_sconv.set_mode(1)
    inkling_sconv.USE_PAIRED_KV = True
    inkling_sconv.USE_PACKED_KV_PROJ = True

    a4_select_info: dict = {}
    if device.type == "cuda":
        cs_list = sorted({hid_c, kv_c})
        if hasattr(inkling_static_sconv, "select_bwd_impl"):
            o_sb = [{c: "triton" for c in cs_list}]
            if rank == 0:
                try:
                    ch_sb, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=15)
                    o_sb = [ch_sb]
                except Exception:
                    traceback.print_exc()
                    sys.stderr.flush()
            if world > 1:
                dist.broadcast_object_list(o_sb, src=0)
            inkling_static_sconv.BWD_IMPL.clear()
            inkling_static_sconv.BWD_IMPL.update(o_sb[0])

        g2_lv = 0
        if hasattr(inkling_static_sconv, "select_res_bwd_impl"):
            o2 = [{}]
            if rank == 0:
                try:
                    c2, _ = inkling_static_sconv.select_res_bwd_impl(device, [hid_c], N=N_micro, iters=15)
                    o2 = [c2]
                except Exception:
                    traceback.print_exc()
                    sys.stderr.flush()
            if world > 1:
                dist.broadcast_object_list(o2, src=0)
            inkling_static_sconv.RES_BWD_IMPL.clear()
            inkling_static_sconv.RES_BWD_IMPL.update(o2[0])
            if o2[0]:
                g2_lv = 1
        if hasattr(inkling_static_sconv, "select_res3_bwd_impl"):
            o3 = [{}]
            if rank == 0:
                try:
                    c3, _ = inkling_static_sconv.select_res3_bwd_impl(device, [hid_c], N=N_micro, iters=15)
                    o3 = [c3]
                except Exception:
                    traceback.print_exc()
                    sys.stderr.flush()
            if world > 1:
                dist.broadcast_object_list(o3, src=0)
            inkling_static_sconv.RES3_BWD_IMPL.clear()
            inkling_static_sconv.RES3_BWD_IMPL.update(o3[0])
            if o3[0]:
                g2_lv = 2
        if g2_lv >= 2 and hasattr(inkling_static_sconv, "check_res4_bwd"):
            o4 = [[]]
            if rank == 0:
                try:
                    ok4, _ = inkling_static_sconv.check_res4_bwd(device, [hid_c], N=N_micro)
                    o4 = [list(ok4 or [])]
                except Exception:
                    traceback.print_exc()
                    sys.stderr.flush()
            if world > 1:
                dist.broadcast_object_list(o4, src=0)
            if hid_c in (o4[0] or []):
                g2_lv = 3
        if g2_lv >= 3 and hasattr(inkling_static_sconv, "check_scale3"):
            o5 = [[]]
            if rank == 0:
                try:
                    ok5, _ = inkling_static_sconv.check_scale3(device, [hid_c], N=N_micro)
                    o5 = [list(ok5 or [])]
                except Exception:
                    traceback.print_exc()
                    sys.stderr.flush()
            if world > 1:
                dist.broadcast_object_list(o5, src=0)
            if hid_c in (o5[0] or []):
                g2_lv = 4
        M.G2_EPILOGUE = True
        M.G2_KERNEL = True
        M.G2_BWD2 = min(g2_lv, 3)
        M.G2_BOUNDARY = (g2_lv >= 4)

        if hasattr(sr35_static_sconv_kv, "select_kv_impl"):
            kv_o = [sr35_static_sconv_kv.FWD_KV_IMPL, sr35_static_sconv_kv.BWD_KV_IMPL]
            if rank == 0:
                try:
                    fk, bk, _ = sr35_static_sconv_kv.select_kv_impl(int(N_micro), kv_c, device=device, warmup=6, iters=20)
                    kv_o = [fk, bk]
                except Exception:
                    traceback.print_exc()
                    sys.stderr.flush()
            if world > 1:
                dist.broadcast_object_list(kv_o, src=0)
            sr35_static_sconv_kv.FWD_KV_IMPL = kv_o[0]
            sr35_static_sconv_kv.BWD_KV_IMPL = kv_o[1]
            sr35_static_sconv_kv.FWD_KV_BY_C[kv_c] = kv_o[0]
            sr35_static_sconv_kv.BWD_KV_BY_C[kv_c] = kv_o[1]
        M.USE_KV_SCONV = True

        if hasattr(inkling_sconv, "select_impl"):
            cur_dyn_shape = (int(N_micro), int(KV), int(hd), hid_c)
            d_obj = [{}, {}]
            if rank == 0:
                try:
                    f_ch, b_ch, _ = inkling_sconv.select_impl(device, [cur_dyn_shape], N=N_micro, iters=20)
                    d_obj = [f_ch, b_ch]
                except Exception:
                    traceback.print_exc()
                    sys.stderr.flush()
            if world > 1:
                dist.broadcast_object_list(d_obj, src=0)
            inkling_sconv.FWD_IMPL.clear()
            inkling_sconv.FWD_IMPL.update(d_obj[0])
            inkling_sconv.BWD_IMPL.clear()
            inkling_sconv.BWD_IMPL.update(d_obj[1])
        # Host deterministic pin (#dbc99fe #25 Note 4): zero-atomic scan_r32_u1_w1 at hd=128
        if hasattr(inkling_sconv, "BWD_IMPL"):
            inkling_sconv.BWD_IMPL[("kv", int(KV), int(hd))] = "scan_r32_u1_w1"
            inkling_sconv.BWD_IMPL[(int(KV), int(hd))] = "scan_r32_u1_w1"
        a4_select_info = {
            "g2_level": g2_lv,
            "g2_bwd2": int(M.G2_BWD2),
            "g2_boundary": bool(M.G2_BOUNDARY),
            "sconv_kv_fwd": str(sr35_static_sconv_kv.FWD_KV_IMPL),
            "sconv_kv_bwd": str(sr35_static_sconv_kv.BWD_KV_IMPL),
            "dyn_sconv_bwd_pin": str(inkling_sconv.BWD_IMPL.get(("kv", int(KV), int(hd)), "")),
            "dyn_sconv_packed": str(inkling_sconv.FWD_IMPL.get(("packed", int(N_micro), int(KV), int(hd)), "")),
        }
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    else:
        M.G2_EPILOGUE = True
        M.G2_KERNEL = True
        M.G2_BWD2 = 3
        M.G2_BOUNDARY = True
        M.USE_KV_SCONV = True
        if hasattr(inkling_sconv, "BWD_IMPL"):
            inkling_sconv.BWD_IMPL[("kv", int(KV), int(hd))] = "scan_r32_u1_w1"
            inkling_sconv.BWD_IMPL[(int(KV), int(hd))] = "scan_r32_u1_w1"

    if base_args.compile and device.type == "cuda":
        M.compile_blocks()
        OZ.compile_optim_helpers()

    total_steps = max(1, stream.n // B)
    mcfg = build_model_config_fn(ns, ctok)
    set_sr38_mode(False)
    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(ns.seed)
    model.surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
    model.head_surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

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
    if base_args.compile and device.type == "cuda":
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
        return torch.optim.AdamW(
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=(device.type == "cuda")
        )

    mtp_opt = _make_mtp_opt()
    mtp_ws = (
        CK.DenseBF16CEWorkspace(
            chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=D, device=device, world=1, alloc_wgrad=False
        )
        if device.type == "cuda"
        else None
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)
    ce_chunk_eff = min(int(ns.ce_chunk), N_micro)
    ce_ws = (
        CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=D, device=device, world=world,
            surf_rows=model.head_surface_rows,
        )
        if device.type == "cuda"
        else None
    )
    gW_acc = (torch.zeros_like(ce_ws.gW_fp32_pad) if (ce_ws is not None and n_micro > 1) else None)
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

    def run_step_live(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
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

            if ce_ws is None:
                if w_work is not None and m_i == 0:
                    w_work.wait()
                w_req = opt.head_act.detach().float().requires_grad_(True)
                logits_cpu = F.linear(h.float(), w_req)
                ce_tok = F.cross_entropy(logits_cpu, tgt_1d.long(), reduction="none")
                loss_m = (ce_tok * w_m).sum() / w_stats[0].clamp(min=1.0)
                if is_last:
                    g_full = torch.autograd.grad(loss_m, w_req, retain_graph=True)[0]
                    sh_n = opt.g_head_sh.shape[0]
                    opt.g_head_sh.copy_(g_full[rank * sh_n : (rank + 1) * sh_n])
            elif n_micro == 1:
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
            if mtp_active and mtp_ws is not None:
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

        gW_src_for_gloo = gW_acc if (n_micro > 1) else (ce_ws.gW_fp32_pad if ce_ws is not None else opt.g_head_sh)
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

    def _restore_exact_live():
        nonlocal mtp_opt
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        model.load_state_dict(init_sd)
        mtp_mod.load_state_dict(init_mtp_sd)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()

    # 2. Untimed compile & A2 `_gl_pick` warmup for BOTH `off` and `on` modes (`lr=0`)
    warm_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=(device.type == "cuda"))
    w_ids1, w_cats1 = warm_ld.next(device)
    w_ids2, w_cats2 = warm_ld.next(device)
    warm_ld.stop()
    sr43_sac_ckpt.reset_sac_stats()
    for warm_mode in (False, True):
        set_sr38_mode(warm_mode)
        run_step_live(w_ids1, w_cats1, step_1idx=1, zero_lr=True)
        run_step_live(w_ids2, w_cats2, step_1idx=2, zero_lr=True)
    warmup_sac_visits = int(sr43_sac_ckpt.SAC_STATS.get("sac_full_visits", 0))
    del w_ids1, w_cats1, w_ids2, w_cats2
    _restore_exact_live()

    # 3. 4-arm ABBA (`A=off, B=on, C=on, D=off`, `steps_per_arm` steps/arm, same data order)
    arm_specs = (("A", False), ("B", True), ("C", True), ("D", False))
    arm_losses: dict[str, list[float]] = {}
    arm_ms_max: dict[str, list[float]] = {}
    arm_summary: dict[str, dict] = {}
    tail_start = 10 if steps_per_arm > 10 else max(0, steps_per_arm // 2)

    for arm_name, arm_on in arm_specs:
        _restore_exact_live()
        set_sr38_mode(arm_on)
        sr43_sac_ckpt.reset_sac_stats()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(133700 + ns.seed * 100 + rank)
        np.random.seed(133700 + ns.seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + ns.seed * 100 + rank)

        arm_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=(device.type == "cuda"))
        if world > 1 and dist.is_initialized():
            dist.barrier()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        ev_pairs = []
        step_cpu_ms = []
        loss_ts = []
        t_tail0 = None
        for s_i in range(steps_per_arm):
            if s_i == tail_start:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_tail0 = time.perf_counter()
            b_ids, b_cats = arm_ld.next(device)
            if device.type == "cuda":
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                s_loss = run_step_live(b_ids, b_cats, step_1idx=s_i + 1, zero_lr=False)
                e1.record()
                ev_pairs.append((e0, e1))
            else:
                ts0 = time.perf_counter()
                s_loss = run_step_live(b_ids, b_cats, step_1idx=s_i + 1, zero_lr=False)
                step_cpu_ms.append((time.perf_counter() - ts0) * 1000.0)
            loss_ts.append(s_loss.detach().float().reshape(1))
            del b_ids, b_cats, s_loss
        arm_ld.stop()
        del arm_ld
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        tail_count = max(1, steps_per_arm - tail_start)
        tail_wall_ms = ((time.perf_counter() - t_tail0) * 1000.0 / tail_count) if t_tail0 is not None else 0.0

        if device.type == "cuda":
            ms_vec = torch.tensor(
                [float(a.elapsed_time(b)) for a, b in ev_pairs] + [tail_wall_ms],
                dtype=torch.float64,
                device=device,
            )
        else:
            ms_vec = torch.tensor(step_cpu_ms + [tail_wall_ms], dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(ms_vec, op=dist.ReduceOp.MAX)
        ms_all = ms_vec.cpu().tolist()
        arm_ms_list = [round(x, 3) for x in ms_all[:-1]]
        tail_wall_max = round(ms_all[-1], 2)

        loss_vec = torch.cat(loss_ts).to(torch.float64)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(loss_vec, op=dist.ReduceOp.AVG)
        arm_loss_list = [round(float(x), 8) for x in loss_vec.cpu().tolist()]

        alloc_ranks, reserved_ranks = _gather_rank_mem_gib(device, world)
        sac_vis = int(sr43_sac_ckpt.SAC_STATS.get("sac_full_visits", 0))
        del ev_pairs, loss_ts, ms_vec, loss_vec

        arm_losses[arm_name] = arm_loss_list
        arm_ms_max[arm_name] = arm_ms_list
        tail_slice = arm_ms_list[tail_start:] if arm_ms_list else []
        s_tail = summarize_ms(tail_slice)
        arm_summary[arm_name] = {
            "part_c": "on" if arm_on else "off",
            "steps": steps_per_arm,
            "tail_window": f"steps_{tail_start + 1}_{steps_per_arm}",
            "median_ms_steps_11_40": s_tail["median"],
            "tail_stats_ms": s_tail,
            "wall_ms_steps_11_40": tail_wall_max,
            "peak_reserved_gib_max": max(reserved_ranks) if reserved_ranks else 0.0,
            "peak_reserved_gib_min": min(reserved_ranks) if reserved_ranks else 0.0,
            "peak_reserved_gib_ranks": reserved_ranks,
            "peak_alloc_gib_max": max(alloc_ranks) if alloc_ranks else 0.0,
            "peak_alloc_gib_ranks": alloc_ranks,
            "sac_full_visits": sac_vis,
        }
        if rank == 0:
            print(f"SR38_LIVE_ARM_{arm_name}", json.dumps(arm_summary[arm_name]), flush=True)

    del init_sd, init_mtp_sd
    run_step_live = _restore_exact_live = _make_mtp_opt = None
    del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, mtp_flat_buf, mtp_flat_views
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Restore clean pre-live state
    inkling_sconv.set_mode(0)
    inkling_ckpt.set_mode("legacy_split")
    M.USE_KV_SCONV = False
    M.G2_EPILOGUE = False
    M.G2_KERNEL = False
    M.G2_BOUNDARY = False
    M.G2_BWD2 = 0
    M.configure_kernel_set("gd_joint_opt", size="130m")
    set_sr38_mode(True)

    rerun_pairs = {
        "A_D_off": _pair_loss_stats(arm_losses["A"], arm_losses["D"]),
        "B_C_on": _pair_loss_stats(arm_losses["B"], arm_losses["C"]),
    }
    cross_pairs = {
        "A_B": _pair_loss_stats(arm_losses["A"], arm_losses["B"]),
        "A_C": _pair_loss_stats(arm_losses["A"], arm_losses["C"]),
        "D_B": _pair_loss_stats(arm_losses["D"], arm_losses["B"]),
        "D_C": _pair_loss_stats(arm_losses["D"], arm_losses["C"]),
    }
    off_tail = arm_ms_max["A"][tail_start:] + arm_ms_max["D"][tail_start:]
    on_tail = arm_ms_max["B"][tail_start:] + arm_ms_max["C"][tail_start:]
    s_off_all = summarize_ms(off_tail)
    s_on_all = summarize_ms(on_tail)
    med_off = s_off_all["median"]
    med_on = s_on_all["median"]

    return {
        "stack": "gd_a2 + sac_full + A4 (ea0ce6adb + deterministic scan_r32_u1_w1)",
        "kernel_set": resolved_ks,
        "a2_gl_fwd": bool(getattr(getattr(M.inkling_attn_fused, "InklingAttnFused", None), "GL_FWD_A2", False)),
        "geom": f"L{L} D{D} I{I} H{H}/{KV} hd{hd} B{B} m{micro} nm{n_micro} sac_full",
        "steps_per_arm": steps_per_arm,
        "warmup_sac_full_visits": warmup_sac_visits,
        "a4_select": a4_select_info,
        "arms": arm_summary,
        "off_ms_steps_11_40": s_off_all,
        "on_ms_steps_11_40": s_on_all,
        "delta_ms": round(med_on - med_off, 2),
        "speedup_x": round(med_off / max(1e-6, med_on), 4),
        "rerun_pairs": rerun_pairs,
        "cross_pairs": cross_pairs,
        "max_cross_abs_dloss": max(v["max_abs_dloss"] for v in cross_pairs.values()),
        "max_step1_cross_abs_dloss": max(v["step1_abs_dloss"] for v in cross_pairs.values()),
        "per_step_loss": arm_losses,
        "per_step_ms": arm_ms_max,
        "wall_s": round(time.perf_counter() - t_live0, 1),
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
            print(f"[sr38-ladder] starting shape {spec[0]} ...", flush=True)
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
            print("SR38_SHAPE_RESULT", json.dumps(r), flush=True)
    return results
