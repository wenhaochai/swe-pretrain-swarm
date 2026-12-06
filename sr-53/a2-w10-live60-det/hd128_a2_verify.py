"""Shared Area A2 (`head_dim=128`, `1.2B`) fp32 unit verification + determinism + H100 per-op & e2e benchmark harness.

Verifies:
  1. Direct per-candidate fp32-reference & `v3`-reference accuracy on `dq_w10_pw3_det` (`sr53_attn_dq128_det`) across
     aligned (`N=2,304`) and Host-#32 unaligned (`N=2,333`) multi-document inputs, GQA ratios `(8, 4, 2)`, and both
     sliding (`w=1024`) and full-band (`is_sliding=False`) attention.
  2. Explicit visible `ValueError` on unsupported `GQA == 1` when calling `launch_dq_sr53_w10_pw3_det` directly, plus
     clean `dq_tma_hp1` dispatch for `GQA == 1` under `gd_a2_dq_det`.
  3. 10-call bitwise `torch.equal` determinism across ALL THREE `(dq, dr, dP)` outputs of `dq_w10_pw3_det` at both
     `N=2,333` and `N=32,768` (sliding & full), contrasted against `dq_tmap_hp4` (`gd_a2`) atomic `dP` spread, plus
     compiled `sm_90a` cubin resource check (`0` spills, `<= 116,224 B` SMEM -> `2 CTAs/SM`, `0` atomics).
  4. Exact fp32-reference forward + 6-gradient (`dq, dk, dv, dr, dP, dsinks`) parity + `torch.inference_mode()` safety
     across all four Rule 12 ladder shapes (`130M, 300M, 520M, 1.2B`) under `gd_a2_dq_det`.
  5. 25-rep H100 CUDA-event per-op (`fwd`, `dq`, `dkv`) and end-to-end `InklingAttnFused` (`15x slide + 3x full`)
     benchmarks at `1.2B` (`H=16, KV=4, HD=128, DR=16, REL=1024`) for `N=32,768` (and `N=65,536` in non-smoke runs),
     comparing `gd_joint_opt`, `gd_g1h128`, `gd_a2` (`dq_tmap_hp4`), and `gd_a2_dq_det` (`dq_w10_pw3_det`).
"""
from __future__ import annotations

import math
import torch

import inkling_attn_fused as IAF
import sr53_attn_dq128_det as DQ_DET


def _rel_errs(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af, bf = a.detach().float(), b.detach().float()
    rms = float(((af - bf).norm() / bf.norm().clamp_min(1e-12)).item())
    mx = float(((af - bf).abs().max() / bf.abs().max().clamp_min(1e-12)).item())
    return rms, mx


def _make_doc_bounds(cu_list: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    N = cu_list[-1]
    ds = torch.empty(N, dtype=torch.int32, device=device)
    de = torch.empty(N, dtype=torch.int32, device=device)
    for s, e in zip(cu_list[:-1], cu_list[1:]):
        ds[s:e] = s
        de[s:e] = e
    return ds, de


def ref_attn_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    doc_start: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
    dout: torch.Tensor,
):
    """Exact dense fp32 reference for Inkling band + far-field causal doc-masked attention with sink & rel-lag bias."""
    N, H, HD = q.shape
    KV = k.shape[1]
    gqa = H // KV
    qf = q.detach().float().requires_grad_(True)
    kf = k.detach().float().requires_grad_(True)
    vf = v.detach().float().requires_grad_(True)
    rf = rel_states.detach().float().requires_grad_(True)
    Pf = rel_proj_w.detach().float().requires_grad_(True)
    sf = sinks.detach().float().requires_grad_(True)

    ke = kf.repeat_interleave(gqa, dim=1)
    ve = vf.repeat_interleave(gqa, dim=1)
    scale = 1.0 / math.sqrt(float(HD))
    scores = torch.einsum("mhd,nhd->hmn", qf, ke) * scale

    idx = torch.arange(N, device=q.device)
    lag = idx[:, None] - idx[None, :]
    in_rel = (lag >= 0) & (lag < rel_ext)
    lag_clamped = lag.clamp(0, rel_ext - 1)
    rel_all = torch.einsum("mhc,lc->hml", rf, Pf)
    bias = rel_all.gather(2, lag_clamped.unsqueeze(0).expand(H, N, N))
    scores = scores + torch.where(in_rel.unsqueeze(0), bias, torch.zeros_like(bias))

    valid = (lag >= 0) & (idx[None, :] >= doc_start[:, None])
    if is_sliding:
        valid = valid & (lag < window)
    scores = torch.where(valid.unsqueeze(0), scores, torch.full_like(scores, -float("inf")))

    if sf.ndim == 1:
        sink_col = sf[:, None, None].expand(H, N, 1)
    else:
        sink_col = sf.permute(1, 0).unsqueeze(-1)
    logits = torch.cat([scores, sink_col], dim=-1)
    probs = torch.softmax(logits, dim=-1)[..., :N]
    out = torch.einsum("hmn,nhd->mhd", probs, ve)
    (out * dout.detach().float()).sum().backward()
    return out.detach(), qf.grad, kf.grad, vf.grad, rf.grad, Pf.grad, sf.grad


def _bench_ms(fn, warmup: int = 5, reps: int = 25) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    e1.synchronize()
    return float(e0.elapsed_time(e1)) / float(reps)


def _check_10call_det(fn, bwd_args, n_calls: int = 10) -> dict:
    dq0, dr0, dp0 = fn(*bwd_args)
    dq0 = dq0.clone()
    dr0 = dr0.clone()
    dp0 = dp0.clone()
    dq_eq = True
    dr_eq = True
    dp_eq = True
    max_dq = 0.0
    max_dr = 0.0
    max_dp = 0.0
    for _ in range(n_calls - 1):
        dqi, dri, dpi = fn(*bwd_args)
        dq_eq = dq_eq and bool(torch.equal(dqi, dq0))
        dr_eq = dr_eq and bool(torch.equal(dri, dr0))
        dp_eq = dp_eq and bool(torch.equal(dpi, dp0))
        max_dq = max(max_dq, float((dqi.float() - dq0.float()).abs().max().item()))
        max_dr = max(max_dr, float((dri.float() - dr0.float()).abs().max().item()))
        max_dp = max(max_dp, float((dpi.float() - dp0.float()).abs().max().item()))
    return {
        "all3_bit_exact": bool(dq_eq and dr_eq and dp_eq),
        "dq_bit_exact": dq_eq,
        "dr_bit_exact": dr_eq,
        "dP_bit_exact": dp_eq,
        "max_abs_dq": max_dq,
        "max_abs_dr": max_dr,
        "max_abs_dP": max_dp,
    }


def _inspect_det_cubin() -> dict:
    info: dict = {}
    cache = getattr(DQ_DET._bwd_dq_kernel_w10_pw3_det, "cache", None)
    if isinstance(cache, dict):
        for _, compiled in cache.items():
            for val in (compiled.values() if isinstance(compiled, dict) else (compiled,)):
                md = getattr(val, "metadata", None)
                n_regs = getattr(val, "n_regs", None)
                n_spills = getattr(val, "n_spills", None)
                smem = getattr(md, "shared", None) if md is not None else None
                asm = getattr(val, "asm", {}) or {}
                ptx = asm.get("ptx", "") if isinstance(asm, dict) else ""
                has_atom_add = ("atom.global" in ptx) or ("red.global" in ptx)
                if n_regs is not None or smem is not None:
                    info = {
                        "n_regs": n_regs,
                        "n_spills": n_spills,
                        "smem_bytes": smem,
                        "two_ctas_per_sm": bool(smem is not None and smem <= 116224),
                        "ptx_global_atomics": has_atom_add,
                    }
                    return info
    return info


def run_a2_verify(device: torch.device, bench_reps: int = 25, is_smoke: bool = False) -> tuple[bool, list[str], dict]:
    lines: list[str] = []
    metrics: dict = {
        "unit_ok": True,
        "gqa1_value_error_ok": False,
        "det_checks": {},
        "cubin": {},
        "dq_cands": {},
        "ladder_shapes": {},
        "bench_32k": {},
        "bench_65k": {},
        "e2e_32k": {},
    }
    all_ok = True
    gen = torch.Generator(device=device).manual_seed(20261206)

    # 1. Explicit visible ValueError check on unsupported GQA == 1 when calling sr53_attn_dq128_det directly
    ds_g1, de_g1 = _make_doc_bounds([0, 256, 512], device)
    q_g1 = torch.randn((512, 8, 128), generator=gen, device=device, dtype=torch.bfloat16)
    k_g1 = torch.randn((512, 8, 128), generator=gen, device=device, dtype=torch.bfloat16)
    v_g1 = torch.randn((512, 8, 128), generator=gen, device=device, dtype=torch.bfloat16)
    r_g1 = torch.randn((512, 8, 16), generator=gen, device=device, dtype=torch.bfloat16)
    P_g1 = torch.randn((1024, 16), generator=gen, device=device, dtype=torch.float32)
    sk_g1 = torch.full((512, 8), -30.0, device=device, dtype=torch.float32)
    do_g1 = torch.randn((512, 8, 128), generator=gen, device=device, dtype=torch.bfloat16)
    out_g1, lse_g1 = IAF._band_fwd_v3(q_g1, k_g1, v_g1, r_g1, P_g1, sk_g1, ds_g1, de_g1, True, 1024, 1024)
    dl_g1 = (do_g1.float() * out_g1.float()).sum(-1).contiguous()
    gqa1_raised = False
    try:
        IAF._dq_w10_pw3_det(do_g1, q_g1, k_g1, v_g1, r_g1, P_g1, lse_g1, dl_g1, ds_g1, de_g1, True, 1024, 1024)
    except ValueError as exc:
        gqa1_raised = ("even GQA" in str(exc))
    metrics["gqa1_value_error_ok"] = gqa1_raised
    all_ok = all_ok and gqa1_raised
    lines.append(f"[A2 GUARD GQA=1] dq_w10_pw3_det raises visible ValueError on GQA=1: {'PASS' if gqa1_raised else 'FAIL'}")

    # 2. Direct per-candidate fp32-reference & v3-reference unit tests at HD=128 across N in (2304, 2333) & GQA in (8, 4, 2, 1)
    unit_doc_specs = (
        (2304, [0, 384, 1152, 1728, 2304]),
        (2333, [0, 317, 1190, 1703, 2333]),
    )
    for N_u, cu_u in unit_doc_specs:
        ds_u, de_u = _make_doc_bounds(cu_u, device)
        gqa_pairs = ((16, 4),) if N_u == 2304 else ((16, 2), (16, 4), (8, 4), (8, 8))
        for H_u, KV_u in gqa_pairs:
            gqa_u = H_u // KV_u
            q_u = torch.randn((N_u, H_u, 128), generator=gen, device=device, dtype=torch.bfloat16)
            k_u = torch.randn((N_u, KV_u, 128), generator=gen, device=device, dtype=torch.bfloat16)
            v_u = torch.randn((N_u, KV_u, 128), generator=gen, device=device, dtype=torch.bfloat16)
            r_u = torch.randn((N_u, H_u, 16), generator=gen, device=device, dtype=torch.bfloat16)
            P_u = (torch.randn((1024, 16), generator=gen, device=device, dtype=torch.float32) * 0.5).contiguous()
            sinks_neg = torch.full((N_u, H_u), -30.0, device=device, dtype=torch.float32)
            do_u = torch.randn((N_u, H_u, 128), generator=gen, device=device, dtype=torch.bfloat16)

            for sl_u in (True, False):
                win_u = 1024
                out_ref_u, dq_ref, dk_ref, dv_ref, dr_ref, dP_ref, _ = ref_attn_fp32(
                    q_u, k_u, v_u, r_u, P_u, sinks_neg, ds_u, is_sliding=sl_u, window=win_u, rel_ext=1024, dout=do_u
                )
                fwd_args_u = (q_u, k_u, v_u, r_u, P_u, sinks_neg, ds_u, de_u, sl_u, win_u, 1024)
                out_v3, lse_v3 = IAF._band_fwd_v3(*fwd_args_u)
                dl_v3 = (do_u.float() * out_v3.float()).sum(-1).contiguous()
                bwd_args = (do_u, q_u, k_u, v_u, r_u, P_u, lse_v3, dl_v3, ds_u, de_u, sl_u, win_u, 1024)

                dq_list = [
                    ("gl2h", IAF._dq_gl2h),
                    ("dq_w8", IAF._dq_w8),
                    ("dq_tma_hp1", IAF._dq_tma_hp1),
                ]
                if gqa_u % 2 == 0:
                    dq_list.append(("dq_tmap_hp2", IAF._dq_tmap_hp2))
                    dq_list.append(("dq_w10_pw3_det", IAF._dq_w10_pw3_det))
                if gqa_u % 4 == 0:
                    dq_list.append(("dq_tmap_hp4", IAF._dq_tmap_hp4))

                for cname, cfn in dq_list:
                    dq_c, dr_c, dP_c = cfn(*bwd_args)
                    e_dq = _rel_errs(dq_c, dq_ref)
                    e_dr = _rel_errs(dr_c, dr_ref)
                    e_dp = _rel_errs(dP_c, dP_ref)
                    cand_ok = (
                        e_dq[0] < 1.5e-2 and e_dq[1] < 8e-2
                        and e_dr[0] < 1.8e-2 and e_dr[1] < 9e-2
                        and e_dp[0] < 1.8e-2 and e_dp[1] < 9e-2
                    )
                    det_tag = ""
                    if cname == "dq_w10_pw3_det":
                        det_u = _check_10call_det(cfn, bwd_args, n_calls=10)
                        cand_ok = cand_ok and det_u["all3_bit_exact"]
                        metrics["det_checks"][f"N{N_u}_gqa{gqa_u}_sl{int(sl_u)}"] = det_u
                        det_tag = f" det3={'10/10' if det_u['all3_bit_exact'] else 'FAIL'}"
                    all_ok = all_ok and cand_ok
                    tag = f"N{N_u}_gqa{gqa_u}_sl{int(sl_u)}_{cname}"
                    metrics["dq_cands"][tag] = {
                        "ok": cand_ok,
                        "dq": [round(e_dq[0], 6), round(e_dq[1], 6)],
                        "dr": [round(e_dr[0], 6), round(e_dr[1], 6)],
                        "dP": [round(e_dp[0], 6), round(e_dp[1], 6)],
                    }
                    if gqa_u == 4 and (sl_u or cname == "dq_w10_pw3_det"):
                        lines.append(
                            f"[A2 UNIT N={N_u} dq gqa=4 sl={int(sl_u)}] {cname:<16s} {'PASS' if cand_ok else 'FAIL'} "
                            f"vs_fp32 dq={e_dq[0]:.2e}/{e_dq[1]:.2e} dr={e_dr[0]:.2e}/{e_dr[1]:.2e} "
                            f"dP={e_dp[0]:.2e}/{e_dp[1]:.2e}{det_tag}"
                        )

    cubin_info = _inspect_det_cubin()
    metrics["cubin"] = cubin_info
    if cubin_info:
        cubin_ok = (
            cubin_info.get("n_spills") == 0
            and bool(cubin_info.get("two_ctas_per_sm"))
            and not bool(cubin_info.get("ptx_global_atomics"))
        )
        all_ok = all_ok and cubin_ok
        lines.append(
            f"[A2 CUBIN dq_w10_pw3_det] {'PASS' if cubin_ok else 'FAIL'} "
            f"regs={cubin_info.get('n_regs')} spills={cubin_info.get('n_spills')} "
            f"smem={cubin_info.get('smem_bytes')}B two_ctas_per_sm={cubin_info.get('two_ctas_per_sm')} "
            f"ptx_global_atomics={cubin_info.get('ptx_global_atomics')}"
        )

    # 3. All 4 Rule 12 ladder shapes (+ GQA=1 HD=128 fallback) e2e InklingAttnFused fwd + 6-grad bwd + inference_mode
    IAF.set_a2_attn_mode("gd_a2_dq_det")
    N_l = 2333
    ds_l, de_l = _make_doc_bounds([0, 317, 1190, 1703, 2333], device)
    ladder_specs = [
        ("130M", 8, 2, 64),
        ("300M", 12, 4, 64),
        ("520M", 16, 4, 64),
        ("1.2B", 16, 4, 128),
        ("1.2B_gqa1", 8, 8, 128),
    ]
    for sname, H_s, KV_s, HD_s in ladder_specs:
        for sl_s, win_s in ((True, 1024), (False, 32768)):
            q_s = torch.randn((N_l, H_s, HD_s), generator=gen, device=device, dtype=torch.bfloat16, requires_grad=True)
            k_s = torch.randn((N_l, KV_s, HD_s), generator=gen, device=device, dtype=torch.bfloat16, requires_grad=True)
            v_s = torch.randn((N_l, KV_s, HD_s), generator=gen, device=device, dtype=torch.bfloat16, requires_grad=True)
            r_s = torch.randn((N_l, H_s, 16), generator=gen, device=device, dtype=torch.bfloat16, requires_grad=True)
            P_s = (torch.randn((1024, 16), generator=gen, device=device, dtype=torch.float32) * 0.4).detach().requires_grad_(True)
            sk_s = (torch.randn((N_l, H_s), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).detach().requires_grad_(True)
            do_s = torch.randn((N_l, H_s, HD_s), generator=gen, device=device, dtype=torch.bfloat16)

            out_ref, dq_r, dk_r, dv_r, dr_r, dP_r, dsk_r = ref_attn_fp32(
                q_s, k_s, v_s, r_s, P_s, sk_s, ds_l, is_sliding=sl_s, window=win_s, rel_ext=1024, dout=do_s
            )
            out_f = IAF.InklingAttnFused.apply(q_s, k_s, v_s, r_s, P_s, sk_s, ds_l, de_l, sl_s, win_s, 1024)
            (out_f.float() * do_s.float()).sum().backward()

            with torch.inference_mode():
                out_inf = IAF.inkling_attn_fused(
                    q_s.detach(), k_s.detach(), v_s.detach(), r_s.detach(), P_s.detach(), sk_s.detach(),
                    ds_l, de_l, sl_s, win_s, 1024
                )
                out_inf_apply = IAF.InklingAttnFused.apply(
                    q_s.detach(), k_s.detach(), v_s.detach(), r_s.detach(), P_s.detach(), sk_s.detach(),
                    ds_l, de_l, sl_s, win_s, 1024
                )

            errs_all = [
                _rel_errs(out_f, out_ref),
                _rel_errs(out_inf, out_ref),
                _rel_errs(q_s.grad, dq_r),
                _rel_errs(k_s.grad, dk_r),
                _rel_errs(v_s.grad, dv_r),
                _rel_errs(r_s.grad, dr_r),
                _rel_errs(P_s.grad, dP_r),
                _rel_errs(sk_s.grad, dsk_r),
            ]
            max_rms = max(x[0] for x in errs_all)
            max_rel = max(x[1] for x in errs_all)
            inf_diff = max(
                float((out_inf.float() - out_f.detach().float()).abs().max().item()),
                float((out_inf_apply.float() - out_f.detach().float()).abs().max().item()),
            )
            s_ok = (max_rms < 2.0e-2 and max_rel < 9.5e-2 and inf_diff == 0.0)
            all_ok = all_ok and s_ok
            key_s = f"{sname}_{'slide' if sl_s else 'full'}"
            metrics["ladder_shapes"][key_s] = {
                "ok": s_ok,
                "max_rms": round(max_rms, 6),
                "max_rel": round(max_rel, 6),
                "inf_diff": inf_diff,
            }
            lines.append(
                f"[A2 LADDER {key_s:<15s}] {'PASS' if s_ok else 'FAIL'} "
                f"max_rms={max_rms:.2e} max_rel={max_rel:.2e} inf_max_diff={inf_diff:.1e}"
            )

    # 4. 25-rep H100 per-op + 10-call 32K determinism + E2E benchmark at 1.2B (H=16, KV=4, HD=128, DR=16, REL=1024)
    bench_shapes = ((32768, "bench_32k"),) if is_smoke else ((32768, "bench_32k"), (65536, "bench_65k"))
    for N_b, b_key in bench_shapes:
        step_doc = 4096
        cu_b = list(range(0, N_b + 1, step_doc))
        ds_b, de_b = _make_doc_bounds(cu_b, device)
        q_b = torch.randn((N_b, 16, 128), generator=gen, device=device, dtype=torch.bfloat16)
        k_b = torch.randn((N_b, 4, 128), generator=gen, device=device, dtype=torch.bfloat16)
        v_b = torch.randn((N_b, 4, 128), generator=gen, device=device, dtype=torch.bfloat16)
        r_b = torch.randn((N_b, 16, 16), generator=gen, device=device, dtype=torch.bfloat16)
        P_b = (torch.randn((1024, 16), generator=gen, device=device, dtype=torch.float32) * 0.2).contiguous()
        sk_b = torch.zeros((N_b, 16), device=device, dtype=torch.float32)
        do_b = torch.randn((N_b, 16, 128), generator=gen, device=device, dtype=torch.bfloat16)
        out_b, lse_b = IAF._band_fwd_v3(q_b, k_b, v_b, r_b, P_b, sk_b, ds_b, de_b, True, 1024, 1024)
        dl_b = (do_b.float() * out_b.float()).sum(-1).contiguous()
        fa_b = (q_b, k_b, v_b, r_b, P_b, sk_b, ds_b, de_b, True, 1024, 1024)
        ba_b = (do_b, q_b, k_b, v_b, r_b, P_b, lse_b, dl_b, ds_b, de_b, True, 1024, 1024)

        fwd_ops = [
            ("v3", IAF._band_fwd_v3),
            ("gl2h_tf", IAF._band_fwd_gl2h_tf),
            *list(IAF._A2_EXTRA_CANDS.get("fwd", ())),
        ]
        dq_ops = [
            ("v3", IAF._dq_v3),
            ("dq_w8", IAF._dq_w8),
            ("dq_tmap_hp4", IAF._dq_tmap_hp4),
            ("dq_w10_pw3_det", IAF._dq_w10_pw3_det),
        ]
        dkv_ops = [
            ("v3", IAF._dkv_v3),
            ("dkv_w8", IAF._dkv_w8),
            *list(IAF._A2_EXTRA_CANDS.get("dkv", ())),
        ]

        f_ms = {nm: round(_bench_ms(lambda f=fn: f(*fa_b), reps=bench_reps), 3) for nm, fn in fwd_ops}
        q_ms = {nm: round(_bench_ms(lambda f=fn: f(*ba_b), reps=bench_reps), 3) for nm, fn in dq_ops}
        k_ms = {nm: round(_bench_ms(lambda f=fn: f(*ba_b), reps=bench_reps), 3) for nm, fn in dkv_ops}
        metrics[b_key] = {"fwd_ms": f_ms, "dq_ms": q_ms, "dkv_ms": k_ms}
        lines.append(f"[A2 BENCH N={N_b} fwd_ms] " + " ".join(f"{k}={v:.3f}" for k, v in f_ms.items()))
        lines.append(f"[A2 BENCH N={N_b} dq_ms ] " + " ".join(f"{k}={v:.3f}" for k, v in q_ms.items()))
        lines.append(f"[A2 BENCH N={N_b} dkv_ms] " + " ".join(f"{k}={v:.3f}" for k, v in k_ms.items()))

        if N_b == 32768:
            det_32k_slide = _check_10call_det(IAF._dq_w10_pw3_det, ba_b, n_calls=10)
            det_32k_hp4 = _check_10call_det(IAF._dq_tmap_hp4, ba_b, n_calls=10)
            all_ok = all_ok and det_32k_slide["all3_bit_exact"]
            metrics["det_checks"]["N32768_gqa4_sl1_dq_w10_pw3_det"] = det_32k_slide
            metrics["det_checks"]["N32768_gqa4_sl1_dq_tmap_hp4"] = det_32k_hp4

            out_bf, lse_bf = IAF._band_fwd_v3(q_b, k_b, v_b, r_b, P_b, sk_b, ds_b, de_b, False, 32768, 1024)
            dl_bf = (do_b.float() * out_bf.float()).sum(-1).contiguous()
            ba_bf = (do_b, q_b, k_b, v_b, r_b, P_b, lse_bf, dl_bf, ds_b, de_b, False, 32768, 1024)
            det_32k_full = _check_10call_det(IAF._dq_w10_pw3_det, ba_bf, n_calls=10)
            all_ok = all_ok and det_32k_full["all3_bit_exact"]
            metrics["det_checks"]["N32768_gqa4_sl0_dq_w10_pw3_det"] = det_32k_full
            lines.append(
                f"[A2 DET N=32768 10-call] dq_w10_pw3_det slide_bit_exact={det_32k_slide['all3_bit_exact']} "
                f"full_bit_exact={det_32k_full['all3_bit_exact']} (max_dP={det_32k_slide['max_abs_dP']:.1e}) | "
                f"dq_tmap_hp4 dP_bit_exact={det_32k_hp4['dP_bit_exact']} (atomic max_dP={det_32k_hp4['max_abs_dP']:.2e})"
            )

            qf_ms = {
                nm: round(_bench_ms(lambda f=fn: f(*ba_bf), reps=max(10, bench_reps // 2)), 3)
                for nm, fn in dq_ops
                if nm in ("dq_tmap_hp4", "dq_w10_pw3_det")
            }
            metrics[b_key]["dq_full_ms"] = qf_ms
            lines.append(f"[A2 BENCH N={N_b} dq_full] " + " ".join(f"{k}={v:.3f}" for k, v in qf_ms.items()))

            for mode_nm in ("gd_joint_opt", "gd_g1h128", "gd_a2", "gd_a2_dq_det"):
                IAF.set_a2_attn_mode(mode_nm)
                mode_res = {}
                for sl_e, win_e, lbl in ((True, 1024, "slide"), (False, 32768, "full")):
                    q_e = q_b.detach().clone().requires_grad_(True)
                    k_e = k_b.detach().clone().requires_grad_(True)
                    v_e = v_b.detach().clone().requires_grad_(True)
                    r_e = r_b.detach().clone().requires_grad_(True)
                    P_e = P_b.detach().clone().requires_grad_(True)
                    sk_e = sk_b.detach().clone().requires_grad_(True)

                    def _run_e2e():
                        q_e.grad = k_e.grad = v_e.grad = r_e.grad = P_e.grad = sk_e.grad = None
                        o_e = IAF.InklingAttnFused.apply(q_e, k_e, v_e, r_e, P_e, sk_e, ds_b, de_b, sl_e, win_e, 1024)
                        o_e.backward(do_b)

                    _run_e2e()
                    mode_res[lbl] = round(_bench_ms(_run_e2e, reps=bench_reps), 3)
                mode_res["18L_attn_ms"] = round(15.0 * mode_res["slide"] + 3.0 * mode_res["full"], 2)
                metrics["e2e_32k"][mode_nm] = mode_res
            lines.append(
                "[A2 E2E N=32768 fwd+bwd] "
                + " | ".join(
                    f"{m}: slide={d['slide']:.3f}ms full={d['full']:.3f}ms 18L={d['18L_attn_ms']:.2f}ms"
                    for m, d in metrics["e2e_32k"].items()
                )
            )

    IAF.set_a2_attn_mode("gd_a2_dq_det")
    metrics["unit_ok"] = all_ok
    return all_ok, lines, metrics
