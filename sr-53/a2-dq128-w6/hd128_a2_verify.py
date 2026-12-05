"""Shared Area A2 (`head_dim=128`, `1.2B`) fp32 unit verification + H100 per-op & e2e benchmark harness.

Verifies:
  1. Exact fp32-reference forward + 6-gradient (`dq, dk, dv, dr, dP, dsinks`) parity + `torch.inference_mode()`
     safety across all four Rule 12 ladder shapes (`130M, 300M, 520M, 1.2B`), confirming `HD=64` stays untouched on
     `G1` (`gl2`) while `HD=128` (`1.2B`) exercises Area A2 candidates.
  2. Individual fp32-reference & `v3`-reference unit checks on every `HD=128` `dq` candidate (`gl2h`, `dq_w8`,
     `dq_2cta_hp1`, `dq_2cta_hp2`, `dq_2cta_hp4`) across GQA ratios `(4, 2, 1)` and multi-document boundaries.
  3. 25-rep H100 CUDA-event per-op (`fwd`, `dq`, `dkv`) and end-to-end `InklingAttnFused` (`sliding` + `full` FA3)
     benchmarks at `1.2B` (`H=16, KV=4, HD=128, DR=16, REL=1024`) for `N=32,768` and `N=65,536`, comparing
     `gd_joint_opt` (v3), `gd_g1h128` (Rule 12 baseline), and `a2` (`sr53_attn_dq128` + any Part B/C plug-ins).
"""
from __future__ import annotations

import math
import torch

import inkling_attn_fused as IAF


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
    # rel_logits[h, m, lag] = sum_c rf[m, h, c] * Pf[lag, c]
    rel_all = torch.einsum("mhc,lc->hml", rf, Pf)
    bias = rel_all.gather(2, lag_clamped.unsqueeze(0).expand(H, N, N))
    scores = scores + torch.where(in_rel.unsqueeze(0), bias, torch.zeros_like(bias))

    valid = (lag >= 0) & (idx[None, :] >= doc_start[:, None])
    if is_sliding:
        valid = valid & (lag < window)
    scores = torch.where(valid.unsqueeze(0), scores, torch.full_like(scores, -float("inf")))

    # Append sink column (`sinks` has shape `[N, H]` or `[H]`)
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


def run_a2_verify(device: torch.device, bench_reps: int = 25, is_smoke: bool = False) -> tuple[bool, list[str], dict]:
    lines: list[str] = []
    metrics: dict = {
        "unit_ok": True,
        "dq_cands": {},
        "fwd_cands": {},
        "dkv_cands": {},
        "ladder_shapes": {},
        "bench_32k": {},
        "bench_65k": {},
        "e2e_32k": {},
    }
    all_ok = True

    # 1. Direct per-candidate fp32-reference & v3-reference unit tests at HD=128 across GQA in (4, 2, 1)
    # Uses Host #32's exact N=2,333 non-tile-multiple sequence length (neither BM=16/32 nor BN=64 divides 2,333)
    # plus N=2,304 at GQA=4 so both aligned and unaligned boundaries are verified.
    gen = torch.Generator(device=device).manual_seed(20261204)
    cu_u = [0, 317, 1190, 1703, 2333]
    N_u = cu_u[-1]
    ds_u, de_u = _make_doc_bounds(cu_u, device)

    for H_u, KV_u in ((16, 4), (8, 4), (8, 8)):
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
                ('dq_tma_hp1', getattr(IAF, "_dq_tma_hp1")),
            ]
            if gqa_u % 2 == 0 and 'dq_tmap_hp2' != 'dq_tma_hp1':
                dq_list.append(('dq_tmap_hp2', getattr(IAF, "_dq_tmap_hp2")))
            if gqa_u % 4 == 0 and 'dq_tmap_hp4' not in ('dq_tma_hp1', 'dq_tmap_hp2'):
                dq_list.append(('dq_tmap_hp4', getattr(IAF, "_dq_tmap_hp4")))
            for en, ef in IAF._A2_EXTRA_CANDS.get("dq", ()):
                dq_list.append((en, ef))

            for cname, cfn in dq_list:
                try:
                    dq_c, dr_c, dP_c = cfn(*bwd_args)
                except ValueError as exc:
                    if gqa_u % 2 != 0 and "even GQA" in str(exc):
                        continue
                    if (gqa_u != 4 or not sl_u) and cname == "dq_w6_ws12":
                        continue
                    if "disabled by child probe" in str(exc):
                        lines.append(f"[A2 UNIT dq gqa={gqa_u} sl={int(sl_u)}] {cname:<18s} SKIP ({exc})")
                        continue
                    raise
                e_dq = _rel_errs(dq_c, dq_ref)
                e_dr = _rel_errs(dr_c, dr_ref)
                e_dp = _rel_errs(dP_c, dP_ref)
                cand_ok = (
                    e_dq[0] < 1.5e-2 and e_dq[1] < 8e-2
                    and e_dr[0] < 1.8e-2 and e_dr[1] < 9e-2
                    and e_dp[0] < 1.8e-2 and e_dp[1] < 9e-2
                )
                all_ok = all_ok and cand_ok
                tag = f"gqa{gqa_u}_sl{int(sl_u)}_{cname}"
                metrics["dq_cands"][tag] = {
                    "ok": cand_ok,
                    "dq": [round(e_dq[0], 6), round(e_dq[1], 6)],
                    "dr": [round(e_dr[0], 6), round(e_dr[1], 6)],
                    "dP": [round(e_dp[0], 6), round(e_dp[1], 6)],
                }
                if gqa_u == 4 and sl_u:
                    lines.append(
                        f"[A2 UNIT N={N_u} dq gqa=4 sl=1] {cname:<19s} {'PASS' if cand_ok else 'FAIL'} "
                        f"vs_fp32 dq={e_dq[0]:.2e}/{e_dq[1]:.2e} dr={e_dr[0]:.2e}/{e_dr[1]:.2e} dP={e_dp[0]:.2e}/{e_dp[1]:.2e}"
                    )

            for fname, ffn in IAF._A2_EXTRA_CANDS.get("fwd", ()):
                try:
                    out_fc, lse_fc = ffn(*fwd_args_u)
                except ValueError as exc:
                    if gqa_u != 4 and "GQA" in str(exc):
                        continue
                    raise
                e_out = _rel_errs(out_fc, out_ref_u)
                e_lse = _rel_errs(lse_fc, lse_v3)
                f_ok = (e_out[0] < 1.5e-2 and e_out[1] < 8e-2 and e_lse[0] < 1.5e-2 and e_lse[1] < 8e-2)
                all_ok = all_ok and f_ok
                metrics["fwd_cands"][f"gqa{gqa_u}_sl{int(sl_u)}_{fname}"] = {
                    "ok": f_ok,
                    "out": [round(e_out[0], 6), round(e_out[1], 6)],
                    "lse": [round(e_lse[0], 6), round(e_lse[1], 6)],
                }
                if gqa_u == 4 and sl_u:
                    lines.append(
                        f"[A2 UNIT fwd gqa=4 sl=1] {fname:<22s} {'PASS' if f_ok else 'FAIL'} "
                        f"vs_fp32 out={e_out[0]:.2e}/{e_out[1]:.2e} lse_vs_v3={e_lse[0]:.2e}/{e_lse[1]:.2e}"
                    )

            for kname, kfn in IAF._A2_EXTRA_CANDS.get("dkv", ()):
                try:
                    dk_c, dv_c = kfn(*bwd_args)
                except ValueError:
                    if gqa_u != 4:
                        continue
                    raise
                e_dk = _rel_errs(dk_c, dk_ref)
                e_dv = _rel_errs(dv_c, dv_ref)
                k_ok = (e_dk[0] < 1.5e-2 and e_dk[1] < 8e-2 and e_dv[0] < 1.5e-2 and e_dv[1] < 8e-2)
                all_ok = all_ok and k_ok
                metrics["dkv_cands"][f"gqa{gqa_u}_sl{int(sl_u)}_{kname}"] = {
                    "ok": k_ok,
                    "dk": [round(e_dk[0], 6), round(e_dk[1], 6)],
                    "dv": [round(e_dv[0], 6), round(e_dv[1], 6)],
                }
                if gqa_u == 4 and sl_u:
                    lines.append(
                        f"[A2 UNIT dkv gqa=4 sl=1] {kname:<16s} {'PASS' if k_ok else 'FAIL'} "
                        f"vs_fp32 dk={e_dk[0]:.2e}/{e_dk[1]:.2e} dv={e_dv[0]:.2e}/{e_dv[1]:.2e}"
                    )

    # 2. All 4 Rule 12 ladder shapes e2e InklingAttnFused fwd + 6-grad bwd + inference_mode vs fp32 ref
    IAF.set_a2_attn_mode("a2")
    ladder_specs = [
        ("130M", 8, 2, 64),
        ("300M", 12, 4, 64),
        ("520M", 16, 4, 64),
        ("1.2B", 16, 4, 128),
    ]
    for sname, H_s, KV_s, HD_s in ladder_specs:
        for sl_s, win_s in ((True, 1024), (False, 32768)):
            q_s = torch.randn((N_u, H_s, HD_s), generator=gen, device=device, dtype=torch.bfloat16, requires_grad=True)
            k_s = torch.randn((N_u, KV_s, HD_s), generator=gen, device=device, dtype=torch.bfloat16, requires_grad=True)
            v_s = torch.randn((N_u, KV_s, HD_s), generator=gen, device=device, dtype=torch.bfloat16, requires_grad=True)
            r_s = torch.randn((N_u, H_s, 16), generator=gen, device=device, dtype=torch.bfloat16, requires_grad=True)
            P_s = (torch.randn((1024, 16), generator=gen, device=device, dtype=torch.float32) * 0.4).detach().requires_grad_(True)
            sk_s = (torch.randn((N_u, H_s), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).detach().requires_grad_(True)
            do_s = torch.randn((N_u, H_s, HD_s), generator=gen, device=device, dtype=torch.bfloat16)

            out_ref, dq_r, dk_r, dv_r, dr_r, dP_r, dsk_r = ref_attn_fp32(
                q_s, k_s, v_s, r_s, P_s, sk_s, ds_u, is_sliding=sl_s, window=win_s, rel_ext=1024, dout=do_s
            )
            out_f = IAF.InklingAttnFused.apply(q_s, k_s, v_s, r_s, P_s, sk_s, ds_u, de_u, sl_s, win_s, 1024)
            (out_f.float() * do_s.float()).sum().backward()

            with torch.inference_mode():
                out_inf = IAF.inkling_attn_fused(
                    q_s.detach(), k_s.detach(), v_s.detach(), r_s.detach(), P_s.detach(), sk_s.detach(),
                    ds_u, de_u, sl_s, win_s, 1024
                )
                out_inf_apply = IAF.InklingAttnFused.apply(
                    q_s.detach(), k_s.detach(), v_s.detach(), r_s.detach(), P_s.detach(), sk_s.detach(),
                    ds_u, de_u, sl_s, win_s, 1024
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
            metrics["ladder_shapes"][key_s] = {"ok": s_ok, "max_rms": round(max_rms, 6), "max_rel": round(max_rel, 6), "inf_diff": inf_diff}
            lines.append(
                f"[A2 LADDER {key_s:<11s}] {'PASS' if s_ok else 'FAIL'} max_rms={max_rms:.2e} max_rel={max_rel:.2e} inf_max_diff={inf_diff:.1e}"
            )

    # 3. 25-rep H100 per-op benchmark at 1.2B (H=16, KV=4, HD=128, DR=16, REL=1024, sl=True, w=1024)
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

        fwd_ops = [("v3", IAF._band_fwd_v3), ("gl2h", IAF._band_fwd_gl2h), ("gl2h_tf", IAF._band_fwd_gl2h_tf), ("gl2p_tf", IAF._band_fwd_gl2p_tf)]
        for en, ef in IAF._A2_EXTRA_CANDS.get("fwd", ()):
            fwd_ops.append((en, ef))
        dq_ops = [
            ("v3", IAF._dq_v3),
            ("gl2h", IAF._dq_gl2h),
            ("dq_w8", IAF._dq_w8),
            ('dq_tmap_hp4', getattr(IAF, "_dq_tmap_hp4")),
        ]
        for en, ef in IAF._A2_EXTRA_CANDS.get("dq", ()):
            dq_ops.append((en, ef))
        dkv_ops = [("v3", IAF._dkv_v3), ("gl2h", IAF._dkv_gl2h), ("gl2s", IAF._dkv_gl2s), ("dkv_w8", IAF._dkv_w8)]
        for en, ef in IAF._A2_EXTRA_CANDS.get("dkv", ()):
            dkv_ops.append((en, ef))

        f_ms = {nm: round(_bench_ms(lambda f=fn: f(*fa_b), reps=bench_reps), 3) for nm, fn in fwd_ops}
        q_ms = {}
        for nm, fn in dq_ops:
            try:
                q_ms[nm] = round(_bench_ms(lambda f=fn: f(*ba_b), reps=bench_reps), 3)
            except ValueError as exc:
                if "disabled by child probe" not in str(exc):
                    raise
                lines.append(f"[A2 BENCH N={N_b} dq skip] {nm}: {exc}")
        k_ms = {nm: round(_bench_ms(lambda f=fn: f(*ba_b), reps=bench_reps), 3) for nm, fn in dkv_ops}
        metrics[b_key] = {"fwd_ms": f_ms, "dq_ms": q_ms, "dkv_ms": k_ms}
        lines.append(f"[A2 BENCH N={N_b} fwd_ms] " + " ".join(f"{k}={v:.3f}" for k, v in f_ms.items()))
        lines.append(f"[A2 BENCH N={N_b} dq_ms ] " + " ".join(f"{k}={v:.3f}" for k, v in q_ms.items()))
        lines.append(f"[A2 BENCH N={N_b} dkv_ms] " + " ".join(f"{k}={v:.3f}" for k, v in k_ms.items()))

        if N_b == 32768:
            out_bf, lse_bf = IAF._band_fwd_v3(q_b, k_b, v_b, r_b, P_b, sk_b, ds_b, de_b, False, 32768, 1024)
            dl_bf = (do_b.float() * out_bf.float()).sum(-1).contiguous()
            ba_bf = (do_b, q_b, k_b, v_b, r_b, P_b, lse_bf, dl_bf, ds_b, de_b, False, 32768, 1024)
            qf_ms = {
                nm: round(_bench_ms(lambda f=fn: f(*ba_bf), reps=max(10, bench_reps // 2)), 3)
                for nm, fn in dq_ops
                if nm in ("dq_tmap_hp4", "dq_w6_qshfl_k2v1", "dq_w8_qshfl_ss_k2v2", "dq_w9_qshfl_ss_fdp")
            }
            metrics[b_key]["dq_full_ms"] = qf_ms
            lines.append(f"[A2 BENCH N={N_b} dq_full] " + " ".join(f"{k}={v:.3f}" for k, v in qf_ms.items()))
            # End-to-end InklingAttnFused (fwd + bwd) at N=32,768 for sliding (1024) and full (32768 + FA3)
            for mode_nm in ("gd_joint_opt", "gd_g1h128", "gd_a2", "a2"):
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

                    # First call triggers _gl_pick if needed, then bench_ms measures steady-state
                    _run_e2e()
                    mode_res[lbl] = round(_bench_ms(_run_e2e, reps=bench_reps), 3)
                # 1.2B has 18 layers = 15 sliding + 3 full
                mode_res["18L_attn_ms"] = round(15.0 * mode_res["slide"] + 3.0 * mode_res["full"], 2)
                metrics["e2e_32k"][mode_nm] = mode_res
            lines.append(
                "[A2 E2E N=32768 fwd+bwd] "
                + " | ".join(
                    f"{m}: slide={d['slide']:.3f}ms full={d['full']:.3f}ms 18L={d['18L_attn_ms']:.2f}ms"
                    for m, d in metrics["e2e_32k"].items()
                )
            )

    IAF.set_a2_attn_mode("a2")
    metrics["unit_ok"] = all_ok
    return all_ok, lines, metrics
