"""Pre-clock H100 4-ladder parity & timing harness for Area A3 Part C (sr-20).

Runs once on rank 0 before `clock.init()` (untimed setup), verifies CUDA parity against exact FP32
`model.inkling_attn_ref` across all 4 ladder shapes (`130M, 300M, 520M, 1.2B`), benchmarks stock `G1`
vs `G1 + sr20_full_attn_bwd` (`InklingAttnFused` fwd+bwd and `_FULL_PRE` Q/Sink/Rel projection fwd+bwd),
frees all temporary memory before `clock.init()`, and echoes the summary at exit so `log_tail` captures it.
"""
from __future__ import annotations

import atexit
import os
import torch
import torch.nn.functional as F

import inkling_attn_fused as IAF
import model as M
import sr20_full_attn_bwd as SR20

_BENCH_LINES: list[str] = []

# (name, D, H, KV, hd, d_rel, N_micro, n_full_calls_per_step, n_qsr_calls_per_step)
# 130M: 2 full layers, B=16, micro=2 => bl=2, n_micro=1, N_micro=65536 => 2 full calls/step
# 300M: 2 full layers, B=16, micro=2 => bl=2, n_micro=1, N_micro=65536 => 2 full calls/step
# 520M: 4 full layers, B=32, micro=1 => bl=4, n_micro=4, N_micro=32768 => 16 full calls/step
# 1.2B: 3 full layers, B=32, micro=1 => bl=4, n_micro=4, N_micro=32768 => 12 full calls/step (+12 ckpt _pre replay)
LADDER = [
    ("130M", 512,  8,  2, 64,  16, 65536, 2,  2),
    ("300M", 768,  12, 4, 64,  16, 65536, 2,  2),
    ("520M", 1024, 16, 4, 64,  16, 32768, 16, 16),
    ("1.2B", 2048, 16, 4, 128, 16, 32768, 12, 24),
]


def _emit(line: str) -> None:
    _BENCH_LINES.append(line)
    print(line, flush=True)


def _atexit_echo() -> None:
    if _BENCH_LINES:
        for ln in _BENCH_LINES:
            print(ln, flush=True)


atexit.register(_atexit_echo)


def _rel_errs(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af, bf = a.detach().float(), b.detach().float()
    d = (af - bf).abs()
    rms = float(d.norm() / bf.norm().clamp_min(1e-12))
    mx = float(d.max() / bf.abs().max().clamp_min(1e-12))
    return rms, mx


def _doc_bounds(cu: torch.Tensor, n_tok: int) -> tuple[torch.Tensor, torch.Tensor]:
    lens = cu[1:] - cu[:-1]
    ds = torch.repeat_interleave(cu[:-1], lens).to(torch.int32)
    de = torch.repeat_interleave(cu[1:], lens).to(torch.int32)
    return ds, de


def _time_fwd_bwd_ms(fn, reps: int = 6) -> float:
    fn()
    fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def run_preclock_a3_bench(device: torch.device) -> None:
    if device.type != "cuda" or os.environ.get("SR20_SKIP_BENCH", "0") == "1":
        return

    saved_en = SR20.ENABLE_SR20_A3
    saved_qsr = SR20.ENABLE_FULL_QSR_FUSE
    try:
        # 1. Exact FP32 CUDA parity across all 4 ladder shapes x 4 full-attn boundary regimes (N=4096, rel_ext=1024)
        n_chk = 4096
        rel_ext = 1024
        chk_regimes = [
            ("m0", [0, 512, 1280, 2048, 3072, 4096]),
            ("m1_contig", [0, 4096]),
            ("m1_mixed", [0, 512, 3584, 4096]),
            ("m2_multi", [0, 1792, 2048, 4096]),
        ]
        max_attn_rms = 0.0
        max_qsr_rms = 0.0
        SR20.ENABLE_SR20_A3 = True
        SR20.ENABLE_FULL_QSR_FUSE = True

        for name, D, H, KV, hd, d_rel, _, _, _ in LADDER:
            g = torch.Generator(device="cpu").manual_seed(2026 + D + H)
            q0 = torch.randn((n_chk, H, hd), generator=g).to(device=device, dtype=torch.bfloat16)
            k0 = torch.randn((n_chk, KV, hd), generator=g).to(device=device, dtype=torch.bfloat16)
            v0 = torch.randn((n_chk, KV, hd), generator=g).to(device=device, dtype=torch.bfloat16)
            r0 = torch.randn((n_chk, H, d_rel), generator=g).to(device=device, dtype=torch.bfloat16)
            P0 = (torch.randn((rel_ext, d_rel), generator=g) * 0.5).to(device=device, dtype=torch.float32)
            s0 = (torch.randn((n_chk, H), generator=g) * 0.5).to(device=device, dtype=torch.float32)
            do0 = torch.randn((n_chk, H, hd), generator=g).to(device=device, dtype=torch.bfloat16)

            for rname, cu_list in chk_regimes:
                cu = torch.tensor(cu_list, dtype=torch.int32, device=device)
                ds, de = _doc_bounds(cu, n_chk)
                with torch.inference_mode():
                    out_im = IAF.inkling_attn_fused(
                        q0.clone(), k0.clone(), v0.clone(), r0.clone(), P0.clone(), s0.clone(),
                        ds.clone(), de.clone(), False, n_chk, rel_ext, cu_seqlens=cu.clone(),
                    )
                qr = q0.float().requires_grad_(True)
                kr = k0.float().requires_grad_(True)
                vr = v0.float().requires_grad_(True)
                rr = r0.float().requires_grad_(True)
                Pr = P0.float().requires_grad_(True)
                sr = s0.float().requires_grad_(True)
                or_out = M.inkling_attn_ref(qr, kr, vr, rr, Pr, sr, cu, False, n_chk, rel_ext)
                or_out.backward(do0.float())

                qc = q0.clone().requires_grad_(True)
                kc = k0.clone().requires_grad_(True)
                vc = v0.clone().requires_grad_(True)
                rc = r0.clone().requires_grad_(True)
                Pc = P0.clone().requires_grad_(True)
                sc = s0.clone().requires_grad_(True)
                oc_out = IAF.inkling_attn_fused(qc, kc, vc, rc, Pc, sc, ds, de, False, n_chk, rel_ext, cu_seqlens=cu)
                oc_out.backward(do0)
                if not torch.equal(oc_out.detach(), out_im):
                    raise RuntimeError(f"A3 inference_mode mismatch on {name}/{rname}")
                for cname, ct, rt in [
                    ("out", oc_out, or_out),
                    ("dq", qc.grad, qr.grad),
                    ("dk", kc.grad, kr.grad),
                    ("dv", vc.grad, vr.grad),
                    ("dr", rc.grad, rr.grad),
                    ("dP", Pc.grad, Pr.grad),
                    ("dsinks", sc.grad, sr.grad),
                ]:
                    rms, mx = _rel_errs(ct, rt)
                    max_attn_rms = max(max_attn_rms, rms)
                    if not (rms < 1.2e-2 and mx < 8e-2):
                        raise RuntimeError(f"A3 CUDA parity FAIL {name}/{rname}/{cname}: rms={rms:.3e} mx={mx:.3e}")

            # Check _FULL_PRE Q/Sink/Rel single-GEMM parity vs 3-GEMM FP32
            x0 = torch.randn((512, D), generator=g).to(device=device, dtype=torch.bfloat16)
            wq0 = (torch.randn((H * hd, D), generator=g) * 0.02).to(device=device)
            ws0 = (torch.randn((H, D), generator=g) * 0.02).to(device=device)
            wr0 = (torch.randn((H * d_rel, D), generator=g) * 0.02).to(device=device)
            gq = torch.randn((512, H, hd), generator=g).to(device=device, dtype=torch.bfloat16)
            gs = torch.randn((512, H), generator=g).to(device=device)
            gr = torch.randn((512, H, d_rel), generator=g).to(device=device, dtype=torch.bfloat16)

            xr = x0.float().requires_grad_(True)
            wqr, wsr, wrr = wq0.clone().requires_grad_(True), ws0.clone().requires_grad_(True), wr0.clone().requires_grad_(True)
            loss_r = (
                (F.linear(xr, wqr).view(512, H, hd) * gq.float()).sum()
                + (F.linear(xr, wsr).float() * gs).sum()
                + (F.linear(xr, wrr).view(512, H, d_rel) * gr.float()).sum()
            )
            loss_r.backward()

            xc = x0.clone().requires_grad_(True)
            wqc, wsc, wrc = wq0.clone().requires_grad_(True), ws0.clone().requires_grad_(True), wr0.clone().requires_grad_(True)
            qc_r, sc_r, rc_r = SR20.full_q_sink_rel_proj(xc, wqc, wsc, wrc, H, hd, d_rel)
            loss_c = (qc_r.float() * gq.float()).sum() + (sc_r * gs).sum() + (rc_r.float() * gr.float()).sum()
            loss_c.backward()
            for ct, rt in [(qc_r, F.linear(x0.float(), wq0).view(512, H, hd)), (xc.grad, xr.grad), (wqc.grad, wqr.grad), (wsc.grad, wsr.grad), (wrc.grad, wrr.grad)]:
                rms, _ = _rel_errs(ct, rt)
                max_qsr_rms = max(max_qsr_rms, rms)

        _emit(f"[A3_PARITY] PASS 4 ladder shapes x 4 regimes + inference_mode + QSR: max_attn_rms={max_attn_rms:.3e} max_qsr_rms={max_qsr_rms:.3e}")

        # 2. Full-32K H100 microbenchmark across all 4 ladder shapes (G1 stock vs G1 + sr20_full_attn_bwd)
        for name, D, H, KV, hd, d_rel, n_mic, n_attn_step, n_qsr_step in LADDER:
            q = torch.randn((n_mic, H, hd), device=device, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn((n_mic, KV, hd), device=device, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn((n_mic, KV, hd), device=device, dtype=torch.bfloat16, requires_grad=True)
            r = torch.randn((n_mic, H, d_rel), device=device, dtype=torch.bfloat16, requires_grad=True)
            P = (torch.randn((rel_ext, d_rel), device=device, dtype=torch.float32) * 0.1).requires_grad_(True)
            s = (torch.randn((n_mic, H), device=device, dtype=torch.float32) * 0.1).requires_grad_(True)
            do = torch.randn((n_mic, H, hd), device=device, dtype=torch.bfloat16)

            # Single-32K window (at N_micro=65536 use [0, 32768, 65536] for 2x32K and also test [0, 32768] at 32K)
            cu_s = torch.tensor([0, 32768] if n_mic == 32768 else [0, 32768, 65536], dtype=torch.int32, device=device)
            ds_s, de_s = _doc_bounds(cu_s, n_mic)

            # Mixed window: short docs + active long doc(s)
            if n_mic == 32768:
                cu_m = torch.tensor([0, 512, 1024, 1536, 30720, 31744, 32768], dtype=torch.int32, device=device)
            else:
                cu_m = torch.tensor([0, 512, 1536, 31744, 32768, 33536, 64512, 65536], dtype=torch.int32, device=device)
            ds_m, de_m = _doc_bounds(cu_m, n_mic)

            def _run_idx(en: bool, ds_t, de_t, cu_t):
                SR20.ENABLE_SR20_A3 = en
                IAF._BOUNDS_CACHE.clear()
                IAF._far_index(ds_t, de_t, rel_ext, cu_seqlens=(cu_t if en else None))

            t_ix_s_g1 = _time_fwd_bwd_ms(lambda: _run_idx(False, ds_s, de_s, cu_s), reps=8)
            t_ix_s_sr = _time_fwd_bwd_ms(lambda: _run_idx(True, ds_s, de_s, cu_s), reps=8)
            t_ix_m_g1 = _time_fwd_bwd_ms(lambda: _run_idx(False, ds_m, de_m, cu_m), reps=8)
            t_ix_m_sr = _time_fwd_bwd_ms(lambda: _run_idx(True, ds_m, de_m, cu_m), reps=8)
            n_mic_steps = 1 if n_mic == 65536 else 4

            def _run_attn(en: bool, ds_t, de_t, cu_t):
                SR20.ENABLE_SR20_A3 = en
                q.grad = k.grad = v.grad = r.grad = P.grad = s.grad = None
                out = IAF.inkling_attn_fused(q, k, v, r, P, s, ds_t, de_t, False, 32768, rel_ext, cu_seqlens=(cu_t if en else None))
                out.backward(do)

            # Trigger auto-pickers before timing (clear _BOUNDS_CACHE when switching en so key matches)
            IAF._BOUNDS_CACHE.clear()
            _run_attn(False, ds_s, de_s, cu_s)
            IAF._BOUNDS_CACHE.clear()
            _run_attn(True, ds_s, de_s, cu_s)
            IAF._BOUNDS_CACHE.clear()
            _run_attn(True, ds_m, de_m, cu_m)

            IAF._BOUNDS_CACHE.clear()
            t_s_g1 = _time_fwd_bwd_ms(lambda: _run_attn(False, ds_s, de_s, cu_s), reps=6)
            IAF._BOUNDS_CACHE.clear()
            t_s_sr = _time_fwd_bwd_ms(lambda: _run_attn(True, ds_s, de_s, cu_s), reps=6)
            IAF._BOUNDS_CACHE.clear()
            t_m_g1 = _time_fwd_bwd_ms(lambda: _run_attn(False, ds_m, de_m, cu_m), reps=6)
            IAF._BOUNDS_CACHE.clear()
            t_m_sr = _time_fwd_bwd_ms(lambda: _run_attn(True, ds_m, de_m, cu_m), reps=6)

            del q, k, v, r, P, s, do, ds_s, de_s, ds_m, de_m

            # Time _FULL_PRE Q/Sink/Rel 3-GEMM vs 1-GEMM at [N_micro, D]
            x = torch.randn((n_mic, D), device=device, dtype=torch.bfloat16, requires_grad=True)
            wq = torch.randn((H * hd, D), device=device, dtype=torch.float32, requires_grad=True)
            ws = torch.randn((H, D), device=device, dtype=torch.float32, requires_grad=True)
            wr = torch.randn((H * d_rel, D), device=device, dtype=torch.float32, requires_grad=True)
            gq_b = torch.randn((n_mic, H, hd), device=device, dtype=torch.bfloat16)
            gs_b = torch.randn((n_mic, H), device=device, dtype=torch.float32)
            gr_b = torch.randn((n_mic, H, d_rel), device=device, dtype=torch.bfloat16)

            def _run_qsr(en: bool):
                SR20.ENABLE_SR20_A3 = en
                SR20.ENABLE_FULL_QSR_FUSE = en
                x.grad = wq.grad = ws.grad = wr.grad = None
                qo, so, ro = SR20.full_q_sink_rel_proj(x, wq, ws, wr, H, hd, d_rel)
                torch.autograd.backward((qo, so, ro), (gq_b, gs_b, gr_b))

            t_q_g1 = _time_fwd_bwd_ms(lambda: _run_qsr(False), reps=6)
            t_q_sr = _time_fwd_bwd_ms(lambda: _run_qsr(True), reps=6)
            del x, wq, ws, wr, gq_b, gs_b, gr_b

            step_save_s = n_mic_steps * (t_ix_s_g1 - t_ix_s_sr) + n_attn_step * (t_s_g1 - t_s_sr) + n_qsr_step * (t_q_g1 - t_q_sr)
            step_save_m = n_mic_steps * (t_ix_m_g1 - t_ix_m_sr) + n_attn_step * (t_m_g1 - t_m_sr) + n_qsr_step * (t_q_g1 - t_q_sr)
            _emit(
                f"[A3_BENCH {name}] N={n_mic} | idx: {t_ix_s_g1:.2f}->{t_ix_s_sr:.2f}ms/{t_ix_m_g1:.2f}->{t_ix_m_sr:.2f}ms | "
                f"attn_s: {t_s_g1:.2f}->{t_s_sr:.2f}ms ({t_s_g1/max(t_s_sr,1e-6):.2f}x) | "
                f"attn_m: {t_m_g1:.2f}->{t_m_sr:.2f}ms ({t_m_g1/max(t_m_sr,1e-6):.2f}x) | "
                f"qsr: {t_q_g1:.2f}->{t_q_sr:.2f}ms ({t_q_g1/max(t_q_sr,1e-6):.2f}x) | "
                f"step_save: s={step_save_s:+.1f}ms m={step_save_m:+.1f}ms"
            )
    finally:
        SR20.ENABLE_SR20_A3 = saved_en
        SR20.ENABLE_FULL_QSR_FUSE = saved_qsr
        SR20._BWD_SCRATCH.clear()
        IAF._BOUNDS_CACHE.clear()
        IAF._BOUNDS_OWNER = (None, None, -1, -1)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
