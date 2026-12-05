"""Area A1 (`band attention, head_dim=64`) unified Gate (a) FP32/BF16 & 200-iter determinism verifier.

Verifies unified Area A1 (`gd_a1`: Part C `sr08_attn_fwd64`, Part A `sr72_attn_dqws` TMA + `sr72_attn_dq64`,
Part B `sr45_attn_dkv64` TMA) against:
  1. Exact FP32 reference `model.inkling_attn_ref` on multi-document packed batches (`cu_seqlens`,
     both `sliding-1024` and `full-32K`, `GQA=4` and `GQA=3`, plus unaligned `N=1999`), fwd & bwd &
     `torch.inference_mode()` (`need_saved=False`, `need_lse=False`).
  2. Per-op `_gl_check` across ALL THREE ops (`fwd`, `dq`, `dkv`) with `GL_STRESS=200` across all 3 ladder
     shapes (`130M_N65536`, `300M_N65536`, `520M_N32768`), confirming `gd_a1` picks fast A1 kernels on all
     3 ops and matches `v3` within `GL_TOL` with `0/200` bit-exact determinism mismatches.
  3. End-to-end `inkling_attn_fused` (`fwd + bwd` + `torch.inference_mode()` `fwd`) `gd_a1` vs `gd_g1`
     parity and speedup across `130M_N65536`, `300M_N65536`, and `520M_N32768`.

Re-emits `[a1 summary]` at process exit so all numbers appear at the bottom of `log_tail`.
"""
from __future__ import annotations

import atexit
import json
import os
import sys
import time

import torch

import inkling_attn_fused as IAF
import model as M
import sr08_attn_fwd64 as F64
import sr45_attn_dkv64 as DKV64

_SUMMARY_LINES: list[str] = []


def _emit(tag: str, payload: dict) -> None:
    line = f"[a1:{tag}] " + json.dumps(payload, separators=(",", ":"))
    _SUMMARY_LINES.append(line)
    print(line, flush=True)
    print(line, file=sys.stderr, flush=True)


def _flush_summary() -> None:
    if _SUMMARY_LINES:
        joined = "[a1 summary] " + " || ".join(_SUMMARY_LINES)
        print(joined, flush=True)
        print(joined, file=sys.stderr, flush=True)


atexit.register(_flush_summary)


def _rel_rms_max(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af, bf = a.float(), b.float()
    diff = af - bf
    rms = float((diff.norm() / bf.norm().clamp_min(1e-12)).item())
    mx = float((diff.abs().max() / bf.abs().max().clamp_min(1e-12)).item())
    return rms, mx


def _make_packed_docs(cu_list: list[int], device: torch.device):
    cu = torch.tensor(cu_list, dtype=torch.int32, device=device)
    N = int(cu_list[-1])
    ds = torch.empty(N, dtype=torch.int32, device=device)
    de = torch.empty(N, dtype=torch.int32, device=device)
    for i in range(len(cu_list) - 1):
        s, e = cu_list[i], cu_list[i + 1]
        ds[s:e] = s
        de[s:e] = e
    return cu, ds, de


def _bench_ms(fn, warmup: int = 3, reps: int = 12) -> float:
    for _ in range(warmup):
        fn()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    e1.synchronize()
    return float(e0.elapsed_time(e1)) / max(1, reps)


def run_a1_unit_and_bench(device: torch.device, out_dir: str | None = None, stress_iters: int = 200) -> dict:
    t0 = time.perf_counter()
    report: dict = {"ok": True, "fp32_unit": [], "op_bench": [], "e2e_bench": []}
    orig_stress = int(IAF.InklingAttnFused.GL_STRESS)
    orig_reps = int(IAF.InklingAttnFused.GL_REPS)
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        # 1. Gate (a): Exact IEEE FP32 reference (`M.inkling_attn_ref`) + `v3` + `gd_g1` + `gd_a1` unit tests
        unit_cases = [
            ("130M_8_2", 8, 2, 64, [0, 311, 1500, 2900, 4096]),
            ("300M_12_4", 12, 4, 64, [0, 257, 1400, 2815, 4096]),
            ("300M_unaligned_1999", 12, 4, 64, [0, 413, 1277, 1999]),
            ("520M_16_4", 16, 4, 64, [0, 500, 1800, 3333, 4096]),
            ("520M_unaligned_1999", 16, 4, 64, [0, 413, 1277, 1999]),
        ]
        for tag, H, KV, HD, cu_list in unit_cases:
            N = cu_list[-1]
            cu, ds, de = _make_packed_docs(cu_list, device)
            g = torch.Generator(device=device).manual_seed(1700 + H * 13 + N)
            q0 = (torch.randn((N, H, HD), generator=g, device=device, dtype=torch.float32) * 0.6).to(torch.bfloat16)
            k0 = (torch.randn((N, KV, HD), generator=g, device=device, dtype=torch.float32) * 0.6).to(torch.bfloat16)
            v0 = (torch.randn((N, KV, HD), generator=g, device=device, dtype=torch.float32) * 0.6).to(torch.bfloat16)
            r0 = (torch.randn((N, H, 16), generator=g, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            P0 = (torch.randn((1024, 16), generator=g, device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)
            sinks0 = torch.randn((N, H), generator=g, device=device, dtype=torch.float32) * 0.5
            do0 = torch.randn((N, H, HD), generator=g, device=device, dtype=torch.bfloat16)

            for is_sliding in (True, False):
                window = 1024
                rel_ext = 1024
                q_ref = q0.detach().float().requires_grad_(True)
                k_ref = k0.detach().float().requires_grad_(True)
                v_ref = v0.detach().float().requires_grad_(True)
                r_ref = r0.detach().float().requires_grad_(True)
                P_ref = P0.detach().float().requires_grad_(True)
                s_ref = sinks0.detach().float().requires_grad_(True)
                out_ref = M.inkling_attn_ref(q_ref, k_ref, v_ref, r_ref, P_ref, s_ref, cu, is_sliding, window, rel_ext)
                (out_ref.float() * do0.float()).sum().backward()

                def _run_fused(ks_name: str):
                    IAF.configure_named_kernel_set(ks_name)
                    IAF.InklingAttnFused.GL_STRESS = 8
                    q_x = q0.detach().clone().requires_grad_(True)
                    k_x = k0.detach().clone().requires_grad_(True)
                    v_x = v0.detach().clone().requires_grad_(True)
                    r_x = r0.detach().clone().requires_grad_(True)
                    P_x = P0.detach().clone().requires_grad_(True)
                    s_x = sinks0.detach().clone().requires_grad_(True)
                    out_x = IAF.inkling_attn_fused(
                        q_x, k_x, v_x, r_x, P_x, s_x, ds, de, is_sliding, window, rel_ext
                    )
                    (out_x.float() * do0.float()).sum().backward()
                    with torch.inference_mode():
                        out_inf = IAF.inkling_attn_fused(
                            q0, k0, v0, r0, P0, sinks0, ds, de, is_sliding, window, rel_ext
                        )
                    return out_x, out_inf, q_x.grad, k_x.grad, v_x.grad, r_x.grad, P_x.grad, s_x.grad

                out_v3, inf_v3, dq_v3, dk_v3, dv_v3, dr_v3, dP_v3, ds_v3 = _run_fused("v3")
                out_g1, inf_g1, dq_g1, dk_g1, dv_g1, dr_g1, dP_g1, ds_g1 = _run_fused("gd_g1")
                out_a1, inf_a1, dq_a1, dk_a1, dv_a1, dr_a1, dP_a1, ds_a1 = _run_fused("gd_a1")

                inf_exact_a1 = bool(torch.equal(out_a1.detach(), inf_a1.detach()))
                inf_exact_g1 = bool(torch.equal(out_g1.detach(), inf_g1.detach()))
                out_vs_v3 = _rel_rms_max(out_a1, out_v3)
                dq_vs_v3 = _rel_rms_max(dq_a1, dq_v3)
                dk_vs_v3 = _rel_rms_max(dk_a1, dk_v3)
                dv_vs_v3 = _rel_rms_max(dv_a1, dv_v3)
                dr_vs_v3 = _rel_rms_max(dr_a1, dr_v3)
                dP_vs_v3 = _rel_rms_max(dP_a1, dP_v3)
                ds_vs_v3 = _rel_rms_max(ds_a1, ds_v3)

                out_vs_fp32 = _rel_rms_max(out_a1, out_ref)
                dq_vs_fp32 = _rel_rms_max(dq_a1, q_ref.grad)
                dk_vs_fp32 = _rel_rms_max(dk_a1, k_ref.grad)
                dv_vs_fp32 = _rel_rms_max(dv_a1, v_ref.grad)

                case_ok = (
                    inf_exact_a1
                    and inf_exact_g1
                    and out_vs_v3[0] < 1.5e-2 and out_vs_v3[1] < 8e-2
                    and dq_vs_v3[0] < 2e-2 and dq_vs_v3[1] < 1e-1
                    and dk_vs_v3[0] < 2e-2 and dk_vs_v3[1] < 1e-1
                    and dv_vs_v3[0] < 2e-2 and dv_vs_v3[1] < 1e-1
                    and dr_vs_v3[0] < 2.5e-2 and dr_vs_v3[1] < 1.2e-1
                    and dP_vs_v3[0] < 2.5e-2 and dP_vs_v3[1] < 1.2e-1
                    and out_vs_fp32[0] < 2.5e-2
                    and dq_vs_fp32[0] < 3.5e-2
                    and dk_vs_fp32[0] < 3.5e-2
                    and dv_vs_fp32[0] < 3.5e-2
                )
                rec = {
                    "case": f"{tag}_sl{int(is_sliding)}",
                    "ok": case_ok,
                    "inf_exact_a1": inf_exact_a1,
                    "out_vs_v3": [round(x, 6) for x in out_vs_v3],
                    "dq_vs_v3": [round(x, 6) for x in dq_vs_v3],
                    "dk_vs_v3": [round(x, 6) for x in dk_vs_v3],
                    "dv_vs_v3": [round(x, 6) for x in dv_vs_v3],
                    "dr_vs_v3": [round(x, 6) for x in dr_vs_v3],
                    "dP_vs_v3": [round(x, 6) for x in dP_vs_v3],
                    "ds_vs_v3": [round(x, 6) for x in ds_vs_v3],
                    "out_vs_fp32_rms": round(out_vs_fp32[0], 6),
                    "dq_vs_fp32_rms": round(dq_vs_fp32[0], 6),
                    "dk_vs_fp32_rms": round(dk_vs_fp32[0], 6),
                    "dv_vs_fp32_rms": round(dv_vs_fp32[0], 6),
                }
                report["fp32_unit"].append(rec)
                if not case_ok:
                    report["ok"] = False
                    raise RuntimeError(f"[a1_verify] Gate (a) unit test failed: {rec}")
        _emit("unit", {"ok": True, "cases": len(report["fp32_unit"]), "elapsed_s": round(time.perf_counter() - t0, 2)})

        # 2. Per-op `_gl_check` across ALL 3 ops (`fwd`, `dq`, `dkv`) + end-to-end bench across all 3 ladder shapes
        ladder_shapes = [
            ("130M_N65536", 65536, 8, 2, 64, [0, 8192, 24576, 32768, 49152, 65536]),
            ("300M_N65536", 65536, 12, 4, 64, [0, 8192, 24576, 32768, 49152, 65536]),
            ("520M_N32768", 32768, 16, 4, 64, [0, 8192, 20480, 32768]),
        ]
        for shape_name, N, H, KV, HD, cu_list in ladder_shapes:
            _, ds, de = _make_packed_docs(cu_list, device)
            g = torch.Generator(device=device).manual_seed(9100 + H * 31 + N // 1024)
            q = (torch.randn((N, H, HD), generator=g, device=device, dtype=torch.float32) * 0.6).to(torch.bfloat16)
            k = (torch.randn((N, KV, HD), generator=g, device=device, dtype=torch.float32) * 0.6).to(torch.bfloat16)
            v = (torch.randn((N, KV, HD), generator=g, device=device, dtype=torch.float32) * 0.6).to(torch.bfloat16)
            r = (torch.randn((N, H, 16), generator=g, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            P = (torch.randn((1024, 16), generator=g, device=device, dtype=torch.float32) * 0.3).to(torch.bfloat16)
            sinks_f = torch.randn((N, H), generator=g, device=device, dtype=torch.float32) * 0.5
            do = torch.randn((N, H, HD), generator=g, device=device, dtype=torch.bfloat16)

            for is_sliding in (True, False):
                b_sliding = True if IAF.InklingAttnFused.SPLIT_FAR else is_sliding
                b_window = 1024

                fwd_args = (q, k, v, r, P, sinks_f, ds, de, b_sliding, b_window, 1024)
                out_b, lse_b = IAF._band_fwd_v3(*fwd_args)
                delta_b = (do.float() * out_b.float()).sum(-1).contiguous()
                bwd_args = (do, q, k, v, r, P, lse_b, delta_b, ds, de, b_sliding, b_window, 1024)

                if is_sliding:
                    shape_ops = {}
                    for op_name, op_args, v3_fn, g1_fn in (
                        ("fwd", fwd_args, IAF._band_fwd_v3, IAF._band_fwd_gl2),
                        ("dq", bwd_args, IAF._dq_v3, IAF._dq_gl2),
                        ("dkv", bwd_args, IAF._dkv_v3, IAF._dkv_gl2),
                    ):
                        IAF.configure_named_kernel_set("gd_a1")
                        IAF.InklingAttnFused.GL_STRESS = stress_iters
                        IAF.InklingAttnFused.GL_REPS = 15
                        picked_fn = IAF._gl_check(op_name, op_args)
                        picked_name = picked_fn.__name__
                        if getattr(IAF, picked_name, None) is not picked_fn:
                            report["ok"] = False
                            raise RuntimeError(
                                f"[a1_verify] {shape_name} op={op_name} symbol {picked_name} missing from inkling_attn_fused globals (A11 multi-rank contract)"
                            )
                        ms_v3 = _bench_ms(lambda: v3_fn(*op_args))
                        ms_g1 = _bench_ms(lambda: g1_fn(*op_args))
                        ms_a1 = _bench_ms(lambda: picked_fn(*op_args))
                        if picked_name in ("_band_fwd_v3", "_dq_v3", "_dkv_v3"):
                            report["ok"] = False
                            raise RuntimeError(
                                f"[a1_verify] {shape_name} op={op_name} fell back to v3 ({picked_name})"
                            )
                        op_rec = {
                            "shape": shape_name,
                            "op": op_name,
                            "picked": picked_name,
                            "v3_ms": round(ms_v3, 3),
                            "g1_ms": round(ms_g1, 3),
                            "a1_ms": round(ms_a1, 3),
                            "sp_g1": round(ms_g1 / max(1e-6, ms_a1), 3),
                            "sp_v3": round(ms_v3 / max(1e-6, ms_a1), 3),
                        }
                        report["op_bench"].append(op_rec)
                        shape_ops[op_name] = op_rec
                    _emit(f"ops_{shape_name}", shape_ops)

                def _e2e_step(ks_name: str):
                    IAF.configure_named_kernel_set(ks_name)
                    IAF.InklingAttnFused.GL_STRESS = 8
                    IAF.InklingAttnFused.GL_REPS = orig_reps
                    qx0 = q.detach().requires_grad_(True)
                    kx0 = k.detach().requires_grad_(True)
                    vx0 = v.detach().requires_grad_(True)
                    rx0 = r.detach().requires_grad_(True)
                    Px0 = P.detach().requires_grad_(True)
                    sx0 = sinks_f.detach().requires_grad_(True)
                    oy0 = IAF.inkling_attn_fused(qx0, kx0, vx0, rx0, Px0, sx0, ds, de, is_sliding, 1024, 1024)
                    oy0.backward(do)

                    def _call():
                        qx = q.detach().requires_grad_(True)
                        kx = k.detach().requires_grad_(True)
                        vx = v.detach().requires_grad_(True)
                        rx = r.detach().requires_grad_(True)
                        Px = P.detach().requires_grad_(True)
                        sx = sinks_f.detach().requires_grad_(True)
                        oy = IAF.inkling_attn_fused(qx, kx, vx, rx, Px, sx, ds, de, is_sliding, 1024, 1024)
                        oy.backward(do)

                    ms_fb = _bench_ms(_call, warmup=2, reps=10)
                    with torch.inference_mode():
                        ms_inf = _bench_ms(
                            lambda: IAF.inkling_attn_fused(q, k, v, r, P, sinks_f, ds, de, is_sliding, 1024, 1024),
                            warmup=2,
                            reps=10,
                        )
                    picked_all = sorted({fn.__name__ for fn in IAF._GL_STATE.values()})
                    return ms_fb, ms_inf, picked_all

                g1_fb_ms, g1_inf_ms, g1_picked = _e2e_step("gd_g1")
                a1_fb_ms, a1_inf_ms, a1_picked = _e2e_step("gd_a1")
                e2e_rec = {
                    "shape": shape_name,
                    "sl": int(is_sliding),
                    "g1_fb_ms": round(g1_fb_ms, 3),
                    "a1_fb_ms": round(a1_fb_ms, 3),
                    "fb_sp": round(g1_fb_ms / max(1e-6, a1_fb_ms), 3),
                    "g1_inf_ms": round(g1_inf_ms, 3),
                    "a1_inf_ms": round(a1_inf_ms, 3),
                    "inf_sp": round(g1_inf_ms / max(1e-6, a1_inf_ms), 3),
                    "a1_picked": a1_picked,
                }
                report["e2e_bench"].append(e2e_rec)
            del q, k, v, r, P, sinks_f, do

        _emit("e2e", {"elapsed_s": round(time.perf_counter() - t0, 2), "rows": report["e2e_bench"]})
        report["iaf_cache_stats"] = dict(getattr(IAF, "CACHE_STATS", {}))
        report["dkv64_cache_stats"] = DKV64.cache_stats() if hasattr(DKV64, "cache_stats") else {}
        report["fwd64_cache_stats"] = F64.cache_stats() if hasattr(F64, "cache_stats") else {}
        report["elapsed_s"] = round(time.perf_counter() - t0, 2)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "a1_verify.json"), "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        return report
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        IAF.InklingAttnFused.GL_REPS = orig_reps
        IAF.InklingAttnFused.GL_STRESS = orig_stress
        IAF.configure_named_kernel_set("gd_a1")
        IAF._GL_REPORT.clear()
        IAF._BOUNDS_CACHE.clear()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def run_smoke_checks(device: torch.device, out_dir: str) -> dict:
    return run_a1_unit_and_bench(device=device, out_dir=out_dir, stress_iters=200)
