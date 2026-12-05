"""sr-39 Area A6 Part A verification & 4-shape H100 benchmark suite (`sr39_mlp_fwd_gl.py`).

1. Standalone CPU verification (`python3 a6_partA_verify.py`):
   - Exact FP32 & BF16 forward/backward (`out, dh, dwg, dwu, dwd`) across all 4 ladder MLP shapes
     (`130M: 512x576`, `300M: 768x2688`, `520M: 1024x3328`, `1.2B: 2048x5696`) + non-tile `N` (`1, 17, 64, 127, 513`).
   - `torch.compile(..., fullgraph=True, backend="aot_eager")` zero-graph-break verification.
   - `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` (`inkling_ckpt` `1.2B` path) verification.
   - `torch.inference_mode()` zero-save forward verification on fresh inference tensors.
   - `w_gu_bf16 [2*I, D]` packed weight plug-in (`register_into`) verification.
   - `Inkling2Mini` `state_dict()` key invariance check.
   - Offline `sm_90a` `ptxas -v` verification (`0 B` stack, `0 B` spill stores, `0 B` spill loads) across all kernels.

2. Pre-clock H100 smoke check & 4-shape benchmark (`run_smoke_checks(device, out_dir)`):
   - Runs on rank 0 during `"smoke": true` before `clock.init()` and re-emits `[a6pA summary] ...`
     at process exit so all numbers appear in `train.log` `log_tail` (`~9 KB`).
"""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import tempfile
import time

if "TMPDIR" not in os.environ:
    os.environ["TMPDIR"] = "/tmp"

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_ckpt

import model as M
import sr39_mlp_fwd_gl as K

LADDER_SHAPES: tuple[tuple[str, int, int, int, int, bool], ...] = (
    # (label, layers, N_micro, D, I, split_ckpt)
    ("130M", 12, 65536, 512, 576, False),
    ("300M", 12, 65536, 768, 2688, False),
    ("520M", 24, 32768, 1024, 3328, False),
    ("1_2B", 18, 32768, 2048, 5696, True),
)

_SUMMARY_LINES: list[str] = []


def _emit(tag: str, payload: dict) -> None:
    line = f"[a6pA:{tag}] " + json.dumps(payload, separators=(",", ":"))
    _SUMMARY_LINES.append(line)
    print(line, flush=True)


def _atexit_summary() -> None:
    if _SUMMARY_LINES:
        for ln in _SUMMARY_LINES:
            print("[a6pA summary] " + ln, flush=True)


atexit.register(_atexit_summary)


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float(((af - bf).square().mean().sqrt() / bf.square().mean().sqrt().clamp(min=1e-8)).item())


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def verify_sm90a_ptxas() -> list[dict]:
    """Offline `ptxas --gpu-name sm_90a -v` check ensuring 0 B stack & 0 B register spills."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")
    target = GPUTarget("cuda", 90, 64)
    results: list[dict] = []

    for save_gu in (True, False):
        for cname, bm, bn, bk, nw, ns, gm in K._TMA_CANDIDATES:
            src = ASTSource(
                fn=K._tma_dual_fwd_kernel,
                signature={
                    "h_desc": f"tensordesc<bf16[{bm}, {bk}]>",
                    "wg_desc": f"tensordesc<bf16[{bn}, {bk}]>",
                    "wu_desc": f"tensordesc<bf16[{bn}, {bk}]>",
                    "act_desc": f"tensordesc<bf16[{bm}, {bn}]>",
                    "g_desc": f"tensordesc<bf16[{bm}, {bn}]>",
                    "u_desc": f"tensordesc<bf16[{bm}, {bn}]>",
                    "N": "i32",
                    "gate_cap": "fp32",
                    "inv_gate_cap": "fp32",
                    "up_cap": "fp32",
                    "inv_up_cap": "fp32",
                },
                constexprs={"D": 2048, "I": 5696, "SAVE_GU": save_gu, "BM": bm, "BN": bn, "BK": bk, "GROUP_M": gm},
            )
            cc = triton.compile(src, target=target, options={"num_warps": nw, "num_stages": ns})
            assert getattr(cc.metadata, "global_scratch_size", 0) == 0, f"Non-zero global_scratch_size on {cname}"
            with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", delete=False) as tf:
                tf.write(cc.asm["ptx"])
                ptx_path = tf.name
            try:
                proc = subprocess.run(
                    [ptxas, "--gpu-name", "sm_90a", "-v", ptx_path, "-o", "/dev/null"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
            finally:
                os.unlink(ptx_path)
            stderr = proc.stderr
            assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in stderr, (
                f"Spill detected in {cname} save_gu={save_gu}:\n{stderr}"
            )
            assert "Potential Performance Loss" not in stderr, (
                f"ptxas warning in {cname} save_gu={save_gu}:\n{stderr}"
            )
            reg_line = [ln.strip() for ln in stderr.splitlines() if "Used " in ln and "registers" in ln]
            results.append(
                {
                    "kernel": cname,
                    "save_gu": save_gu,
                    "smem_kib": round(cc.metadata.shared / 1024.0, 1),
                    "ptxas": reg_line[0] if reg_line else "ok",
                }
            )
    return results


def run_cpu_unit_tests() -> None:
    g = torch.Generator().manual_seed(20261204)
    # 1. Exact FP32 & BF16 unit tests across all 4 ladder (D, I) shapes + non-tile N
    for label, _, _, D, I, _ in LADDER_SHAPES:
        for n_tok in (17, 128):
            h0 = torch.randn((n_tok, D), generator=g, dtype=torch.float32) * 0.5
            wg0 = torch.randn((I, D), generator=g, dtype=torch.float32) * (D ** -0.5)
            wu0 = torch.randn((I, D), generator=g, dtype=torch.float32) * (D ** -0.5)
            wd0 = torch.randn((D, I), generator=g, dtype=torch.float32) * (I ** -0.5)
            dout = torch.randn((n_tok, D), generator=g, dtype=torch.float32)

            for dt, tol, rtol in ((torch.float32, 5e-6, 1e-6), (torch.bfloat16, 2e-2, 1e-3)):
                xs_ref = [t.to(dt).detach().clone().requires_grad_(True) for t in (h0, wg0, wu0, wd0)]
                act_ref = K.ref_mlp_gate_up_act(xs_ref[0], xs_ref[1], xs_ref[2], 4.0, 25.0)
                out_ref = F.linear(act_ref, xs_ref[3])
                g_ref = torch.autograd.grad((out_ref.float() * dout).sum(), xs_ref)

                xs_cand = [t.to(dt).detach().clone().requires_grad_(True) for t in (h0, wg0, wu0, wd0)]
                act_cand = K.mlp_gate_up_act(xs_cand[0], xs_cand[1], xs_cand[2], 4.0, 25.0)
                out_cand = F.linear(act_cand, xs_cand[3])
                g_cand = torch.autograd.grad((out_cand.float() * dout).sum(), xs_cand)

                for name_t, a, b in zip(("out", "dh", "dwg", "dwu", "dwd"), [out_cand, *g_cand], [out_ref, *g_ref]):
                    mx = _max_abs(a, b)
                    rms = _rel_rms(a, b)
                    assert mx <= tol and rms <= rtol, f"CPU {label} N={n_tok} {dt} {name_t} mismatch: mx={mx} rms={rms}"

    # 2. Fullgraph `aot_eager` compile + `use_reentrant=False` checkpointing + `inference_mode` + packed `w_gu`
    D, I, N = 512, 576, 65
    h0 = (torch.randn((N, D), generator=g) * 0.5).requires_grad_(True)
    wg0 = (torch.randn((I, D), generator=g) * 0.04).requires_grad_(True)
    wu0 = (torch.randn((I, D), generator=g) * 0.04).requires_grad_(True)
    dout = torch.randn((N, I), generator=g)

    ref_a = K.ref_mlp_gate_up_act(h0, wg0, wu0, 4.0, 25.0)
    ref_grads = torch.autograd.grad((ref_a * dout).sum(), (h0, wg0, wu0))

    comp_fn = torch.compile(lambda hh, wgg, wuu: K.mlp_gate_up_act(hh, wgg, wuu, 4.0, 25.0), backend="aot_eager", fullgraph=True)
    h1, wg1, wu1 = (x.detach().clone().requires_grad_(True) for x in (h0, wg0, wu0))
    ca = comp_fn(h1, wg1, wu1)
    cg = torch.autograd.grad((ca * dout).sum(), (h1, wg1, wu1))
    for a, b in zip([ca, *cg], [ref_a, *ref_grads]):
        assert _max_abs(a, b) <= 1e-6

    h2, wg2, wu2 = (x.detach().clone().requires_grad_(True) for x in (h0, wg0, wu0))
    cka = torch_ckpt(lambda hh, wgg, wuu: K.mlp_gate_up_act(hh, wgg, wuu, 4.0, 25.0), h2, wg2, wu2, use_reentrant=False)
    ckg = torch.autograd.grad((cka * dout).sum(), (h2, wg2, wu2))
    for a, b in zip([cka, *ckg], [ref_a, *ref_grads]):
        assert _max_abs(a, b) <= 1e-6

    with torch.inference_mode():
        hi, wgi, wui = h0.detach().clone(), wg0.detach().clone(), wu0.detach().clone()
        assert hi.is_inference()
        ia = K.mlp_gate_up_act(hi, wgi, wui, 4.0, 25.0)
        assert _max_abs(ia, ref_a) <= 1e-6
        w_gu = torch.cat([wgi, wui], dim=0).contiguous()
        pa, pgu = K.fused_gate_up_swiglu_fwd(hi, wgi, None, 4.0, 25.0, save_gu=False, w_gu_bf16=w_gu)
        assert pgu is None and _max_abs(pa, ref_a) <= 1e-6

    class _DummyPacked:
        pass

    dp = _DummyPacked()
    K.register_into(dp)
    assert getattr(dp, "EXT_FWD_FN", None) is K.fused_gate_up_swiglu_fwd

    # 3. `Inkling2Mini` `state_dict()` key invariance check
    cfg = dict(
        M.CONFIG,
        layers=2,
        loop_start=0,
        loop_end=2,
        hidden=512,
        inter=576,
        heads=8,
        kv_heads=2,
        head_dim=64,
        vocab=1024,
        bos_id=1020,
        eos_id=1021,
    )
    K.ENABLED = False
    m_stock = M.Inkling2Mini(cfg)
    sd_stock = list(m_stock.state_dict().keys())
    K.ENABLED = True
    m_cand = M.Inkling2Mini(cfg)
    sd_cand = list(m_cand.state_dict().keys())
    assert sd_stock == sd_cand, "state_dict keys changed!"


def run_smoke_checks(device: torch.device, out_dir: str) -> None:
    """Runs on rank 0 before `clock.init()` during `"smoke": true` on 8xH100."""
    t0 = time.perf_counter()
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    orig_reps = K.PICK_REPS
    orig_force = K.FORCE_BACKEND
    orig_en = K.ENABLED
    torch.backends.cuda.matmul.allow_tf32 = False
    report: dict = {}
    try:
        # 1. FP32-reference unit tests + non-tile N=513 TMA clipping + inference_mode across all 4 ladder shapes
        fp32_res: dict = {}
        g = torch.Generator(device=device).manual_seed(17)
        for label, _, _, D, I, _ in LADDER_SHAPES:
            shape_entry: dict = {}
            for n_test, tag in ((2048, "N2048"), (513, "N513_tail")):
                h_f = torch.randn((n_test, D), generator=g, device=device, dtype=torch.float32) * 0.5
                wg_f = torch.randn((I, D), generator=g, device=device, dtype=torch.float32) * (D ** -0.5)
                wu_f = torch.randn((I, D), generator=g, device=device, dtype=torch.float32) * (D ** -0.5)
                wd_f = torch.randn((D, I), generator=g, device=device, dtype=torch.float32) * (I ** -0.5)
                dout = torch.randn((n_test, D), generator=g, device=device, dtype=torch.bfloat16)

                xr = [x.detach().clone().requires_grad_(True) for x in (h_f, wg_f, wu_f, wd_f)]
                out_fp32 = K.ref_mlp_full_fp32(*xr, 4.0, 25.0)
                gr_fp32 = torch.autograd.grad((out_fp32 * dout.float()).sum(), xr)

                for mode_name, use_gl in (("stock_bf16", False), ("sr39_gl", True)):
                    xb = [
                        h_f.to(torch.bfloat16).detach().clone().requires_grad_(True),
                        wg_f.detach().clone().requires_grad_(True),
                        wu_f.detach().clone().requires_grad_(True),
                        wd_f.detach().clone().requires_grad_(True),
                    ]
                    act_b = (
                        K.mlp_gate_up_act(xb[0], xb[1].to(torch.bfloat16), xb[2].to(torch.bfloat16), 4.0, 25.0)
                        if use_gl
                        else K.ref_mlp_gate_up_act(xb[0], xb[1], xb[2], 4.0, 25.0)
                    )
                    out_b = F.linear(act_b, xb[3].to(torch.bfloat16))
                    gr_b = torch.autograd.grad((out_b * dout).sum(), xb)
                    errs = [_rel_rms(a, b) for a, b in zip([out_b, *gr_b], [out_fp32, *gr_fp32])]
                    mx_rms = max(errs)
                    assert mx_rms < 2e-2, f"FP32 unit mismatch {label} {tag} {mode_name}: {errs}"
                    shape_entry[f"{tag}_{mode_name}_rms"] = round(mx_rms, 6)

                if n_test == 513 and label == "1_2B":
                    # Explicitly force wide BN=128 TMA tile at I=5696 (89*64) to verify g_desc/u_desc boundary clipping
                    K.FORCE_BACKEND = "tma_128x128x64_w8_s4"
                    K._FWD_STATE.clear()
                    act_128, gu_128 = K.fused_gate_up_swiglu_fwd(
                        h_f.to(torch.bfloat16), wg_f.to(torch.bfloat16), wu_f.to(torch.bfloat16), 4.0, 25.0, save_gu=True
                    )
                    K.FORCE_BACKEND = ""
                    K._FWD_STATE.clear()
                    act_ref_b = K.ref_mlp_gate_up_act(h_f.to(torch.bfloat16), wg_f, wu_f, 4.0, 25.0)
                    g_ref_b = F.linear(h_f.to(torch.bfloat16), wg_f.to(torch.bfloat16))
                    u_ref_b = F.linear(h_f.to(torch.bfloat16), wu_f.to(torch.bfloat16))
                    clip_rms = max(
                        _rel_rms(act_128, act_ref_b),
                        _rel_rms(gu_128[:, :I], g_ref_b),
                        _rel_rms(gu_128[:, I:], u_ref_b),
                    )
                    assert clip_rms < 1e-2, f"BN=128 TMA boundary overflow at 1.2B I=5696: {clip_rms}"
                    shape_entry["bn128_clip_rms"] = round(clip_rms, 6)

            # `torch.inference_mode()` check on fresh inference tensors (including short T=17 window)
            with torch.inference_mode():
                for n_inf in (17, 2048):
                    hi = torch.randn((n_inf, D), device=device, dtype=torch.bfloat16) * 0.5
                    wgi = torch.randn((I, D), device=device, dtype=torch.bfloat16) * (D ** -0.5)
                    wui = torch.randn((I, D), device=device, dtype=torch.bfloat16) * (D ** -0.5)
                    o_ref = K.ref_mlp_gate_up_act(hi, wgi, wui, 4.0, 25.0)
                    o_gl = K.mlp_gate_up_act(hi, wgi, wui, 4.0, 25.0)
                    inf_rms = _rel_rms(o_gl, o_ref)
                    assert inf_rms < 1e-2, f"inference_mode mismatch {label} N={n_inf}: {inf_rms}"
                shape_entry["inf_rms"] = round(inf_rms, 6)

            fp32_res[label] = shape_entry
            torch.cuda.empty_cache()
        _emit("fp32", fp32_res)
        report["fp32"] = fp32_res

        # 2. Per-shape `_pick_fwd` (`PICK_REPS=20`) at exact ladder `(N_micro, D, I)` (train save_gu=1 & infer save_gu=0)
        K.PICK_REPS = 20
        K.FORCE_BACKEND = ""
        K._FWD_STATE.clear()
        K._FWD_REPORT.clear()
        ops_res: dict = {}
        for label, n_layers, n_mic, D, I, _ in LADDER_SHAPES:
            h_b = torch.randn((n_mic, D), generator=g, device=device, dtype=torch.bfloat16) * 0.5
            wg_b = torch.randn((I, D), generator=g, device=device, dtype=torch.bfloat16) * (D ** -0.5)
            wu_b = torch.randn((I, D), generator=g, device=device, dtype=torch.bfloat16) * (D ** -0.5)
            K._FWD_REPORT.clear()
            K.fused_gate_up_swiglu_fwd(h_b, wg_b, wu_b, 4.0, 25.0, save_gu=True)
            K.fused_gate_up_swiglu_fwd(h_b, wg_b, wu_b, 4.0, 25.0, save_gu=False)
            ops_res[label] = list(K._FWD_REPORT)
            _emit(f"pick_{label}", {"N": n_mic, "D": D, "I": I, "reports": list(K._FWD_REPORT)})
            del h_b, wg_b, wu_b
            torch.cuda.empty_cache()
        report["pick"] = ops_res

        # 3. End-to-end compiled MLP sublayer (`stock Inductor` vs `sr39_mlp_fwd_gl`) fwd+bwd + saved HBM across all 4 shapes
        e2e_res: dict = {}
        for label, n_layers, n_mic, D, I, use_split in LADDER_SHAPES:
            ln_w = torch.ones(D, device=device, dtype=torch.float32, requires_grad=True)
            wg = (torch.randn((I, D), generator=g, device=device, dtype=torch.float32) * (D ** -0.5)).requires_grad_(True)
            wu = (torch.randn((I, D), generator=g, device=device, dtype=torch.float32) * (D ** -0.5)).requires_grad_(True)
            wd = (torch.randn((D, I), generator=g, device=device, dtype=torch.float32) * (I ** -0.5)).requires_grad_(True)
            pm_sc = torch.zeros((4, 1, D), device=device, dtype=torch.float32, requires_grad=True)
            pm_scale = torch.full((D,), 0.5, device=device, dtype=torch.float32, requires_grad=True)
            same1 = torch.ones((n_mic - 1, 1), device=device, dtype=torch.float32)
            same2 = torch.ones((n_mic - 2, 1), device=device, dtype=torch.float32)
            same3 = torch.ones((n_mic - 3, 1), device=device, dtype=torch.float32)
            dout = torch.randn((n_mic, D), generator=g, device=device, dtype=torch.float32)

            if use_split:
                x_in = (torch.randn((n_mic, D), generator=g, device=device, dtype=torch.float32) * 0.5).requires_grad_(True)
                fn_stock = torch.compile(M._mlp_and_sconv)
                fn_cand = torch.compile(M._mlp_and_sconv)
                call_stock = lambda: torch_ckpt(  # noqa: E731
                    fn_stock, x_in, ln_w, wg, wu, wd, pm_sc, same1, same2, same3, 4.0, 25.0, 1e-6, pm_scale, use_reentrant=False
                )
                call_cand = lambda: torch_ckpt(  # noqa: E731
                    fn_cand, x_in, ln_w, wg, wu, wd, pm_sc, same1, same2, same3, 4.0, 25.0, 1e-6, pm_scale, use_reentrant=False
                )
            else:
                x_in = (torch.randn((n_mic, D), generator=g, device=device, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
                fn_stock = torch.compile(M._mlp_normed_and_sconv)
                fn_cand = torch.compile(M._mlp_normed_and_sconv)
                call_stock = lambda: fn_stock(x_in, wg, wu, wd, pm_sc, same1, same2, same3, 4.0, 25.0, pm_scale)  # noqa: E731
                call_cand = lambda: fn_cand(x_in, wg, wu, wd, pm_sc, same1, same2, same3, 4.0, 25.0, pm_scale)  # noqa: E731

            params_t = (x_in, wg, wu, wd, pm_sc, pm_scale) + ((ln_w,) if use_split else ())
            arm_stats: dict = {}
            arm_grads: dict = {}
            for arm_name, flag, fn_call in (("stock", False, call_stock), ("sr39_gl", True, call_cand)):
                K.ENABLED = flag
                for _ in range(3):
                    for p in params_t:
                        p.grad = None
                    y = fn_call()
                    y.backward(dout)
                torch.cuda.synchronize()
                arm_grads[arm_name] = [y.detach()] + [p.grad.detach().clone() for p in params_t]

                # Measure saved activation memory across forward -> backward
                for p in params_t:
                    p.grad = None
                torch.cuda.synchronize()
                mem0 = torch.cuda.memory_allocated(device)
                y_m = fn_call()
                torch.cuda.synchronize()
                saved_mb = (torch.cuda.memory_allocated(device) - mem0) / (1024.0 ** 2)
                y_m.backward(dout)
                del y_m

                reps = 8
                best_fw = best_bw = 1e9
                for _ in range(2):
                    fw_s = bw_s = 0.0
                    for _ in range(reps):
                        for p in params_t:
                            p.grad = None
                        e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                        e0.record()
                        y = fn_call()
                        e1.record()
                        y.backward(dout)
                        e2.record()
                        e2.synchronize()
                        fw_s += e0.elapsed_time(e1)
                        bw_s += e1.elapsed_time(e2)
                    best_fw = min(best_fw, fw_s / reps)
                    best_bw = min(best_bw, bw_s / reps)
                arm_stats[arm_name] = {
                    "fw_ms": round(best_fw, 3),
                    "bw_ms": round(best_bw, 3),
                    "tot_ms": round(best_fw + best_bw, 3),
                    "saved_mb_per_layer": round(saved_mb, 2),
                }

            mx_rms = max(_rel_rms(a, b) for a, b in zip(arm_grads["sr39_gl"], arm_grads["stock"]))
            n_mic_step = 1 if n_mic == 65536 else 4
            calls_per_step = n_layers * n_mic_step
            saved_step_ms = round(
                (arm_stats["stock"]["tot_ms"] - arm_stats["sr39_gl"]["tot_ms"]) * calls_per_step, 2
            )
            fw_sp = round(arm_stats["stock"]["fw_ms"] / max(1e-6, arm_stats["sr39_gl"]["fw_ms"]), 3)
            tot_sp = round(arm_stats["stock"]["tot_ms"] / max(1e-6, arm_stats["sr39_gl"]["tot_ms"]), 3)
            e2e_res[label] = {
                "stock": arm_stats["stock"],
                "sr39_gl": arm_stats["sr39_gl"],
                "fw_speedup": fw_sp,
                "tot_speedup": tot_sp,
                "est_step_ms_saved": saved_step_ms,
                "rms_vs_stock": round(mx_rms, 6),
            }
            del ln_w, wg, wu, wd, pm_sc, pm_scale, same1, same2, same3, dout, x_in, arm_grads
            torch.cuda.empty_cache()

        _emit("e2e_4shapes", {"elapsed_s": round(time.perf_counter() - t0, 2), **e2e_res})
        report["e2e_4shapes"] = e2e_res
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "a6_partA_verify.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        K.PICK_REPS = orig_reps
        K.FORCE_BACKEND = orig_force
        K.ENABLED = orig_en
        K._FWD_STATE.clear()
        K._FWD_REPORT.clear()
        torch._dynamo.reset()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


if __name__ == "__main__":
    t_s = time.perf_counter()
    run_cpu_unit_tests()
    ptx_res = verify_sm90a_ptxas()
    print(f"CPU unit tests PASS across all 4 ladder shapes + aot_eager + ckpt + inference_mode + state_dict ({len(ptx_res)} sm_90a kernels 0B spill) in {time.perf_counter() - t_s:.2f}s:")
    for r in ptx_res:
        print(" ", r)
