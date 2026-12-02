"""Equivalence suite for `inkling_static_sconv` (both `same1..3` `patch(M)` and `doc_start` `static_sconv_triton`).

Checks both `TRITON_INTERPRET=1` (executing the `@triton.jit` kernels) and the CPU custom_op path against
the verbatim `/opt/start/arch/inkling_2_mini/model.py::static_sconv` reference, plus compiled owner stages
(`_sliding_attn_pre`, `_attn_out_and_sconv`, `_mlp_and_sconv`) under `torch.compile`.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_static_sconv as S  # noqa: E402


def load_owner(model_dir: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, os.path.join(model_dir, "model.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.double(), b.double()
    return ((a64 - b64).norm() / b64.norm().clamp_min(1e-30)).item()


def make_cu_seqlens(N: int, device: str, g: torch.Generator, pattern: str) -> torch.Tensor:
    if pattern == "single":
        return torch.tensor([0, N], dtype=torch.int32, device=device)
    if pattern == "unit":
        return torch.arange(0, N + 1, dtype=torch.int32, device=device)
    if pattern == "short_mix":
        pts = [0]
        cur = 0
        lens = [1, 2, 3, 1, 4, 2, 7, 1, 3, 11]
        i = 0
        while cur < N:
            step = min(lens[i % len(lens)], N - cur)
            cur += step
            pts.append(cur)
            i += 1
        return torch.tensor(pts, dtype=torch.int32, device=device)
    # random ~8% boundary rate
    flags = torch.rand(max(0, N - 1), generator=g) < 0.08
    internal = (flags.nonzero(as_tuple=False).flatten() + 1).to(torch.int32)
    return torch.cat([
        torch.zeros(1, dtype=torch.int32),
        internal,
        torch.tensor([N], dtype=torch.int32),
    ]).to(device)


def run_op_case(M, N: int, C: int, x_dt: torch.dtype, w_dt: torch.dtype, pattern: str, noncontig: bool, device: str, g: torch.Generator):
    cu = make_cu_seqlens(N, device, g, pattern)
    doc_start, _, _, s1, s2, s3 = M.build_doc_meta(cu, N, 2048, 0.1)

    if noncontig:
        x_base = torch.randn(N, C + 13, generator=g).to(device, x_dt)
        g_base = torch.randn(N, C + 7, generator=g).to(device, x_dt)
        x0 = x_base[:, 5:5 + C]
        gy = g_base[:, 3:3 + C]
    else:
        x0 = torch.randn(N, C, generator=g).to(device, x_dt)
        gy = torch.randn(N, C, generator=g).to(device, x_dt)
    w0 = (torch.randn(4, 1, C, generator=g) * 0.3).to(device, w_dt)

    # Reference
    xr = x0.detach().clone().requires_grad_(True)
    wr = w0.detach().clone().requires_grad_(True)
    yr = M.static_sconv(xr, wr, s1, s2, s3)
    yr.backward(gy)

    # Arm A: same1..3 drop-in
    xa = x0.detach().clone().requires_grad_(True)
    wa = w0.detach().clone().requires_grad_(True)
    ya = S.static_sconv(xa, wa, s1, s2, s3)
    ya.backward(gy)

    # Arm B: doc_start drop-in
    xb = x0.detach().clone().requires_grad_(True)
    wb = w0.detach().clone().requires_grad_(True)
    yb = S.static_sconv_triton(xb, wb, doc_start)
    yb.backward(gy)

    # Check same1..3 vs doc_start bitwise parity in forward & backward
    ds_exact = (
        torch.equal(ya, yb)
        and torch.equal(xa.grad, xb.grad)
        and torch.equal(wa.grad, wb.grad)
    )
    fwd_exact = torch.equal(ya, yr) and torch.equal(yb, yr)
    bf16_max_ulp = 0
    if x_dt == torch.bfloat16:
        ua = ya.view(torch.int16).to(torch.int32)
        ur = yr.view(torch.int16).to(torch.int32)
        # Same sign finite bf16 values differ in raw int16 by exact ULP count
        same_sign = (ua ^ ur) >= 0
        ulp_diff = torch.where(same_sign, (ua - ur).abs(), (ya.float() - yr.float()).abs().to(torch.int32))
        bf16_max_ulp = int(ulp_diff.max().item()) if ulp_diff.numel() > 0 else 0
    errs = {
        "y": max(rel(ya, yr), rel(yb, yr)),
        "dx": max(rel(xa.grad, xr.grad), rel(xb.grad, xr.grad)),
        "dw": max(rel(wa.grad, wr.grad), rel(wb.grad, wr.grad)),
    }
    return errs, fwd_exact, ds_exact, bf16_max_ulp


def check_compiled_stages(model_dir: str, device: str, backend: str, g: torch.Generator) -> bool:
    Mo = load_owner(model_dir, f"owner_eager_{os.environ.get('TRITON_INTERPRET', '0')}")
    Mp = S.patch(load_owner(model_dir, f"owner_patched_{os.environ.get('TRITON_INTERPRET', '0')}"))
    torch._dynamo.reset()
    Mp._SLIDE_PRE = torch.compile(Mp._sliding_attn_pre, backend=backend)
    Mp._ATTN_POST = torch.compile(Mp._attn_out_and_sconv, backend=backend)
    Mp._MLP_POST = torch.compile(Mp._mlp_and_sconv, backend=backend)

    N, D, H, KV, hd, d_rel, I = 192, 128, 4, 2, 32, 16, 256
    cu = make_cu_seqlens(N, device, g, "short_mix")
    _, _, _, s1, s2, s3 = Mo.build_doc_meta(cu, N, 2048, 0.1)
    ok = True

    # 1. _sliding_attn_pre
    q_in = torch.randn(N, D, generator=g).to(device, torch.bfloat16)
    k_in = torch.randn(N, D, generator=g).to(device, torch.bfloat16)
    v_in = torch.randn(N, D, generator=g).to(device, torch.bfloat16)
    wq = (torch.randn(H * hd, D, generator=g) * D ** -0.5).to(device)
    q_scale = torch.ones(H * hd, device=device)
    wk = (torch.randn(KV * hd, D, generator=g) * D ** -0.5).to(device)
    ksw = (torch.randn(4, 1, KV * hd, generator=g) * 0.1).to(device)
    wv = (torch.randn(KV * hd, D, generator=g) * D ** -0.5).to(device)
    vsw = (torch.randn(4, 1, KV * hd, generator=g) * 0.1).to(device)
    wsink = (torch.randn(H, D, generator=g) * D ** -0.5).to(device)
    wrel = (torch.randn(H * d_rel, D, generator=g) * D ** -0.5).to(device)
    r_scale = torch.ones(H * d_rel, device=device)
    t_list = [q_in, k_in, v_in, wq, q_scale, wk, ksw, wv, vsw, wsink, wrel, r_scale]

    res = {}
    for tag, fn in (("owner", Mo._SLIDE_PRE), ("patched", Mp._SLIDE_PRE)):
        leaves = [t.detach().clone().requires_grad_(True) for t in t_list]
        outs = fn(*leaves, s1, s2, s3, H, KV, hd, d_rel, 11.3, 8.0, 1e-6)
        loss = sum((o.float() * torch.arange(1, o.numel() + 1, device=device).float().view_as(o)).mean() for o in outs)
        loss.backward()
        res[tag] = list(outs) + [l.grad for l in leaves]

    worst_slide = max(rel(a, b) for a, b in zip(res["patched"], res["owner"]))
    ok &= worst_slide < 1e-2
    print(f"  compiled _SLIDE_PRE ({backend}): max rel err across 17 tensors = {worst_slide:.2e}", flush=True)

    # 2. _attn_out_and_sconv
    attn_out = torch.randn(N, H, hd, generator=g).to(device, torch.bfloat16)
    wo_gate = (torch.randn(H * hd, D, generator=g) * D ** -0.5).to(device)
    wo = (torch.randn(D, H * hd, generator=g) * (H * hd) ** -0.5).to(device)
    pasw = (torch.randn(4, 1, D, generator=g) * 0.1).to(device)
    g_ap = torch.randn(N, D, generator=g).to(device, torch.float32)
    t_ap = [attn_out, q_in, wo_gate, wo, pasw]
    res_ap = {}
    for tag, fn in (("owner", Mo._ATTN_POST), ("patched", Mp._ATTN_POST)):
        leaves = [t.detach().clone().requires_grad_(True) for t in t_ap]
        y = fn(*leaves, s1, s2, s3)
        y.backward(g_ap)
        res_ap[tag] = [y] + [l.grad for l in leaves]
    worst_ap = max(rel(a, b) for a, b in zip(res_ap["patched"], res_ap["owner"]))
    ok &= worst_ap < 1e-2
    print(f"  compiled _ATTN_POST ({backend}): max rel err across 6 tensors  = {worst_ap:.2e}", flush=True)

    # 3. _mlp_and_sconv
    mlp_in = torch.randn(N, D, generator=g).to(device, torch.float32)
    ln_w = torch.ones(D, device=device)
    wg = (torch.randn(I, D, generator=g) * D ** -0.5).to(device)
    wu = (torch.randn(I, D, generator=g) * D ** -0.5).to(device)
    wd = (torch.randn(D, I, generator=g) * I ** -0.5).to(device)
    pmsw = (torch.randn(4, 1, D, generator=g) * 0.1).to(device)
    t_mp = [mlp_in, ln_w, wg, wu, wd, pmsw]
    res_mp = {}
    for tag, fn in (("owner", Mo._MLP_POST), ("patched", Mp._MLP_POST)):
        leaves = [t.detach().clone().requires_grad_(True) for t in t_mp]
        y = fn(*leaves, s1, s2, s3, 16.0, 16.0, 1e-6)
        y.backward(g_ap)
        res_mp[tag] = [y] + [l.grad for l in leaves]
    worst_mp = max(rel(a, b) for a, b in zip(res_mp["patched"], res_mp["owner"]))
    ok &= worst_mp < 1e-2
    print(f"  compiled _MLP_POST  ({backend}): max rel err across 7 tensors  = {worst_mp:.2e}", flush=True)
    return ok


def run_suite(model_dir: str, device: str, backend: str, check_compile: bool, interpret_flag: str) -> bool:
    os.environ["TRITON_INTERPRET"] = interpret_flag
    mode_label = "TRITON_INTERPRET=1 (@triton.jit)" if interpret_flag == "1" else "CPU/CUDA custom_op"
    print(f"=== Running suite: {mode_label} on {device} ===", flush=True)
    M = load_owner(model_dir, f"owner_ref_{interpret_flag}")
    g = torch.Generator().manual_seed(20261202)

    shapes = [
        (1, 16, "single", False),
        (2, 16, "unit", False),
        (3, 32, "short_mix", False),
        (4, 32, "short_mix", False),
        (5, 67, "unit", True),
        (37, 67, "short_mix", True),
        (257, 128, "random", False),
        (512, 256, "random", True),
    ]
    if interpret_flag == "0":
        shapes.append((4096, 512, "random", False))
    if device == "cuda":
        shapes.extend([(65536, 256, "random", False), (65536, 1024, "random", False), (65536, 1280, "random", False)])

    ok = True
    worst_fp32_ydw = 0.0
    max_interp_bf16_ulp = 0
    for N, C, pat, nc in shapes:
        for x_dt in (torch.bfloat16, torch.float32):
            for w_dt in (torch.float32, torch.bfloat16):
                errs, fwd_exact, ds_exact, bf16_ulp = run_op_case(M, N, C, x_dt, w_dt, pat, nc, device, g)
                dx_tol = 1e-5 if x_dt == torch.float32 else 1e-2
                dw_tol = 1e-5 if w_dt == torch.float32 else 1e-2
                # Triton's Python interpreter truncates fp32->bf16 (<=1 ULP) instead of RNE; fp32 & CPU custom_op are bitwise exact.
                if interpret_flag == "1" and x_dt == torch.bfloat16:
                    y_tol = 6e-3
                    need_bitwise = False
                    max_interp_bf16_ulp = max(max_interp_bf16_ulp, bf16_ulp)
                elif device == "cpu":
                    y_tol = 0.0
                    need_bitwise = True
                else:
                    y_tol = 1e-5
                    need_bitwise = False
                bad = []
                if errs["y"] > y_tol:
                    bad.append("y")
                if interpret_flag == "1" and x_dt == torch.bfloat16 and bf16_ulp > 1:
                    bad.append(f"bf16_ulp={bf16_ulp}")
                if errs["dx"] > dx_tol:
                    bad.append("dx")
                if errs["dw"] > dw_tol:
                    bad.append("dw")
                if need_bitwise and not fwd_exact:
                    bad.append("fwd_not_bitwise")
                if not ds_exact:
                    bad.append("ds_mismatch")
                ok &= not bad
                if w_dt == torch.float32 and (interpret_flag == "0" or x_dt == torch.float32):
                    worst_fp32_ydw = max(worst_fp32_ydw, errs["y"], errs["dw"])
                elif w_dt == torch.float32:
                    worst_fp32_ydw = max(worst_fp32_ydw, errs["dw"])
                if bad:
                    print(f"  FAIL N={N} C={C} pat={pat} nc={nc} x={x_dt} w={w_dt} errs={errs} bad={bad}", flush=True)

    extra = f", bf16 max ULP={max_interp_bf16_ulp}" if interpret_flag == "1" else ""
    print(f"  op cases ({len(shapes) * 4} configs): {'PASS' if ok else 'FAIL'} (worst fp32 y/dw rel err = {worst_fp32_ydw:.2e}{extra})", flush=True)
    if check_compile:
        ok &= check_compiled_stages(model_dir, device, backend, g)
    return ok


def main():
    import subprocess
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/opt/start/arch/inkling_2_mini")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--backend", default="")
    ap.add_argument("--single-mode", action="store_true")
    args = ap.parse_args()
    backend = args.backend or ("inductor" if args.device == "cuda" else "aot_eager")

    cur_interp = "1" if os.environ.get("TRITON_INTERPRET") == "1" else "0"
    ok = run_suite(args.model_dir, args.device, backend, args.compile, cur_interp)

    if args.device == "cpu" and not args.single_mode and cur_interp == "0":
        env = dict(os.environ, TRITON_INTERPRET="1")
        cmd = [sys.executable, "-IB", os.path.abspath(__file__), "--model-dir", args.model_dir, "--device", "cpu", "--single-mode"]
        if args.backend:
            cmd.extend(["--backend", args.backend])
        rc = subprocess.run(cmd, env=env).returncode
        ok = ok and (rc == 0)

    print("OVERALL:", "ALL PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
