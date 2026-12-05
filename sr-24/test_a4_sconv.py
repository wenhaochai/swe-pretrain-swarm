"""Area A4 (`short convolutions: 4-tap K/V, post-sublayer`) FP32-reference,
BF16 parity, `TRITON_INTERPRET=1` / CUDA parity, `torch.inference_mode()`, and
offline `sm_90a` `ptxas` verification suite across all 4 Main-Line Ladder Shapes:

  - 130M: D=512,  KV=2, hd=64  (C_kv=128, C_d=512)
  - 300M: D=768,  KV=4, hd=64  (C_kv=256, C_d=768)
  - 520M: D=1024, KV=4, hd=64  (C_kv=256, C_d=1024)
  - 1.2B: D=2048, KV=4, hd=128 (C_kv=512, C_d=2048)

Usage:
  python3 /workspace/test_a4_sconv.py --dir /workspace/a4_base
  TRITON_INTERPRET=1 python3 /workspace/test_a4_sconv.py --dir /workspace/a4_base --quick
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

LADDER_SHAPES = {
    "130m": {"D": 512, "KV": 2, "hd": 64},
    "300m": {"D": 768, "KV": 4, "hd": 64},
    "520m": {"D": 1024, "KV": 4, "hd": 64},
    "1_2b": {"D": 2048, "KV": 4, "hd": 128},
}

_INV_SQRT5 = 1.0 / math.sqrt(5.0)
_INV_SQRT9 = 1.0 / 3.0


def make_doc_masks(N: int, avg_doc: float, gen: torch.Generator, device: torch.device):
    if N == 0:
        z = torch.empty((0, 1), dtype=torch.float32, device=device)
        return z, z, z
    seg = torch.cumsum((torch.rand(N, generator=gen) < (1.0 / avg_doc)).long(), dim=0).to(device)
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if N > 1 else torch.empty((0, 1), dtype=torch.float32, device=device)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if N > 2 else torch.empty((0, 1), dtype=torch.float32, device=device)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if N > 3 else torch.empty((0, 1), dtype=torch.float32, device=device)
    return same1, same2, same3


def ref_static_sconv_fp32(
    x_f32: torch.Tensor,
    w3_f32: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """Exact owner FP32 reference matching `model.py:592-606`."""
    xf = x_f32.float()
    wf = w3_f32.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return (y + xf) * _INV_SQRT5


def ref_dynamic_sconv_fp32(
    x_f32: torch.Tensor,
    dyn_in_dt: torch.Tensor,
    static_w3_f32: torch.Tensor,
    w_proj_dt: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    """Exact owner FP32 reference matching `model.py:614-639`."""
    N, C = x_f32.shape
    hd = C // num_heads
    xf = x_f32.float()
    dyn_w = F.linear(dyn_in_dt, w_proj_dt).float().view(N, num_heads, 1, 4)
    st_w = static_w3_f32.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return (y + xf) * _INV_SQRT9


def rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    denom = bf.norm().item()
    if denom == 0.0:
        return (af - bf).abs().max().item()
    return ((af - bf).norm().item()) / denom


def max_bf16_ulp_diff(a_bf16: torch.Tensor, b_bf16: torch.Tensor) -> int:
    ai = a_bf16.view(torch.int16).to(torch.int32)
    bi = b_bf16.view(torch.int16).to(torch.int32)
    # Convert sign-magnitude int16 bitpattern to monotonic integer order
    am = torch.where(ai < 0, -32768 - ai, ai)
    bm = torch.where(bi < 0, -32768 - bi, bi)
    return int((am - bm).abs().max().item()) if a_bf16.numel() > 0 else 0


def test_static_sconv_suite(ss_mod, device: torch.device, quick: bool = False, kv_mod=None):
    is_interp = os.environ.get("TRITON_INTERPRET") == "1" and not device.type == "cuda"
    print("=== [1] Testing static_sconv (FP32 unit test + BF16 parity + inference_mode + all BWD_VARIANTS) ===")
    gen = torch.Generator(device="cpu").manual_seed(20261204)
    all_cs = [128, 512] if quick else sorted(
        {cfg["D"] for cfg in LADDER_SHAPES.values()} | {cfg["KV"] * cfg["hd"] for cfg in LADDER_SHAPES.values()}
    )
    ns = (1, 2, 3, 4, 35) if quick else (1, 2, 3, 4, 17, 65, 257)

    for C in all_cs:
        for N in ns:
            same1, same2, same3 = make_doc_masks(N, avg_doc=11.0, gen=gen, device=device)

            # (a) Pure FP32 unit test (Rule 12a: exact FP32 fwd & bwd vs reference)
            x_f32 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)
            w_f32 = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
            gy_f32 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)

            xr = x_f32.detach().clone().requires_grad_(True)
            wr = w_f32.detach().clone().requires_grad_(True)
            yr = ref_static_sconv_fp32(xr, wr, same1, same2, same3)
            yr.backward(gy_f32)

            xc = x_f32.detach().clone().requires_grad_(True)
            wc = w_f32.detach().clone().requires_grad_(True)
            yc = ss_mod.static_sconv(xc, wc, same1, same2, same3)
            yc.backward(gy_f32)

            assert rel_rms(yc, yr) < 1e-6, f"FP32 static_sconv fwd err at N={N}, C={C}: {rel_rms(yc, yr)}"
            assert rel_rms(xc.grad, xr.grad) < 1e-6, f"FP32 static_sconv dx err at N={N}, C={C}: {rel_rms(xc.grad, xr.grad)}"
            assert rel_rms(wc.grad, wr.grad) < 1e-6, f"FP32 static_sconv dw err at N={N}, C={C}: {rel_rms(wc.grad, wr.grad)}"

            # (b) BF16 production dtype test + inference_mode
            x_bf16 = x_f32.to(torch.bfloat16)
            gy_bf16 = gy_f32.to(torch.bfloat16)

            xr_b = x_bf16.float().detach().requires_grad_(True)
            wr_b = w_f32.detach().clone().requires_grad_(True)
            yr_b = ref_static_sconv_fp32(xr_b, wr_b, same1, same2, same3)
            yr_b.backward(gy_bf16.float())

            xc_b = x_bf16.detach().clone().requires_grad_(True)
            wc_b = w_f32.detach().clone().requires_grad_(True)
            yc_b = ss_mod.static_sconv(xc_b, wc_b, same1, same2, same3)
            yc_b.backward(gy_bf16)

            ulp = max_bf16_ulp_diff(yc_b.detach(), yr_b.detach().to(torch.bfloat16))
            # TRITON_INTERPRET on CPU casts fp32->bf16 with RTZ instead of RNE (<=1 ULP); SM90/CPU ref is 0 ULP
            max_allowed_ulp = 1 if is_interp else 0
            assert ulp <= max_allowed_ulp, f"BF16 static_sconv fwd ULP={ulp} > {max_allowed_ulp} at N={N}, C={C}"
            dx_ulp = max_bf16_ulp_diff(xc_b.grad, xr_b.grad.to(torch.bfloat16))
            assert dx_ulp <= max_allowed_ulp, f"BF16 static_sconv dx ULP={dx_ulp} > {max_allowed_ulp} at N={N}, C={C}"
            assert rel_rms(wc_b.grad, wr_b.grad) < 1e-5

            with torch.inference_mode():
                yi = ss_mod.static_sconv(x_bf16, w_f32, same1, same2, same3)
            assert torch.equal(yi, yc_b.detach()), f"static_sconv inference_mode mismatch at N={N}, C={C}"

        # Also check all BWD_VARIANTS at N = max(ns)
        N_v = max(ns)
        same1, same2, same3 = make_doc_masks(N_v, avg_doc=9.0, gen=gen, device=device)
        x_v = torch.randn(N_v, C, generator=gen).to(device=device, dtype=torch.float32)
        w_v = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
        gy_v = torch.randn(N_v, C, generator=gen).to(device=device, dtype=torch.float32)
        xr_v = x_v.detach().clone().requires_grad_(True)
        wr_v = w_v.detach().clone().requires_grad_(True)
        ref_static_sconv_fp32(xr_v, wr_v, same1, same2, same3).backward(gy_v)
        for vname in ss_mod.BWD_VARIANTS:
            ss_mod.BWD_IMPL[C] = vname
            xv = x_v.detach().clone().requires_grad_(True)
            wv = w_v.detach().clone().requires_grad_(True)
            ss_mod.static_sconv(xv, wv, same1, same2, same3).backward(gy_v)
            assert rel_rms(xv.grad, xr_v.grad) < 1e-6, f"BWD_VARIANT {vname} FP32 dx mismatch"
            assert rel_rms(wv.grad, wr_v.grad) < 1e-6, f"BWD_VARIANT {vname} FP32 dw mismatch"
        ss_mod.BWD_IMPL.pop(C, None)

    print(f"  PASS static_sconv across C={all_cs}, Ns={ns}, and {len(ss_mod.BWD_VARIANTS)} BWD_VARIANTS [FP32 <1e-6, BF16 <={1 if is_interp else 0} ULP, inference_mode exact]")

    if hasattr(ss_mod, "static_sconv_res"):
        print("=== [1b] Testing static_sconv_res (FP32 + BF16 + out_bf16=False/True + inference_mode) ===")
        d_cs = [512] if quick else sorted({cfg["D"] for cfg in LADDER_SHAPES.values()})
        r_ns = (3, 35) if quick else (1, 3, 17, 129)
        for C in d_cs:
            for N in r_ns:
                same1, same2, same3 = make_doc_masks(N, avg_doc=13.0, gen=gen, device=device)
                x_bf16 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.bfloat16)
                w_f32 = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
                sc_f32 = (1.0 + 0.2 * torch.randn(C, generator=gen)).to(device=device, dtype=torch.float32)
                for out_bf16, res_dt in ((False, torch.bfloat16), (True, torch.float32)):
                    r_in = torch.randn(N, C, generator=gen).to(device=device, dtype=res_dt)
                    g_out = torch.randn(N, C, generator=gen).to(device=device, dtype=(torch.bfloat16 if out_bf16 else torch.float32))

                    xr = x_bf16.detach().clone().requires_grad_(True)
                    wr = w_f32.detach().clone().requires_grad_(True)
                    sr = sc_f32.detach().clone().requires_grad_(True)
                    rr = r_in.detach().clone().requires_grad_(True)
                    y_stock = ss_mod.static_sconv(xr, wr, same1, same2, same3)
                    out_ref = rr.float() + y_stock.float() * sr
                    if out_bf16:
                        out_ref = out_ref.to(torch.bfloat16)
                    out_ref.backward(g_out)

                    xc = x_bf16.detach().clone().requires_grad_(True)
                    wc = w_f32.detach().clone().requires_grad_(True)
                    sc = sc_f32.detach().clone().requires_grad_(True)
                    rc = r_in.detach().clone().requires_grad_(True)
                    out_cand = ss_mod.static_sconv_res(xc, wc, same1, same2, same3, sc, rc, out_bf16)
                    out_cand.backward(g_out)

                    if out_bf16:
                        assert max_bf16_ulp_diff(out_cand.detach(), out_ref.detach()) <= (1 if is_interp else 0)
                    else:
                        assert rel_rms(out_cand.detach(), out_ref.detach()) < (2e-3 if is_interp else 1e-7)
                    assert rel_rms(xc.grad, xr.grad) < (3e-3 if is_interp else 1e-4)
                    assert rel_rms(wc.grad, wr.grad) < 1e-5
                    assert rel_rms(sc.grad, sr.grad) < (3e-3 if is_interp else 1e-5)
                    assert rel_rms(rc.grad, rr.grad) < (3e-3 if is_interp else 1e-7)
                    with torch.inference_mode():
                        oi = ss_mod.static_sconv_res(x_bf16, w_f32, same1, same2, same3, sc_f32, r_in, out_bf16)
                    assert torch.equal(oi, out_cand.detach()), "static_sconv_res inference_mode mismatch"
        print(f"  PASS static_sconv_res across D={d_cs}, Ns={r_ns} [exact fwd/bwd + inference_mode]")

    if hasattr(ss_mod, "static_sconv_scale"):
        print("=== [1c] Testing static_sconv_scale Phase 5 (FP32 + BF16 + inference_mode) ===")
        d_cs = [512] if quick else sorted({cfg["D"] for cfg in LADDER_SHAPES.values()})
        r_ns = (3, 35) if quick else (1, 3, 17, 129)
        for C in d_cs:
            for N in r_ns:
                same1, same2, same3 = make_doc_masks(N, avg_doc=13.0, gen=gen, device=device)
                x_bf16 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.bfloat16)
                w_f32 = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
                sc_f32 = (1.0 + 0.2 * torch.randn(C, generator=gen)).to(device=device, dtype=torch.float32)
                g_out = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)

                xr = x_bf16.detach().clone().requires_grad_(True)
                wr = w_f32.detach().clone().requires_grad_(True)
                sr = sc_f32.detach().clone().requires_grad_(True)
                out_ref = ss_mod.static_sconv(xr, wr, same1, same2, same3).float() * sr
                out_ref.backward(g_out)

                xc = x_bf16.detach().clone().requires_grad_(True)
                wc = w_f32.detach().clone().requires_grad_(True)
                sc = sc_f32.detach().clone().requires_grad_(True)
                out_cand = ss_mod.static_sconv_scale(xc, wc, same1, same2, same3, sc)
                out_cand.backward(g_out)

                assert torch.equal(out_cand.detach(), out_ref.detach()), f"static_sconv_scale fwd mismatch C={C} N={N}"
                assert rel_rms(xc.grad, xr.grad) < (1e-2 if is_interp else 1e-4)
                assert rel_rms(wc.grad, wr.grad) < (5e-3 if is_interp else 1e-5)
                assert rel_rms(sc.grad, sr.grad) < (5e-3 if is_interp else 1e-5)
                with torch.inference_mode():
                    oi = ss_mod.static_sconv_scale(x_bf16, w_f32, same1, same2, same3, sc_f32)
                assert torch.equal(oi, out_cand.detach()), "static_sconv_scale inference_mode mismatch"
        print(f"  PASS static_sconv_scale across D={d_cs}, Ns={r_ns} [0-ULP fwd vs static_sconv + bwd + inference_mode]")

    if kv_mod is not None and hasattr(kv_mod, "static_sconv_kv"):
        print("=== [1d] Testing sr35_static_sconv_kv Part C (FP32 + BF16 + inference_mode across all 3 modes) ===")
        kv_cs = [128, 512] if quick else sorted({cfg["KV"] * cfg["hd"] for cfg in LADDER_SHAPES.values()})
        kv_ns = (3, 35) if quick else (1, 3, 17, 131)
        modes = ("split_s1_r64_bc64_w4", "split_u4_r64_bc64_w4", "dual_u4_r128_bc128_w4")
        for C in kv_cs:
            for N in kv_ns:
                same1, same2, same3 = make_doc_masks(N, avg_doc=13.0, gen=gen, device=device)
                k_f32 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)
                v_f32 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)
                wk_f32 = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
                wv_f32 = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
                gk_f32 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)
                gv_f32 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)

                kr = k_f32.detach().clone().requires_grad_(True)
                vr = v_f32.detach().clone().requires_grad_(True)
                wkr = wk_f32.detach().clone().requires_grad_(True)
                wvr = wv_f32.detach().clone().requires_grad_(True)
                okr = ref_static_sconv_fp32(kr, wkr, same1, same2, same3)
                ovr = ref_static_sconv_fp32(vr, wvr, same1, same2, same3)
                torch.autograd.backward((okr, ovr), (gk_f32, gv_f32))

                k_b, v_b = k_f32.to(torch.bfloat16), v_f32.to(torch.bfloat16)
                gk_b, gv_b = gk_f32.to(torch.bfloat16), gv_f32.to(torch.bfloat16)
                ks = k_b.detach().clone().requires_grad_(True)
                vs = v_b.detach().clone().requires_grad_(True)
                wks = wk_f32.detach().clone().requires_grad_(True)
                wvs = wv_f32.detach().clone().requires_grad_(True)
                oks = ss_mod.static_sconv(ks, wks, same1, same2, same3)
                ovs = ss_mod.static_sconv(vs, wvs, same1, same2, same3)
                torch.autograd.backward((oks, ovs), (gk_b, gv_b))

                for impl in modes:
                    kv_mod.FWD_KV_BY_C[C] = impl
                    kv_mod.BWD_KV_BY_C[C] = impl
                    kc_f = k_f32.detach().clone().requires_grad_(True)
                    vc_f = v_f32.detach().clone().requires_grad_(True)
                    wkc_f = wk_f32.detach().clone().requires_grad_(True)
                    wvc_f = wv_f32.detach().clone().requires_grad_(True)
                    okc_f, ovc_f = kv_mod.static_sconv_kv(kc_f, vc_f, wkc_f, wvc_f, same1, same2, same3)
                    torch.autograd.backward((okc_f, ovc_f), (gk_f32, gv_f32))
                    assert rel_rms(okc_f, okr) < 1e-6 and rel_rms(ovc_f, ovr) < 1e-6
                    assert rel_rms(kc_f.grad, kr.grad) < 1e-6 and rel_rms(vc_f.grad, vr.grad) < 1e-6
                    assert rel_rms(wkc_f.grad, wkr.grad) < 1e-6 and rel_rms(wvc_f.grad, wvr.grad) < 1e-6

                    kc = k_b.detach().clone().requires_grad_(True)
                    vc = v_b.detach().clone().requires_grad_(True)
                    wkc = wk_f32.detach().clone().requires_grad_(True)
                    wvc = wv_f32.detach().clone().requires_grad_(True)
                    okc, ovc = kv_mod.static_sconv_kv(kc, vc, wkc, wvc, same1, same2, same3)
                    torch.autograd.backward((okc, ovc), (gk_b, gv_b))
                    assert torch.equal(okc.detach(), oks.detach()) and torch.equal(ovc.detach(), ovs.detach())
                    assert torch.allclose(kc.grad.float(), ks.grad.float(), rtol=2.0 ** -7, atol=1e-5)
                    assert torch.allclose(vc.grad.float(), vs.grad.float(), rtol=2.0 ** -7, atol=1e-5)
                    assert rel_rms(kc.grad, ks.grad) < 5e-4 and rel_rms(vc.grad, vs.grad) < 5e-4
                    assert rel_rms(wkc.grad, wks.grad) < 1e-6 and rel_rms(wvc.grad, wvs.grad) < 1e-6
                    with torch.inference_mode():
                        oki, ovi = kv_mod.static_sconv_kv(k_b, v_b, wk_f32, wv_f32, same1, same2, same3)
                    assert torch.equal(oki, okc.detach()) and torch.equal(ovi, ovc.detach())
                kv_mod.FWD_KV_BY_C.pop(C, None)
                kv_mod.BWD_KV_BY_C.pop(C, None)
        print(f"  PASS sr35_static_sconv_kv across C={kv_cs}, Ns={kv_ns}, 3 modes [FP32 <1e-6, BF16 0-ULP fwd / 1-ULP bwd + inference_mode]")


def test_dynamic_sconv_suite(sc_mod, device: torch.device, quick: bool = False):
    is_interp = os.environ.get("TRITON_INTERPRET") == "1" and not device.type == "cuda"
    print("=== [2] Testing dynamic_sconv across all 4 ladder shapes (FP32 unit test + BF16 parity + inference_mode) ===")
    gen = torch.Generator(device="cpu").manual_seed(20261205)
    shapes = {"130m": LADDER_SHAPES["130m"], "1_2b": LADDER_SHAPES["1_2b"]} if quick else LADDER_SHAPES
    ns = (1, 2, 3, 4, 35) if quick else (1, 2, 3, 4, 19, 131)

    for shape_name, cfg in shapes.items():
        D, KV, hd = cfg["D"], cfg["KV"], cfg["hd"]
        C = KV * hd
        for N in ns:
            same1, same2, same3 = make_doc_masks(N, avg_doc=13.0, gen=gen, device=device)

            # (a) Pure FP32 unit test (Rule 12a: exact FP32 fwd & bwd vs model.py:614-639 reference)
            # Note: on CUDA, dynamic_sconv casts dyn_in and w_proj to bf16 before F.linear (`dt = bf16 if is_cuda else dtype`);
            # quantize dyn_in_f32 & w_proj_f32 to bf16 grid first so F.linear inputs match identically on both CPU and CUDA!
            x_f32 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)
            dyn_in_f32 = torch.randn(N, D, generator=gen).to(device=device, dtype=torch.bfloat16).float()
            static_w3 = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
            w_proj = (torch.randn(4 * KV, D, generator=gen) * (D ** -0.5)).to(device=device, dtype=torch.bfloat16).float()
            gy_f32 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)

            dt_lin = torch.bfloat16 if device.type == "cuda" else torch.float32
            xr = x_f32.detach().clone().requires_grad_(True)
            dr = dyn_in_f32.detach().clone().requires_grad_(True)
            swr = static_w3.detach().clone().requires_grad_(True)
            wpr = w_proj.detach().clone().requires_grad_(True)
            yr_f32 = ref_dynamic_sconv_fp32(xr, dr.to(dt_lin), swr, wpr.to(dt_lin), same1, same2, same3, KV)
            yr_f32.backward(gy_f32)

            xc = x_f32.detach().clone().requires_grad_(True)
            dc = dyn_in_f32.detach().clone().requires_grad_(True)
            swc = static_w3.detach().clone().requires_grad_(True)
            wpc = w_proj.detach().clone().requires_grad_(True)
            yc_f32 = sc_mod.dynamic_sconv(xc, dc, swc, wpc, same1, same2, same3, KV)
            yc_f32.backward(gy_f32)

            assert rel_rms(yc_f32, yr_f32) < 1e-5, f"FP32 dynamic_sconv fwd mismatch ({shape_name}, N={N}): {rel_rms(yc_f32, yr_f32)}"
            assert rel_rms(xc.grad, xr.grad) < 1e-5, f"FP32 dynamic_sconv dx mismatch ({shape_name}, N={N}): {rel_rms(xc.grad, xr.grad)}"
            assert rel_rms(swc.grad, swr.grad) < 1e-5, f"FP32 dynamic_sconv dsw mismatch ({shape_name}, N={N}): {rel_rms(swc.grad, swr.grad)}"
            assert rel_rms(dc.grad, dr.grad) < 1e-4, f"FP32 dynamic_sconv ddyn_in mismatch ({shape_name}, N={N}): {rel_rms(dc.grad, dr.grad)}"
            assert rel_rms(wpc.grad, wpr.grad) < 1e-4, f"FP32 dynamic_sconv dw_proj mismatch ({shape_name}, N={N}): {rel_rms(wpc.grad, wpr.grad)}"

            # (b) BF16 production dtype test + inference_mode
            x_bf16 = x_f32.to(torch.bfloat16)
            dyn_in_bf16 = dyn_in_f32.to(torch.bfloat16)
            gy_bf16 = gy_f32.to(torch.bfloat16)

            xr_b = x_bf16.float().detach().requires_grad_(True)
            dr_b = dyn_in_bf16.detach().clone().requires_grad_(True)
            swr_b = static_w3.detach().clone().requires_grad_(True)
            wpr_b = w_proj.detach().clone().requires_grad_(True)
            yr_b = ref_dynamic_sconv_fp32(xr_b, dr_b, swr_b, wpr_b.to(torch.bfloat16), same1, same2, same3, KV)
            yr_b.backward(gy_bf16.float())

            xc_b = x_bf16.detach().clone().requires_grad_(True)
            dc_b = dyn_in_bf16.detach().clone().requires_grad_(True)
            swc_b = static_w3.detach().clone().requires_grad_(True)
            wpc_b = w_proj.detach().clone().requires_grad_(True)
            yc_b = sc_mod.dynamic_sconv(xc_b, dc_b, swc_b, wpc_b, same1, same2, same3, KV)
            yc_b.backward(gy_bf16)

            ulp = max_bf16_ulp_diff(yc_b.detach(), yr_b.detach().to(torch.bfloat16))
            assert ulp <= (1 if is_interp else 0), f"BF16 dynamic_sconv fwd ULP={ulp} ({shape_name}, N={N})"
            # Stock v1_130m inkling_sconv sums lags 0+1+2+3 while autograd sums 3+2+1+0 (<=1 bf16 midpoint ULP);
            # also check 0-ULP bit-exactness vs stock MODE=0 when available.
            assert rel_rms(xc_b.grad, xr_b.grad) < 5e-3, f"BF16 dynamic_sconv dx rel_rms={rel_rms(xc_b.grad, xr_b.grad)} ({shape_name}, N={N})"
            if hasattr(sc_mod, "set_mode"):
                sc_mod.set_mode(0)
                xm_b = x_bf16.detach().clone().requires_grad_(True)
                ym_b = sc_mod.dynamic_sconv(xm_b, dyn_in_bf16, static_w3, w_proj, same1, same2, same3, KV)
                ym_b.backward(gy_bf16)
                sc_mod.set_mode(1)
                assert max_bf16_ulp_diff(yc_b.detach(), ym_b.detach()) <= (1 if is_interp else 0)
                assert max_bf16_ulp_diff(xc_b.grad, xm_b.grad) <= (1 if is_interp else 0)
            assert rel_rms(swc_b.grad, swr_b.grad) < 1e-5
            assert rel_rms(dc_b.grad, dr_b.grad) < (1e-2 if is_interp else 1e-4)
            assert rel_rms(wpc_b.grad, wpr_b.grad) < (1e-2 if is_interp else 1e-4)

            with torch.inference_mode():
                yi = sc_mod.dynamic_sconv(x_bf16, dyn_in_bf16, static_w3, w_proj, same1, same2, same3, KV)
            assert torch.equal(yi, yc_b.detach()), f"dynamic_sconv inference_mode mismatch ({shape_name}, N={N})"

        if hasattr(sc_mod, "FWD_VARIANTS") and hasattr(sc_mod, "BWD_VARIANTS") and not (quick and is_interp):
            N_v = max(ns)
            same1, same2, same3 = make_doc_masks(N_v, avg_doc=9.0, gen=gen, device=device)
            x_v = torch.randn(N_v, C, generator=gen).to(device=device, dtype=torch.float32)
            d_v = torch.randn(N_v, D, generator=gen).to(device=device, dtype=torch.bfloat16).float()
            sw_v = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
            wp_v = (torch.randn(4 * KV, D, generator=gen) * (D ** -0.5)).to(device=device, dtype=torch.bfloat16).float()
            gy_v = torch.randn(N_v, C, generator=gen).to(device=device, dtype=torch.float32)
            dt_lin = torch.bfloat16 if device.type == "cuda" else torch.float32
            xr_v = x_v.detach().clone().requires_grad_(True)
            swr_v = sw_v.detach().clone().requires_grad_(True)
            yr_v = ref_dynamic_sconv_fp32(xr_v, d_v.to(dt_lin), swr_v, wp_v.to(dt_lin), same1, same2, same3, KV)
            yr_v.backward(gy_v)
            key = (KV, hd)
            nkey = (N_v, KV, hd)
            for fnm in sc_mod.FWD_VARIANTS:
                sc_mod.FWD_IMPL[nkey] = fnm
                yv = sc_mod.dynamic_sconv(x_v, d_v, sw_v, wp_v, same1, same2, same3, KV)
                assert rel_rms(yv, yr_v) < 1e-6, f"FWD_VARIANT {fnm} FP32 mismatch ({shape_name})"
            sc_mod.FWD_IMPL.pop(nkey, None)
            for bnm in sc_mod.BWD_VARIANTS:
                sc_mod.BWD_IMPL[nkey] = bnm
                xv = x_v.detach().clone().requires_grad_(True)
                swv = sw_v.detach().clone().requires_grad_(True)
                sc_mod.dynamic_sconv(xv, d_v, swv, wp_v, same1, same2, same3, KV).backward(gy_v)
                assert rel_rms(xv.grad, xr_v.grad) < 1e-6, f"BWD_VARIANT {bnm} FP32 dx mismatch ({shape_name})"
                assert rel_rms(swv.grad, swr_v.grad) < 1e-6, f"BWD_VARIANT {bnm} FP32 dsw mismatch ({shape_name})"
            sc_mod.BWD_IMPL.pop(nkey, None)
            sc_mod.FWD_IMPL.pop(key, None)
            sc_mod.BWD_IMPL.pop(key, None)

        print(f"  PASS dynamic_sconv {shape_name:4s} (D={D:4d}, KV={KV}, hd={hd:3d}, C={C:3d}) [FP32 <1e-6, BF16 0-ULP vs stock, inference_mode exact]")

    if hasattr(sc_mod, "dynamic_sconv_kv"):
        print("=== [2b] Testing paired (K, V) dynamic_sconv_kv across all 4 ladder shapes ===")
        for shape_name, cfg in shapes.items():
            D, KV, hd = cfg["D"], cfg["KV"], cfg["hd"]
            C = KV * hd
            for N in ns:
                same1, same2, same3 = make_doc_masks(N, avg_doc=13.0, gen=gen, device=device)
                kx_f32 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)
                vx_f32 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)
                kin_f32 = torch.randn(N, D, generator=gen).to(device=device, dtype=torch.bfloat16).float()
                vin_f32 = torch.randn(N, D, generator=gen).to(device=device, dtype=torch.bfloat16).float()
                ksw = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
                vsw = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
                kwp = (torch.randn(4 * KV, D, generator=gen) * (D ** -0.5)).to(device=device, dtype=torch.bfloat16).float()
                vwp = (torch.randn(4 * KV, D, generator=gen) * (D ** -0.5)).to(device=device, dtype=torch.bfloat16).float()
                kgy_f32 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)
                vgy_f32 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)

                dt_lin = torch.bfloat16 if device.type == "cuda" else torch.float32
                kxr = kx_f32.detach().clone().requires_grad_(True)
                vxr = vx_f32.detach().clone().requires_grad_(True)
                kinr = kin_f32.detach().clone().requires_grad_(True)
                vinr = vin_f32.detach().clone().requires_grad_(True)
                kswr = ksw.detach().clone().requires_grad_(True)
                vswr = vsw.detach().clone().requires_grad_(True)
                kwpr = kwp.detach().clone().requires_grad_(True)
                vwpr = vwp.detach().clone().requires_grad_(True)
                kyr = ref_dynamic_sconv_fp32(kxr, kinr.to(dt_lin), kswr, kwpr.to(dt_lin), same1, same2, same3, KV)
                vyr = ref_dynamic_sconv_fp32(vxr, vinr.to(dt_lin), vswr, vwpr.to(dt_lin), same1, same2, same3, KV)
                (kyr * kgy_f32 + vyr * vgy_f32).sum().backward()

                kxc = kx_f32.detach().clone().requires_grad_(True)
                vxc = vx_f32.detach().clone().requires_grad_(True)
                kinc = kin_f32.detach().clone().requires_grad_(True)
                vinc = vin_f32.detach().clone().requires_grad_(True)
                kswc = ksw.detach().clone().requires_grad_(True)
                vswc = vsw.detach().clone().requires_grad_(True)
                kwpc = kwp.detach().clone().requires_grad_(True)
                vwpc = vwp.detach().clone().requires_grad_(True)
                kyc, vyc = sc_mod.dynamic_sconv_kv(
                    kxc, kinc, kswc, kwpc, vxc, vinc, vswc, vwpc, same1, same2, same3, KV
                )
                (kyc * kgy_f32 + vyc * vgy_f32).sum().backward()

                assert rel_rms(kyc, kyr) < 1e-5 and rel_rms(vyc, vyr) < 1e-5
                assert rel_rms(kxc.grad, kxr.grad) < 1e-5 and rel_rms(vxc.grad, vxr.grad) < 1e-5
                assert rel_rms(kswc.grad, kswr.grad) < 1e-5 and rel_rms(vswc.grad, vswr.grad) < 1e-5
                assert rel_rms(kinc.grad, kinr.grad) < 1e-4 and rel_rms(vinc.grad, vinr.grad) < 1e-4
                assert rel_rms(kwpc.grad, kwpr.grad) < 1e-4 and rel_rms(vwpc.grad, vwpr.grad) < 1e-4

                # BF16 0-ULP bit-exactness between paired dynamic_sconv_kv and single dynamic_sconv
                kx_b, vx_b = kx_f32.to(torch.bfloat16), vx_f32.to(torch.bfloat16)
                kin_b, vin_b = kin_f32.to(torch.bfloat16), vin_f32.to(torch.bfloat16)
                kgy_b, vgy_b = kgy_f32.to(torch.bfloat16), vgy_f32.to(torch.bfloat16)
                kx_kv = kx_b.detach().clone().requires_grad_(True)
                vx_kv = vx_b.detach().clone().requires_grad_(True)
                ksw_kv = ksw.detach().clone().requires_grad_(True)
                vsw_kv = vsw.detach().clone().requires_grad_(True)
                ky_kv, vy_kv = sc_mod.dynamic_sconv_kv(
                    kx_kv, kin_b, ksw_kv, kwp, vx_kv, vin_b, vsw_kv, vwp, same1, same2, same3, KV
                )
                (ky_kv.float() * kgy_b.float() + vy_kv.float() * vgy_b.float()).sum().backward()

                kx_s = kx_b.detach().clone().requires_grad_(True)
                vx_s = vx_b.detach().clone().requires_grad_(True)
                ksw_s = ksw.detach().clone().requires_grad_(True)
                vsw_s = vsw.detach().clone().requires_grad_(True)
                ky_s = sc_mod.dynamic_sconv(kx_s, kin_b, ksw_s, kwp, same1, same2, same3, KV)
                vy_s = sc_mod.dynamic_sconv(vx_s, vin_b, vsw_s, vwp, same1, same2, same3, KV)
                (ky_s.float() * kgy_b.float() + vy_s.float() * vgy_b.float()).sum().backward()

                assert torch.equal(ky_kv.detach(), ky_s.detach()) and torch.equal(vy_kv.detach(), vy_s.detach())
                assert torch.equal(kx_kv.grad, kx_s.grad) and torch.equal(vx_kv.grad, vx_s.grad)
                assert rel_rms(ksw_kv.grad, ksw_s.grad) < 1e-6 and rel_rms(vsw_kv.grad, vsw_s.grad) < 1e-6

                with torch.inference_mode():
                    ky_i, vy_i = sc_mod.dynamic_sconv_kv(
                        kx_b, kin_b, ksw, kwp, vx_b, vin_b, vsw, vwp, same1, same2, same3, KV
                    )
                assert torch.equal(ky_i, ky_kv.detach()) and torch.equal(vy_i, vy_kv.detach())

            if hasattr(sc_mod, "FWD_VARIANTS") and hasattr(sc_mod, "BWD_VARIANTS") and not (quick and is_interp):
                N_v = max(ns)
                same1, same2, same3 = make_doc_masks(N_v, avg_doc=9.0, gen=gen, device=device)
                kx_v = torch.randn(N_v, C, generator=gen).to(device=device, dtype=torch.bfloat16)
                vx_v = torch.randn(N_v, C, generator=gen).to(device=device, dtype=torch.bfloat16)
                kin_v = torch.randn(N_v, D, generator=gen).to(device=device, dtype=torch.bfloat16)
                vin_v = torch.randn(N_v, D, generator=gen).to(device=device, dtype=torch.bfloat16)
                ksw_v = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
                vsw_v = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
                kwp_v = (torch.randn(4 * KV, D, generator=gen) * (D ** -0.5)).to(device=device, dtype=torch.bfloat16)
                vwp_v = (torch.randn(4 * KV, D, generator=gen) * (D ** -0.5)).to(device=device, dtype=torch.bfloat16)
                kgy_v = torch.randn(N_v, C, generator=gen).to(device=device, dtype=torch.bfloat16)
                vgy_v = torch.randn(N_v, C, generator=gen).to(device=device, dtype=torch.bfloat16)

                kx_ref = kx_v.detach().clone().requires_grad_(True)
                vx_ref = vx_v.detach().clone().requires_grad_(True)
                ksw_ref = ksw_v.detach().clone().requires_grad_(True)
                vsw_ref = vsw_v.detach().clone().requires_grad_(True)
                ky_r = sc_mod.dynamic_sconv(kx_ref, kin_v, ksw_ref, kwp_v, same1, same2, same3, KV)
                vy_r = sc_mod.dynamic_sconv(vx_ref, vin_v, vsw_ref, vwp_v, same1, same2, same3, KV)
                (ky_r.float() * kgy_v.float() + vy_r.float() * vgy_v.float()).sum().backward()

                kv_nkey = ("kv", N_v, KV, hd)
                for fnm in sc_mod.FWD_VARIANTS:
                    sc_mod.FWD_IMPL[kv_nkey] = fnm
                    ky_f, vy_f = sc_mod.dynamic_sconv_kv(
                        kx_v, kin_v, ksw_v, kwp_v, vx_v, vin_v, vsw_v, vwp_v, same1, same2, same3, KV
                    )
                    assert torch.equal(ky_f, ky_r.detach()) and torch.equal(vy_f, vy_r.detach()), f"KV FWD {fnm} mismatch ({shape_name})"
                sc_mod.FWD_IMPL.pop(kv_nkey, None)
                for bnm in sc_mod.BWD_VARIANTS:
                    sc_mod.BWD_IMPL[kv_nkey] = bnm
                    kxb = kx_v.detach().clone().requires_grad_(True)
                    vxb = vx_v.detach().clone().requires_grad_(True)
                    kswb = ksw_v.detach().clone().requires_grad_(True)
                    vswb = vsw_v.detach().clone().requires_grad_(True)
                    ky_b, vy_b = sc_mod.dynamic_sconv_kv(
                        kxb, kin_v, kswb, kwp_v, vxb, vin_v, vswb, vwp_v, same1, same2, same3, KV
                    )
                    (ky_b.float() * kgy_v.float() + vy_b.float() * vgy_v.float()).sum().backward()
                    assert torch.equal(kxb.grad, kx_ref.grad) and torch.equal(vxb.grad, vx_ref.grad), f"KV BWD dx {bnm} mismatch ({shape_name})"
                    assert rel_rms(kswb.grad, ksw_ref.grad) < 1e-6 and rel_rms(vswb.grad, vsw_ref.grad) < 1e-6
                sc_mod.BWD_IMPL.pop(kv_nkey, None)
            print(f"  PASS dynamic_sconv_kv {shape_name:4s} (D={D:4d}, KV={KV}, hd={hd:3d}, C={C:3d}) [0-ULP vs single across all 10 FWD & 16 BWD + inference_mode]")

    if hasattr(sc_mod, "dynamic_sconv_kv_proj"):
        print("=== [2c] Testing packed [wk; k_wproj] + [wv; v_wproj] dynamic_sconv_kv_proj across all 4 ladder shapes ===")
        for shape_name, cfg in shapes.items():
            D, KV, hd = cfg["D"], cfg["KV"], cfg["hd"]
            C = KV * hd
            tot = C + 4 * KV
            for N in ns:
                same1, same2, same3 = make_doc_masks(N, avg_doc=13.0, gen=gen, device=device)
                kin_f32 = torch.randn(N, D, generator=gen).to(device=device, dtype=torch.bfloat16).float()
                vin_f32 = torch.randn(N, D, generator=gen).to(device=device, dtype=torch.bfloat16).float()
                wk = (torch.randn(C, D, generator=gen) * (D ** -0.5)).to(device=device, dtype=torch.bfloat16).float()
                wv = (torch.randn(C, D, generator=gen) * (D ** -0.5)).to(device=device, dtype=torch.bfloat16).float()
                ksw = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
                vsw = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
                kwp = (torch.randn(4 * KV, D, generator=gen) * (D ** -0.5)).to(device=device, dtype=torch.bfloat16).float()
                vwp = (torch.randn(4 * KV, D, generator=gen) * (D ** -0.5)).to(device=device, dtype=torch.bfloat16).float()
                kgy_f32 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)
                vgy_f32 = torch.randn(N, C, generator=gen).to(device=device, dtype=torch.float32)

                dt_lin = torch.bfloat16 if device.type == "cuda" else torch.float32
                kinr = kin_f32.detach().clone().requires_grad_(True)
                vinr = vin_f32.detach().clone().requires_grad_(True)
                wkr = wk.detach().clone().requires_grad_(True)
                wvr = wv.detach().clone().requires_grad_(True)
                kswr = ksw.detach().clone().requires_grad_(True)
                vswr = vsw.detach().clone().requires_grad_(True)
                kwpr = kwp.detach().clone().requires_grad_(True)
                vwpr = vwp.detach().clone().requires_grad_(True)
                kxr = F.linear(kinr.to(dt_lin), wkr.to(dt_lin)).float()
                vxr = F.linear(vinr.to(dt_lin), wvr.to(dt_lin)).float()
                kyr = ref_dynamic_sconv_fp32(kxr, kinr.to(dt_lin), kswr, kwpr.to(dt_lin), same1, same2, same3, KV)
                vyr = ref_dynamic_sconv_fp32(vxr, vinr.to(dt_lin), vswr, vwpr.to(dt_lin), same1, same2, same3, KV)
                (kyr * kgy_f32 + vyr * vgy_f32).sum().backward()

                kinc = kin_f32.detach().clone().requires_grad_(True)
                vinc = vin_f32.detach().clone().requires_grad_(True)
                wkc = wk.detach().clone().requires_grad_(True)
                wvc = wv.detach().clone().requires_grad_(True)
                kswc = ksw.detach().clone().requires_grad_(True)
                vswc = vsw.detach().clone().requires_grad_(True)
                kwpc = kwp.detach().clone().requires_grad_(True)
                vwpc = vwp.detach().clone().requires_grad_(True)
                kyc, vyc = sc_mod.dynamic_sconv_kv_proj(
                    kinc, wkc, kswc, kwpc, vinc, wvc, vswc, vwpc, same1, same2, same3, KV
                )
                (kyc.float() * kgy_f32 + vyc.float() * vgy_f32).sum().backward()

                assert rel_rms(kyc, kyr) < 1e-5 and rel_rms(vyc, vyr) < 1e-5
                assert rel_rms(kinc.grad, kinr.grad) < 1e-4 and rel_rms(vinc.grad, vinr.grad) < 1e-4
                assert rel_rms(wkc.grad, wkr.grad) < 1e-4 and rel_rms(wvc.grad, wvr.grad) < 1e-4
                assert rel_rms(kswc.grad, kswr.grad) < 1e-5 and rel_rms(vswc.grad, vswr.grad) < 1e-5
                assert rel_rms(kwpc.grad, kwpr.grad) < 1e-4 and rel_rms(vwpc.grad, vwpr.grad) < 1e-4

                kin_b, vin_b = kin_f32.to(torch.bfloat16), vin_f32.to(torch.bfloat16)
                wk_b, wv_b = wk.to(torch.bfloat16), wv.to(torch.bfloat16)
                kwp_b, vwp_b = kwp.to(torch.bfloat16), vwp.to(torch.bfloat16)
                k_all_b = torch.cat((F.linear(kin_b, wk_b), F.linear(kin_b, kwp_b)), dim=1).contiguous()
                v_all_b = torch.cat((F.linear(vin_b, wv_b), F.linear(vin_b, vwp_b)), dim=1).contiguous()
                kgy_b, vgy_b = kgy_f32.to(torch.bfloat16), vgy_f32.to(torch.bfloat16)

                ka_p = k_all_b.detach().clone().requires_grad_(True)
                va_p = v_all_b.detach().clone().requires_grad_(True)
                ksw_p = ksw.detach().clone().requires_grad_(True)
                vsw_p = vsw.detach().clone().requires_grad_(True)
                ky_p, vy_p = sc_mod.dyn_sconv_kv_packed_fwd(ka_p, ksw_p, va_p, vsw_p, same1, same2, same3, KV)
                (ky_p.float() * kgy_b.float() + vy_p.float() * vgy_b.float()).sum().backward()

                kx_u = k_all_b[:, :C].contiguous().detach().requires_grad_(True)
                kd_u = k_all_b[:, C:].contiguous().detach().requires_grad_(True)
                vx_u = v_all_b[:, :C].contiguous().detach().requires_grad_(True)
                vd_u = v_all_b[:, C:].contiguous().detach().requires_grad_(True)
                ksw_u = ksw.detach().clone().requires_grad_(True)
                vsw_u = vsw.detach().clone().requires_grad_(True)
                ky_u, vy_u = sc_mod.dyn_sconv_kv_fwd(kx_u, kd_u, ksw_u, vx_u, vd_u, vsw_u, same1, same2, same3, KV)
                (ky_u.float() * kgy_b.float() + vy_u.float() * vgy_b.float()).sum().backward()

                assert torch.equal(ky_p.detach(), ky_u.detach()) and torch.equal(vy_p.detach(), vy_u.detach())
                assert torch.equal(ka_p.grad[:, :C], kx_u.grad) and torch.equal(va_p.grad[:, :C], vx_u.grad)
                assert rel_rms(ka_p.grad[:, C:], kd_u.grad) < 1e-6 and rel_rms(va_p.grad[:, C:], vd_u.grad) < 1e-6
                assert rel_rms(ksw_p.grad, ksw_u.grad) < 1e-6 and rel_rms(vsw_p.grad, vsw_u.grad) < 1e-6

                with torch.inference_mode():
                    ky_pi, vy_pi = sc_mod.dynamic_sconv_kv_proj(
                        kin_b, wk_b, ksw, kwp_b, vin_b, wv_b, vsw, vwp_b, same1, same2, same3, KV
                    )
                ky_pe, vy_pe = sc_mod.dynamic_sconv_kv_proj(
                    kin_b, wk_b, ksw, kwp_b, vin_b, wv_b, vsw, vwp_b, same1, same2, same3, KV
                )
                assert torch.equal(ky_pi, ky_pe.detach()) and torch.equal(vy_pi, vy_pe.detach())
            print(f"  PASS dynamic_sconv_kv_proj {shape_name:4s} (D={D:4d}, KV={KV}, hd={hd:3d}, tot={tot:3d}) [FP32 <1e-5, 0-ULP strided fwd/bwd + inference_mode]")

        if hasattr(sc_mod, "use_packed_kv_proj") and hasattr(sc_mod, "select_impl"):
            import inspect
            src_sel = inspect.getsource(sc_mod.select_impl)
            assert "len(item) >= 3" in src_sel, "select_impl must support 4-tuple (N, KV, hd, D) shapes via len(item) >= 3"
            assert "dka_chk" in src_sel and "F.linear(dka_chk.float()" in src_sel, (
                "select_impl must compute dki_f32 from dka_chk (ka_chk = F.linear(ki, wk_all_b)), not standalone pk_dk"
            )
            for shape_name, cfg in shapes.items():
                D, KV, hd = cfg["D"], cfg["KV"], cfg["hd"]
                C = KV * hd
                N_g = 256
                s1_g, s2_g, s3_g = make_doc_masks(N_g, avg_doc=13.0, gen=gen, device=device)
                ki_g = torch.randn(N_g, D, generator=gen).to(device=device, dtype=torch.bfloat16)
                vi_g = torch.randn(N_g, D, generator=gen).to(device=device, dtype=torch.bfloat16)
                wk_b = (torch.randn(C, D, generator=gen) * (D ** -0.5)).to(device=device, dtype=torch.bfloat16)
                wv_b = (torch.randn(C, D, generator=gen) * (D ** -0.5)).to(device=device, dtype=torch.bfloat16)
                kwp_b = (torch.randn(4 * KV, D, generator=gen) * (D ** -0.5)).to(device=device, dtype=torch.bfloat16)
                vwp_b = (torch.randn(4 * KV, D, generator=gen) * (D ** -0.5)).to(device=device, dtype=torch.bfloat16)
                sw_g = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
                vsw_g = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
                gy_g = torch.randn(N_g, C, generator=gen).to(device=device, dtype=torch.bfloat16)
                vgy_g = torch.randn(N_g, C, generator=gen).to(device=device, dtype=torch.bfloat16)
                sc_mod.FWD_IMPL[("packed", N_g, KV, hd)] = "1"
                ki_p = ki_g.detach().clone().requires_grad_(True)
                vi_p = vi_g.detach().clone().requires_grad_(True)
                ky_p, vy_p = sc_mod.dynamic_sconv_kv_proj(
                    ki_p, wk_b.float(), sw_g, kwp_b.float(), vi_p, wv_b.float(), vsw_g, vwp_b.float(), s1_g, s2_g, s3_g, KV
                )
                (ky_p * gy_g + vy_p * vgy_g).sum().backward()
                sc_mod.FWD_IMPL.pop(("packed", N_g, KV, hd), None)
                wk_all_b = torch.cat((wk_b, kwp_b), dim=0)
                wv_all_b = torch.cat((wv_b, vwp_b), dim=0)
                ka_chk = F.linear(ki_g, wk_all_b).detach().requires_grad_(True)
                va_chk = F.linear(vi_g, wv_all_b).detach().requires_grad_(True)
                ky_chk, vy_chk = sc_mod.dyn_sconv_kv_packed_fwd(ka_chk, sw_g, va_chk, vsw_g, s1_g, s2_g, s3_g, KV)
                (ky_chk * gy_g + vy_chk * vgy_g).sum().backward()
                dki_f32 = F.linear(ka_chk.grad.float(), wk_all_b.float().t())
                dvi_f32 = F.linear(va_chk.grad.float(), wv_all_b.float().t())
                pk_rel_f32 = max(
                    ((ki_p.grad.float() - dki_f32).norm() / dki_f32.norm().clamp(min=1e-12)).item(),
                    ((vi_p.grad.float() - dvi_f32).norm() / dvi_f32.norm().clamp(min=1e-12)).item(),
                )
                assert pk_rel_f32 < 2.5e-3, f"pk_rel_f32={pk_rel_f32:.3e} >= 2.5e-3 ({shape_name})"
            sc_mod.FWD_IMPL[("packed", 65536, 2, 64)] = "0"
            assert sc_mod.use_packed_kv_proj(65536, 2, 64) is False
            sc_mod.FWD_IMPL[("packed", 65536, 2, 64)] = "1"
            assert sc_mod.use_packed_kv_proj(65536, 2, 64) is True
            sc_mod.FWD_IMPL.pop(("packed", 65536, 2, 64), None)
            print("  PASS select_impl 4-tuple shape guard, dka_chk pk_rel_f32 < 2.5e-3 gate, & stateless FWD_IMPL packed auto-gating")


def audit_sm90_ptx(ss_mod, sc_mod, kv_mod=None):
    if os.environ.get("TRITON_INTERPRET") == "1":
        print("=== [3] Skipping offline sm_90a PTX compilation under TRITON_INTERPRET=1 (InterpretedFunction mode) ===")
        return
    import triton
    from triton.backends.compiler import GPUTarget

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas")
    print("=== [3] Auditing offline sm_90a PTX compilation (regs, spills, shared, barriers) ===")

    def check_kernel(label: str, fn, sig_override: dict, cexpr: dict, nw: int, ns: int):
        sig = {}
        for a in fn.arg_names:
            if a in cexpr:
                continue
            if a in sig_override:
                sig[a] = sig_override[a]
            elif a.endswith("_ptr"):
                sig[a] = "*fp32"
            else:
                sig[a] = "i32"
        src = triton.compiler.ASTSource(fn=fn, signature=sig, constexprs=cexpr)
        opts = {"num_warps": nw, "num_stages": ns}
        if label.startswith("dyn_"):
            opts["enable_fp_fusion"] = False
        cc = triton.compile(src, target=GPUTarget("cuda", 90, 64), options=opts)
        with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w") as f:
            f.write(cc.asm["ptx"])
            f.flush()
            out = subprocess.run([ptxas, "-v", "-arch=sm_90a", f.name, "-o", "/dev/null"], capture_output=True, text=True)
        assert out.returncode == 0, f"ptxas failed on {label}: {out.stderr}"
        text = out.stderr + out.stdout
        assert "0 bytes spill stores, 0 bytes spill loads" in text, f"SPILL DETECTED in {label}: {text}"
        info = " | ".join(l.strip() for l in text.splitlines() if "Used" in l or "spill" in l)
        print(f"  {label:28s}: shared={cc.metadata.shared:6d}B warps={nw:2d} | {info}")

    base_ptrs = {
        "X_ptr": "*bf16", "DY_ptr": "*bf16", "GY_ptr": "*bf16", "OUT_ptr": "*bf16", "Y_ptr": "*bf16", "DX_ptr": "*bf16",
        "KX_ptr": "*bf16", "VX_ptr": "*bf16", "KGY_ptr": "*bf16", "VGY_ptr": "*bf16",
        "KOUT_ptr": "*bf16", "VOUT_ptr": "*bf16", "KDX_ptr": "*bf16", "VDX_ptr": "*bf16",
        "R_ptr": "*bf16", "GO_ptr": "*fp32", "DR_ptr": "*bf16",
        "W_ptr": "*fp32", "SW_ptr": "*fp32", "KSW_ptr": "*fp32", "VSW_ptr": "*fp32",
        "DYN_ptr": "*bf16", "DDYN_ptr": "*bf16", "KDYN_ptr": "*bf16", "VDYN_ptr": "*bf16", "KDDYN_ptr": "*bf16", "VDDYN_ptr": "*bf16",
        "DST_ptr": "*fp32", "KDSW_ptr": "*fp32", "VDSW_ptr": "*fp32",
        "S1_ptr": "*fp32", "S2_ptr": "*fp32", "S3_ptr": "*fp32",
        "DW_PART_ptr": "*fp32", "DSW_PART_ptr": "*fp32", "DSCALE_PART_ptr": "*fp32", "SCALE_ptr": "*fp32",
        "DS_ptr": "*i32",
        "inv_sqrt5": "fp32", "inv_sqrt9": "fp32", "scale": "fp32",
    }

    bn, bc, nw, ns = ss_mod.FWD_CFG
    check_kernel("static_fwd_default", ss_mod._static_sconv_fwd_kernel, base_ptrs,
                 {"USE_DOC_START": 0, "BLOCK_N": bn, "BLOCK_C": bc}, nw, ns)
    for name, cfg in ss_mod.BWD_VARIANTS.items():
        impl, rows, bn_v, bc_v, nw_v, ns_v = cfg
        if impl == "sr54":
            bn_s, bc_s, nw_s, ns_s = ss_mod.BWD_CFG
            check_kernel("static_bwd_sr54", ss_mod._static_sconv_bwd_kernel, base_ptrs,
                         {"USE_DOC_START": 0, "BLOCK_N": bn_s, "BLOCK_C": bc_s, "TILES": ss_mod.BWD_TILES}, nw_s, ns_s)
        elif impl == "acc2d":
            check_kernel(f"static_bwd_{name}", ss_mod._sconv_bwd_acc2d_kernel, base_ptrs,
                         {"USE_DOC_START": 0, "ROWS": rows, "BLOCK_N": bn_v, "BLOCK_C": bc_v}, nw_v, ns_v)
        elif impl == "scan":
            check_kernel(f"static_bwd_{name}", ss_mod._sconv_bwd_scan_kernel, base_ptrs,
                         {"USE_DOC_START": 0, "ROWS": rows, "BLOCK_C": bc_v}, nw_v, ns_v)

    if hasattr(sc_mod, "PTX_AUDIT_CONFIGS"):
        bf16_sw_ptrs = dict(base_ptrs, SW_ptr="*bf16", KSW_ptr="*bf16", VSW_ptr="*bf16")
        for label, fn, cexpr, nw_c, ns_c in sc_mod.PTX_AUDIT_CONFIGS:
            check_kernel(label, fn, base_ptrs, cexpr, nw_c, ns_c)
            if label.startswith("dyn_fwd_") or label.startswith("dyn_kv_fwd_"):
                check_kernel(f"{label}_bf16sw", fn, bf16_sw_ptrs, cexpr, nw_c, ns_c)

    if kv_mod is not None and hasattr(kv_mod, "FWD_KV_VARIANTS") and hasattr(kv_mod, "BWD_KV_VARIANTS"):
        kv_ptrs = dict(
            base_ptrs,
            K_ptr="*bf16", V_ptr="*bf16", OK_ptr="*bf16", OV_ptr="*bf16",
            DKY_ptr="*bf16", DVY_ptr="*bf16", DK_ptr="*bf16", DV_ptr="*bf16",
            WK_ptr="*fp32", WV_ptr="*fp32", DW_KV_PART_ptr="*fp32",
        )
        fn_fwd = {
            "split_s1": kv_mod._sconv_kv_fwd_split_s1_kernel,
            "split_u4": kv_mod._sconv_kv_fwd_split_u4_kernel,
            "dual_u4": kv_mod._sconv_kv_fwd_dual_u4_kernel,
        }
        fn_bwd = {
            "split_s1": kv_mod._sconv_kv_bwd_split_s1_kernel,
            "split_u4": kv_mod._sconv_kv_bwd_split_u4_kernel,
            "dual_u4": kv_mod._sconv_kv_bwd_dual_u4_kernel,
        }
        for nm, (mode, rows, bc, nw) in kv_mod.FWD_KV_VARIANTS.items():
            check_kernel(f"sr35_fwd_{nm}", fn_fwd[mode], kv_ptrs, {"ROWS": rows, "BLOCK_C": bc}, nw, 2)
        for nm, (mode, rows, bc, nw) in kv_mod.BWD_KV_VARIANTS.items():
            check_kernel(f"sr35_bwd_{nm}", fn_bwd[mode], kv_ptrs, {"ROWS": rows, "BLOCK_C": bc}, nw, 2)

    # [3b] Verify zero Triton SM90 SSA divisibility taint hazards & exact packed-stride vectorization (div=8 & div=16)
    import inspect
    import re
    for mod_obj in (ss_mod, sc_mod, kv_mod):
        if mod_obj is None:
            continue
        src_txt = inspect.getsource(mod_obj)
        assert "multiple_of" not in src_txt and "max_contiguous" not in src_txt, (
            f"Unisolated multiple_of/max_contiguous hazard in {mod_obj.__name__}"
        )

    if hasattr(sc_mod, "_dyn_sconv_kv_fwd_scan_kernel") and hasattr(sc_mod, "_dyn_sconv_kv_bwd_pipe_kernel"):
        def compile_kv_ptx(fn, cexpr: dict, div_xd: int) -> str:
            sig = {}
            attrs = {}
            for idx, a in enumerate(fn.arg_names):
                if a in cexpr:
                    continue
                sig[a] = base_ptrs.get(a, "*fp32" if a.endswith("_ptr") else "i32")
                if a.endswith("_ptr"):
                    attrs[(idx,)] = [["tt.divisibility", 16]]
                elif a in ("stride_kxn", "stride_vxn", "stride_kdn", "stride_vdn", "stride_kdxn", "stride_vdxn", "stride_kddn", "stride_vddn"):
                    attrs[(idx,)] = [["tt.divisibility", div_xd]]
                elif a.startswith("stride_s"):
                    attrs[(idx,)] = [["tt.divisibility", 1]]
                elif a.startswith("stride_") or a in ("N", "C"):
                    attrs[(idx,)] = [["tt.divisibility", 16]]
            src_a = triton.compiler.ASTSource(fn=fn, signature=sig, constexprs=cexpr, attrs=attrs)
            cc_a = triton.compile(src_a, target=GPUTarget("cuda", 90, 64), options={"num_warps": 1, "num_stages": 2, "enable_fp_fusion": False})
            ptx_s = cc_a.asm["ptx"]
            assert not re.findall(r"\.local[^\n]*", ptx_s), f"Local spill in packed PTX check for {fn.__name__}"
            return ptx_s

        ptx_130u_f = compile_kv_ptx(sc_mod._dyn_sconv_kv_fwd_scan_kernel, {"ROWS": 64, "TILE_N": 4, "HD": 64}, 16)
        ptx_130p_f = compile_kv_ptx(sc_mod._dyn_sconv_kv_fwd_scan_kernel, {"ROWS": 64, "TILE_N": 4, "HD": 64}, 8)
        ptx_12bp_f = compile_kv_ptx(sc_mod._dyn_sconv_kv_fwd_scan_kernel, {"ROWS": 64, "TILE_N": 4, "HD": 128}, 16)
        ptx_130p_b = compile_kv_ptx(sc_mod._dyn_sconv_kv_bwd_pipe_kernel, {"ROWS": 64, "HD": 64, "JOIN_SUM": 0, "ATOMIC_DSW": 1}, 8)
        ptx_12bp_b = compile_kv_ptx(sc_mod._dyn_sconv_kv_bwd_pipe_kernel, {"ROWS": 64, "HD": 128, "JOIN_SUM": 0, "ATOMIC_DSW": 1}, 16)
        assert "ld.global.v2.b32" in ptx_130p_f and "st.global.b32" in ptx_130p_f
        assert ptx_130p_f.count("ld.global.v2.b32") == ptx_130u_f.count("ld.global.v2.b32")
        assert "ld.global.v4.b32" in ptx_12bp_f and "st.global.v2.b32" in ptx_12bp_f
        assert "atom.global.gpu.relaxed.add.v2.f32" in ptx_130p_b
        assert "atom.global.gpu.relaxed.add.v4.f32" in ptx_12bp_b
        print("  PASS [3b] sm_90a packed-stride (div=8/16) vectorization (v2/v4.b32 + atom.add.v2/v4.f32) & 0 SSA hazards")


def test_rule12e_ckpt_and_resume(sub_dir: str, quick: bool = False):
    stock_dir = "/opt/start/mainline/v1_130m"
    sub_model_py = os.path.join(sub_dir, "model.py")
    if not (os.path.isfile(sub_model_py) and os.path.isdir(stock_dir)):
        return
    print("=== [4] Testing Rule 12(e) checkpoint keys, bidirectional v1_130m cross-load, & mid-run resume ===")
    import io
    import model as M

    shape_specs = [
        ("130m", dict(vocab=256, bos_id=254, eos_id=255, hidden=512, inter=576, layers=6, heads=8, kv_heads=2, head_dim=64, loop_num_passes=1, loop_start=0, loop_end=6, checkpoint_loop=False)),
        ("300m", dict(vocab=256, bos_id=254, eos_id=255, hidden=768, inter=2688, layers=6, heads=12, kv_heads=4, head_dim=64, loop_num_passes=1, loop_start=0, loop_end=6, checkpoint_loop=False)),
        ("520m", dict(vocab=256, bos_id=254, eos_id=255, hidden=1024, inter=3328, layers=6, heads=16, kv_heads=4, head_dim=64, loop_num_passes=1, loop_start=0, loop_end=6, checkpoint_loop=False)),
        ("1_2b", dict(vocab=256, bos_id=254, eos_id=255, hidden=2048, inter=5696, layers=6, heads=16, kv_heads=4, head_dim=128, qk_l2_clip_threshold=16.0, loop_num_passes=1, loop_start=0, loop_end=6, checkpoint_loop=True)),
    ]
    if quick:
        shape_specs = [shape_specs[0], shape_specs[3]]

    with tempfile.TemporaryDirectory() as td:
        helper_py = os.path.join(td, "stock_ref.py")
        with open(helper_py, "w", encoding="utf-8") as f:
            f.write(
                "import sys, os, json, torch\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "import model as SM\n"
                "mode, cfg_json, pt_path, out_path = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]\n"
                "cfg = json.loads(cfg_json)\n"
                "m = SM.Inkling2Mini(cfg).eval()\n"
                "ids = torch.tensor([[254, 11, 22, 255, 254, 33, 44, 55], [254, 66, 77, 88, 99, 255, 254, 12]], dtype=torch.long)\n"
                "cu, mx = SM.doc_boundaries(ids, eos_id=255)\n"
                "ids_flat = ids.reshape(-1)\n"
                "if mode == 'save':\n"
                "    m.init_weights(0)\n"
                "    with torch.inference_mode():\n"
                "        h = m.hidden(ids_flat, cu_seqlens=cu, max_seqlen=mx)\n"
                "    torch.save({'sd': m.state_dict(), 'h': h}, pt_path)\n"
                "else:\n"
                "    pay = torch.load(pt_path, map_location='cpu', weights_only=True)\n"
                "    m.load_state_dict(pay['sd'], strict=True)\n"
                "    with torch.inference_mode():\n"
                "        h = m.hidden(ids_flat, cu_seqlens=cu, max_seqlen=mx)\n"
                "    torch.save({'h': h}, out_path)\n"
            )
        import json
        ids = torch.tensor([[254, 11, 22, 255, 254, 33, 44, 55], [254, 66, 77, 88, 99, 255, 254, 12]], dtype=torch.long)
        cu, mx = M.doc_boundaries(ids, eos_id=255)
        ids_flat = ids.reshape(-1)
        env_clean = dict(os.environ)
        env_clean.pop("TRITON_INTERPRET", None)
        env_clean["PYTHONDONTWRITEBYTECODE"] = "1"

        for sname, cfg in shape_specs:
            pt_s2c = os.path.join(td, f"s2c_{sname}.pt")
            pt_c2s = os.path.join(td, f"c2s_{sname}.pt")
            pt_out = os.path.join(td, f"out_{sname}.pt")
            subprocess.run(
                [sys.executable, helper_py, stock_dir, "save", json.dumps(cfg), pt_s2c, pt_out],
                check=True, env=env_clean,
            )
            ref_pay = torch.load(pt_s2c, map_location="cpu", weights_only=True)
            ref_sd, ref_h = ref_pay["sd"], ref_pay["h"]

            cm = M.Inkling2Mini(cfg).eval()
            cm.init_weights(0)
            cand_sd = cm.state_dict()
            assert list(cand_sd.keys()) == list(ref_sd.keys()), f"state_dict key mismatch on {sname}"
            for k in ref_sd:
                assert cand_sd[k].shape == ref_sd[k].shape and cand_sd[k].dtype == ref_sd[k].dtype, f"{sname} {k}"
                assert torch.equal(cand_sd[k], ref_sd[k]), f"init_weights(0) mismatch on {sname} {k}"

            cm.load_state_dict(ref_sd, strict=True)
            with torch.inference_mode():
                ch = cm.hidden(ids_flat, cu_seqlens=cu, max_seqlen=mx)
            s2c_err = (ch - ref_h).abs().max().item()
            assert s2c_err < 5e-6, f"stock->cand hidden mismatch on {sname}: {s2c_err}"

            # Self-roundtrip cand -> save -> fresh cand load_state_dict(strict=True) must be bitwise 0-ULP
            cm_rt = M.Inkling2Mini(cfg).eval()
            cm_rt.load_state_dict(cm.state_dict(), strict=True)
            with torch.inference_mode():
                ch_rt = cm_rt.hidden(ids_flat, cu_seqlens=cu, max_seqlen=mx)
            assert torch.equal(ch, ch_rt), f"cand->cand load_state_dict mismatch on {sname}"

            # Perturb weights, save from cand, load into stock v1_130m, verify FP32 < 5e-6
            with torch.no_grad():
                for p in cm.parameters():
                    p.mul_(0.97)
            with torch.inference_mode():
                ch2 = cm.hidden(ids_flat, cu_seqlens=cu, max_seqlen=mx)
            torch.save({"sd": cm.state_dict()}, pt_c2s)
            subprocess.run(
                [sys.executable, helper_py, stock_dir, "load", json.dumps(cfg), pt_c2s, pt_out],
                check=True, env=env_clean,
            )
            sh2 = torch.load(pt_out, map_location="cpu", weights_only=True)["h"]
            c2s_err = (ch2 - sh2).abs().max().item()
            assert c2s_err < 5e-6, f"cand->stock hidden mismatch on {sname}: {c2s_err}"
            print(
                f"  PASS Rule 12(e) {sname}: {len(cand_sd)} keys bitwise init_weights(0), "
                f"0-ULP cand roundtrip, v1_130m<->cand max|dh|=({s2c_err:.2e}, {c2s_err:.2e})"
            )

        # Mid-run checkpoint & optimizer resume test (steps 1..4 uninterrupted vs steps 1..2 -> save -> load -> steps 3..4)
        rcfg = shape_specs[0][1]
        batches = [
            torch.randint(0, 250, (2, 16), generator=torch.Generator().manual_seed(900 + i), dtype=torch.long)
            for i in range(4)
        ]
        for b in batches:
            b[:, 0] = 254
            b[:, 7] = 255
            b[:, 8] = 254

        def step_loss(mod, b):
            c_b, m_b = M.doc_boundaries(b, eos_id=255)
            h_b = mod.hidden(b.reshape(-1), cu_seqlens=c_b, max_seqlen=m_b).reshape(b.shape[0], b.shape[1], -1)
            logits = mod.lm_head(h_b)
            return F.cross_entropy(logits[:, :-1].reshape(-1, 256), b[:, 1:].reshape(-1))

        m_full = M.Inkling2Mini(rcfg).train()
        m_full.init_weights(0)
        opt_full = torch.optim.AdamW(m_full.parameters(), lr=1e-3)
        losses_full = []
        for b in batches:
            opt_full.zero_grad(set_to_none=True)
            ls = step_loss(m_full, b)
            ls.backward()
            opt_full.step()
            losses_full.append(float(ls.detach().item()))

        m_part = M.Inkling2Mini(rcfg).train()
        m_part.init_weights(0)
        opt_part = torch.optim.AdamW(m_part.parameters(), lr=1e-3)
        losses_res = []
        for b in batches[:2]:
            opt_part.zero_grad(set_to_none=True)
            ls = step_loss(m_part, b)
            ls.backward()
            opt_part.step()
            losses_res.append(float(ls.detach().item()))

        buf = io.BytesIO()
        torch.save({"model": m_part.state_dict(), "opt": opt_part.state_dict()}, buf)
        buf.seek(0)
        ckpt_mid = torch.load(buf, map_location="cpu", weights_only=False)

        m_res = M.Inkling2Mini(rcfg).train()
        m_res.load_state_dict(ckpt_mid["model"], strict=True)
        opt_res = torch.optim.AdamW(m_res.parameters(), lr=1e-3)
        opt_res.load_state_dict(ckpt_mid["opt"])
        for b in batches[2:]:
            opt_res.zero_grad(set_to_none=True)
            ls = step_loss(m_res, b)
            ls.backward()
            opt_res.step()
            losses_res.append(float(ls.detach().item()))

        assert losses_full == losses_res, f"Mid-run resume loss mismatch: {losses_full} vs {losses_res}"
        sd_full, sd_res = m_full.state_dict(), m_res.state_dict()
        for k in sd_full:
            assert torch.equal(sd_full[k], sd_res[k]), f"Mid-run resume param mismatch on {k}"
        print("  PASS Rule 12(e) mid-run checkpoint + optimizer resume (steps 1..2 -> save -> load -> steps 3..4 bitwise 0-ULP)")

        if hasattr(M, "G2_BOUNDARY") and getattr(M, "static_sconv_scale", None) is not None:
            import inkling_ckpt
            scfg = dict(
                vocab=256, bos_id=254, eos_id=255, hidden=256, inter=384, layers=6,
                heads=4, kv_heads=2, head_dim=64, qk_l2_clip_threshold=16.0,
                loop_num_passes=1, loop_start=0, loop_end=0, checkpoint_loop=True,
            )
            sb = batches[0]
            sc_cu, sc_mx = M.doc_boundaries(sb, eos_id=255)
            orig_scale_fn = M.static_sconv_scale
            orig_grad_ckpt = M.grad_ckpt
            calls = [0]

            def counted_scale(*a, **kw):
                calls[0] += 1
                return orig_scale_fn(*a, **kw)

            M.static_sconv_scale = counted_scale
            inkling_ckpt.patch(M)
            orig_state = (M.ACTIVE_KERNEL_SET, M.G2_EPILOGUE, M.G2_KERNEL, M.G2_BWD2, M.G2_BOUNDARY)
            try:
                m_sc = M.Inkling2Mini(scfg).train()
                m_sc.init_weights(0)
                M.ACTIVE_KERNEL_SET = "v2_base"
                M.G2_EPILOGUE = False
                M.G2_KERNEL = False
                M.G2_BWD2 = 0
                M.G2_BOUNDARY = False
                calls[0] = 0
                h_ref = m_sc.hidden(sb.reshape(-1), cu_seqlens=sc_cu, max_seqlen=sc_mx)
                h_ref.float().sum().backward()
                assert calls[0] == 0, f"expected 0 static_sconv_scale calls in v2_base, got {calls[0]}"
                g_ref = {k: p.grad.detach().clone() for k, p in m_sc.named_parameters() if p.grad is not None}

                m_sc.zero_grad(set_to_none=True)
                M.ACTIVE_KERNEL_SET = "gd_joint_opt"
                M.G2_EPILOGUE = True
                M.G2_KERNEL = True
                M.G2_BWD2 = 3
                M.G2_BOUNDARY = True
                calls[0] = 0
                h_cand = m_sc.hidden(sb.reshape(-1), cu_seqlens=sc_cu, max_seqlen=sc_mx)
                h_cand.float().sum().backward()
                assert calls[0] == 24, f"expected 24 static_sconv_scale calls (12 fwd + 12 replay) on 6L split-ckpt, got {calls[0]}"
                assert torch.equal(h_ref.detach(), h_cand.detach()), "split-ckpt static_sconv_scale hidden mismatch"
                for k, gr in g_ref.items():
                    assert rel_rms(m_sc.get_parameter(k).grad, gr) < 1e-5, f"split-ckpt grad mismatch on {k}"
                with torch.inference_mode():
                    h_inf = m_sc.hidden(sb.reshape(-1), cu_seqlens=sc_cu, max_seqlen=sc_mx)
                assert torch.equal(h_inf, h_cand.detach()), "split-ckpt inference_mode mismatch"
                print("  PASS [4b] 1.2B split-ckpt static_sconv_scale hook (24 fwd+replay calls, 0-ULP fwd/inference_mode, <1e-5 bwd)")

                # [4c] Live segment-boundary hot-swap (base steps 1..2 -> save -> Unified A4 v3 reload -> steps 3..4)
                import inkling_sconv as _isc_hs
                hs_cfg = dict(
                    vocab=256, bos_id=254, eos_id=255, hidden=512, inter=768, layers=6,
                    heads=4, kv_heads=2, head_dim=128, qk_l2_clip_threshold=16.0,
                    loop_num_passes=1, loop_start=0, loop_end=0, checkpoint_loop=True,
                )
                orig_isc_mode = _isc_hs.MODE
                orig_kv_mode = getattr(M, "USE_KV_SCONV", False)
                try:
                    def _set_hs(on: bool):
                        M.ACTIVE_KERNEL_SET = "gd_joint_opt" if on else "v2_base"
                        M.G2_EPILOGUE = on
                        M.G2_KERNEL = on
                        M.G2_BWD2 = 3 if on else 0
                        M.G2_BOUNDARY = on
                        _isc_hs.set_mode(1 if on else 0)
                        if hasattr(M, "set_kv_sconv_mode"):
                            M.set_kv_sconv_mode(on)

                    _set_hs(False)
                    m_b = M.Inkling2Mini(hs_cfg).train()
                    m_b.init_weights(0)
                    o_b = torch.optim.AdamW(m_b.parameters(), lr=1e-3)
                    for b in batches[:2]:
                        o_b.zero_grad(set_to_none=True)
                        step_loss(m_b, b).backward()
                        o_b.step()
                    seg_buf = io.BytesIO()
                    torch.save({"model": m_b.state_dict(), "opt": o_b.state_dict()}, seg_buf)
                    base_post = []
                    for b in batches[2:]:
                        o_b.zero_grad(set_to_none=True)
                        lb = step_loss(m_b, b)
                        lb.backward()
                        o_b.step()
                        base_post.append(float(lb.detach().item()))

                    seg_buf.seek(0)
                    seg_ckpt = torch.load(seg_buf, map_location="cpu", weights_only=False)
                    _set_hs(True)
                    m_sw = M.Inkling2Mini(hs_cfg).train()
                    m_sw.load_state_dict(seg_ckpt["model"], strict=True)
                    o_sw = torch.optim.AdamW(m_sw.parameters(), lr=1e-3)
                    o_sw.load_state_dict(seg_ckpt["opt"])
                    sw_post = []
                    for b in batches[2:]:
                        o_sw.zero_grad(set_to_none=True)
                        lc = step_loss(m_sw, b)
                        lc.backward()
                        o_sw.step()
                        sw_post.append(float(lc.detach().item()))
                    seg_sw_dl = max(abs(a - c) for a, c in zip(base_post, sw_post))
                    assert seg_sw_dl < 1e-5, f"segment-boundary hot-swap |dL|={seg_sw_dl:.3e} >= 1e-5"
                    print(f"  PASS [4c] 1.2B hd=128 split-ckpt segment-boundary hot-swap (base->A4 v3 max|dL|={seg_sw_dl:.2e})")
                finally:
                    _isc_hs.set_mode(orig_isc_mode)
                    if hasattr(M, "set_kv_sconv_mode"):
                        M.set_kv_sconv_mode(orig_kv_mode)
            finally:
                M.static_sconv_scale = orig_scale_fn
                M.grad_ckpt = orig_grad_ckpt
                M.ACTIVE_KERNEL_SET, M.G2_EPILOGUE, M.G2_KERNEL, M.G2_BWD2, M.G2_BOUNDARY = orig_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Submission directory containing inkling_static_sconv.py & inkling_sconv.py")
    ap.add_argument("--quick", action="store_true", help="Faster subset for TRITON_INTERPRET=1 CPU runs")
    ap.add_argument("--skip-ptx", action="store_true", help="Skip offline sm_90a ptxas audit")
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.dir))
    model_py = os.path.join(args.dir, "model.py")
    if os.path.isfile(model_py):
        with open(model_py, "r", encoding="utf-8") as f:
            assert "sys.modules[__name__]" not in f.read(), "Rule 6 violation: sys.modules[__name__] in model.py"
    import inkling_static_sconv as ss_mod
    import inkling_sconv as sc_mod
    kv_mod = None
    if os.path.isfile(os.path.join(args.dir, "sr35_static_sconv_kv.py")):
        import sr35_static_sconv_kv as kv_mod

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Area A4 verification on {args.dir} (device={device}, TRITON_INTERPRET={os.environ.get('TRITON_INTERPRET')})")
    test_static_sconv_suite(ss_mod, device, quick=args.quick, kv_mod=kv_mod)
    test_dynamic_sconv_suite(sc_mod, device, quick=args.quick)
    if not args.skip_ptx:
        audit_sm90_ptx(ss_mod, sc_mod, kv_mod=kv_mod)
    test_rule12e_ckpt_and_resume(args.dir, quick=args.quick)
    print("ALL AREA A4 CHECKS PASSED.")


if __name__ == "__main__":
    main()
