#!/usr/bin/env python3
"""End-to-end TRITON_INTERPRET=1 verification of Unified Wave-2 Area A4 v5 (Parts A + B + C)."""
import os
import sys

os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "a4-joint-v5-merge"))

import torch
import torch.nn.functional as F

import inkling_static_sconv
import inkling_sconv
import sr35_static_sconv_kv
import model as M


def test_part_c_wave2_packed_interpret() -> None:
    torch.manual_seed(20261205)
    for N, C, D in ((19, 64, 128), (33, 128, 256)):
        seg = torch.zeros(N, dtype=torch.int32)
        seg[N // 2 :] = 1
        s1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1)
        s2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1)
        s3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1)

        # FP32 exact parity: static_sconv_kv_proj (packed=ON) vs 2x static_sconv_ref
        x0 = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
        wk0 = (torch.randn(C, D, dtype=torch.float32) * 0.1).requires_grad_(True)
        wv0 = (torch.randn(C, D, dtype=torch.float32) * 0.1).requires_grad_(True)
        kw0 = (torch.randn(4, 1, C, dtype=torch.float32) * 0.2).requires_grad_(True)
        vw0 = (torch.randn(4, 1, C, dtype=torch.float32) * 0.2).requires_grad_(True)
        gk = torch.randn(N, C, dtype=torch.float32)
        gv = torch.randn(N, C, dtype=torch.float32)

        ok_ref = inkling_static_sconv.static_sconv_ref(F.linear(x0, wk0), kw0, s1, s2, s3)
        ov_ref = inkling_static_sconv.static_sconv_ref(F.linear(x0, wv0), vw0, s1, s2, s3)
        torch.autograd.backward((ok_ref, ov_ref), (gk, gv))

        x1 = x0.detach().clone().requires_grad_(True)
        wk1 = wk0.detach().clone().requires_grad_(True)
        wv1 = wv0.detach().clone().requires_grad_(True)
        kw1 = kw0.detach().clone().requires_grad_(True)
        vw1 = vw0.detach().clone().requires_grad_(True)
        ok_pk, ov_pk = sr35_static_sconv_kv.static_sconv_kv_proj(x1, x1, wk1, kw1, wv1, vw1, s1, s2, s3)
        torch.autograd.backward((ok_pk, ov_pk), (gk, gv))

        fwd_err = max((ok_pk - ok_ref).abs().max().item(), (ov_pk - ov_ref).abs().max().item())
        dx_err = (x1.grad - x0.grad).abs().max().item()
        dw_lin_err = max((wk1.grad - wk0.grad).abs().max().item(), (wv1.grad - wv0.grad).abs().max().item())
        dw_sc_err = max((kw1.grad - kw0.grad).abs().max().item(), (vw1.grad - vw0.grad).abs().max().item())
        assert fwd_err < 1e-6, f"Part C fwd_err={fwd_err}"
        assert dx_err < 5e-6, f"Part C dx_err={dx_err}"
        assert dw_lin_err < 5e-6, f"Part C dw_lin_err={dw_lin_err}"
        assert dw_sc_err < 5e-6, f"Part C dw_sc_err={dw_sc_err}"

        # BF16 0-ULP forward + inference_mode check
        xb = x0.detach().to(torch.bfloat16)
        wkb = wk0.detach()
        wvb = wv0.detach()
        kwb = kw0.detach()
        vwb = vw0.detach()
        with torch.inference_mode():
            ok_inf, ov_inf = sr35_static_sconv_kv.static_sconv_kv_proj(xb, xb, wkb, kwb, wvb, vwb, s1, s2, s3)
        ok_def, ov_def = sr35_static_sconv_kv.static_sconv_kv_proj(xb, xb, wkb, kwb, wvb, vwb, s1, s2, s3)
        assert sr35_static_sconv_kv.bf16_ulp_max(ok_inf, ok_def) == 0
        assert sr35_static_sconv_kv.bf16_ulp_max(ov_inf, ov_def) == 0
    print("[PASS] Part C Wave-2 static_sconv_kv_proj (packed=ON) TRITON_INTERPRET=1 FP32 + BF16 + inference_mode OK")


def test_unified_model_wave2_v5() -> None:
    torch.manual_seed(42)
    cfg = dict(M.CONFIG)
    cfg.update(vocab=256, bos_id=254, eos_id=255, hidden=128, inter=256, layers=6, loop_start=0, loop_end=6, heads=4, kv_heads=2, head_dim=32)
    net = M.Inkling2Mini(cfg).to(torch.float32)
    net.act_ckpt = "split"

    ids = torch.randint(0, 250, (2, 16), dtype=torch.long)
    ids[0, 7] = 255
    ids[1, 12] = 255
    cu, mx = M.doc_boundaries(ids, eos_id=255)
    ids_flat = ids.reshape(-1)
    gy = torch.randn(32, 128, dtype=torch.float32)

    # Reference pre-A4 stack
    M.configure_kernel_set("v2_base")
    inkling_static_sconv.RES_FWD_IMPL.clear()
    net.zero_grad(set_to_none=True)
    h_ref = net.hidden(ids_flat, cu_seqlens=cu, max_seqlen=mx)
    (h_ref * gy).sum().backward()
    grads_ref = {k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None}

    # Unified Wave-2 v5 stack (Part A u4_r64_c256w2 + scale3 + Part B packed=ON + Part C Wave-2 packed=ON)
    M.configure_kernel_set("gd_joint_opt")
    M.G2_EPILOGUE = True
    M.G2_KERNEL = True
    M.G2_BWD2 = 3
    M.G2_BOUNDARY = True
    inkling_static_sconv.RES_FWD_IMPL[128] = "u4_r64_c128w4"
    inkling_static_sconv.RES3_BWD_IMPL[128] = "r128_c128w1"
    inkling_sconv.set_mode(1)
    inkling_sconv.USE_PACKED_KV_PROJ = True
    sr35_static_sconv_kv.USE_PACKED_KV_PROJ = True
    M.set_kv_sconv_mode(True)

    net.zero_grad(set_to_none=True)
    h_v5 = net.hidden(ids_flat, cu_seqlens=cu, max_seqlen=mx)
    (h_v5 * gy).sum().backward()

    max_h = (h_v5 - h_ref).abs().max().item()
    max_g = max((net.get_parameter(k).grad - g0).abs().max().item() for k, g0 in grads_ref.items())
    assert max_h < 2e-5, f"Unified v5 split-ckpt max |dHidden|={max_h}"
    assert max_g < 1e-4, f"Unified v5 split-ckpt max |dGrad|={max_g}"

    with torch.inference_mode():
        h_inf = net.hidden(ids_flat, cu_seqlens=cu, max_seqlen=mx)
    assert (h_inf - h_v5).abs().max().item() < 1e-6
    print(f"[PASS] Unified Wave-2 v5 6-layer split-ckpt TRITON_INTERPRET=1 parity: max_h={max_h:.2e}, max_g={max_g:.2e}")


if __name__ == "__main__":
    test_part_c_wave2_packed_interpret()
    test_unified_model_wave2_v5()
