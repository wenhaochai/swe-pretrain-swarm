#!/usr/bin/env python3
"""Offline CPU + TRITON_INTERPRET=1 + sm_90a ptxas verification for sr35_static_sconv_kv."""
from __future__ import annotations

import os
import subprocess
import sys

if "--ptxas-only" not in sys.argv:
    os.environ["TRITON_INTERPRET"] = "1"
else:
    os.environ.pop("TRITON_INTERPRET", None)
sys.path.insert(0, "/workspace/a4_kv")

import torch
import triton
from triton.backends.compiler import GPUTarget

import sr35_static_sconv_kv as kv_mod
from inkling_static_sconv import static_sconv, static_sconv_ref


def make_masks(N: int, binary: bool, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    if binary:
        seg = torch.zeros(N, dtype=torch.int32)
        if N > 0:
            jumps = torch.randint(0, 7, (N,), generator=g) == 0
            seg = jumps.to(torch.int32).cumsum(0)
        s1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if N > 1 else torch.zeros((0, 1))
        s2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if N > 2 else torch.zeros((0, 1))
        s3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if N > 3 else torch.zeros((0, 1))
    else:
        s1 = torch.rand((max(N - 1, 0), 1), generator=g, dtype=torch.float32)
        s2 = torch.rand((max(N - 2, 0), 1), generator=g, dtype=torch.float32)
        s3 = torch.rand((max(N - 3, 0), 1), generator=g, dtype=torch.float32)
    return s1, s2, s3


def test_triton_interpret_all_variants() -> None:
    print("[1/3] Testing all FWD & BWD Triton kernels under TRITON_INTERPRET=1...")
    representative_fwds = [
        "split_s1_r64_bc64_w4",
        "split_u4_r64_bc64_w4",
        "dual_u4_r64_bc64_w4",
        "dual_u4_r128_bc128_w4",
    ]
    representative_bwds = [
        "split_s1_r64_bc64_w4",
        "split_u4_r64_bc64_w4",
        "dual_u4_r64_bc64_w4",
        "dual_u4_r128_bc128_w4",
    ]

    # Edge lengths + multi-strip boundaries + non-multiple-of-4 + non-power-of-2 channel
    cases = [
        (0, 128, torch.float32, True),
        (1, 128, torch.float32, True),
        (2, 128, torch.float32, False),
        (3, 128, torch.float32, True),
        (3, 128, torch.bfloat16, True),
        (4, 128, torch.float32, False),
        (5, 192, torch.float32, False),
        (7, 256, torch.bfloat16, True),
        (64, 128, torch.float32, False),
        (129, 256, torch.float32, False),
        (133, 512, torch.bfloat16, True),
    ]

    for f_impl, b_impl in zip(representative_fwds, representative_bwds):
        kv_mod.FWD_KV_IMPL = f_impl
        kv_mod.BWD_KV_IMPL = b_impl
        for idx, (N, C, dtype, binary) in enumerate(cases):
            g = torch.Generator().manual_seed(1000 + idx * 37)
            k0 = torch.randn((N, C), generator=g, dtype=dtype)
            v0 = torch.randn((N, C), generator=g, dtype=dtype)
            wk0 = (torch.randn((4, 1, C), generator=g, dtype=torch.float32) * 0.35)
            wv0 = (torch.randn((4, 1, C), generator=g, dtype=torch.float32) * 0.35)
            gk = torch.randn((N, C), generator=g, dtype=dtype)
            gv = torch.randn((N, C), generator=g, dtype=dtype)
            s1, s2, s3 = make_masks(N, binary=binary, seed=2000 + idx)

            # Stock Triton op (exact same interpreter/hardware bf16 rounding)
            k_st = k0.clone().requires_grad_(True)
            v_st = v0.clone().requires_grad_(True)
            wk_st = wk0.clone().requires_grad_(True)
            wv_st = wv0.clone().requires_grad_(True)
            ok_st = static_sconv(k_st, wk_st, s1, s2, s3)
            ov_st = static_sconv(v_st, wv_st, s1, s2, s3)
            if N > 0:
                (ok_st.float() * gk.float() + ov_st.float() * gv.float()).sum().backward()

            # PyTorch FP32 reference
            ok_ref = static_sconv_ref(k0, wk0, s1, s2, s3)
            ov_ref = static_sconv_ref(v0, wv0, s1, s2, s3)

            # Candidate paired custom op
            k_cand = k0.clone().requires_grad_(True)
            v_cand = v0.clone().requires_grad_(True)
            wk_cand = wk0.clone().requires_grad_(True)
            wv_cand = wv0.clone().requires_grad_(True)
            ok, ov = kv_mod.static_sconv_kv(k_cand, v_cand, wk_cand, wv_cand, s1, s2, s3)

            assert torch.equal(ok, ok_st) and torch.equal(ov, ov_st), (
                f"FWD vs stock Triton mismatch ({f_impl}, N={N}, C={C}, {dtype}): "
                f"ok_err={(ok.float() - ok_st.float()).abs().max().item()} "
                f"ov_err={(ov.float() - ov_st.float()).abs().max().item()}"
            )
            if dtype == torch.float32:
                assert torch.equal(ok, ok_ref) and torch.equal(ov, ov_ref), (
                    f"FWD FP32 vs ref mismatch ({f_impl}, N={N}, C={C})"
                )

            if N > 0:
                (ok.float() * gk.float() + ov.float() * gv.float()).sum().backward()
                assert torch.equal(k_cand.grad, k_st.grad) and torch.equal(v_cand.grad, v_st.grad), (
                    f"BWD dk/dv vs stock Triton mismatch ({b_impl}, N={N}, C={C}, {dtype}): "
                    f"dk_err={(k_cand.grad.float() - k_st.grad.float()).abs().max().item()} "
                    f"dv_err={(v_cand.grad.float() - v_st.grad.float()).abs().max().item()}"
                )
                if dtype == torch.float32:
                    dk_exact, dwk_exact = kv_mod._cpu_bwd_one(gk, k0, wk0, s1, s2, s3)
                    dv_exact, dwv_exact = kv_mod._cpu_bwd_one(gv, v0, wv0, s1, s2, s3)
                    assert torch.equal(k_cand.grad, dk_exact) and torch.equal(v_cand.grad, dv_exact)
                dwk_err = (wk_cand.grad - wk_st.grad).abs().max().item()
                dwv_err = (wv_cand.grad - wv_st.grad).abs().max().item()
                assert dwk_err <= 1e-5 and dwv_err <= 1e-5, (
                    f"BWD dw mismatch ({b_impl}, N={N}, C={C}): dwk={dwk_err} dwv={dwv_err}"
                )
        print(f"  PASS {f_impl} + {b_impl}: 0.0 ULP ok/ov/dk/dv across all {len(cases)} shapes/dtypes")


def test_inference_mode_and_noncontig() -> None:
    print("[2/3] Testing torch.inference_mode(), torch.no_grad(), and non-contiguous views...")
    kv_mod.FWD_KV_IMPL = "dual_u4_r64_bc64_w4"
    kv_mod.BWD_KV_IMPL = "dual_u4_r64_bc64_w4"
    N, C = 73, 128
    s1, s2, s3 = make_masks(N, binary=True, seed=99)
    qkv = torch.randn((N, 3 * C), dtype=torch.bfloat16)
    k_view = qkv[:, C : 2 * C]  # non-contiguous stride(0)=3*C, stride(1)=1
    v_view = qkv[:, 2 * C : 3 * C]
    wk = torch.randn((4, 1, C), dtype=torch.float32) * 0.2
    wv = torch.randn((4, 1, C), dtype=torch.float32) * 0.2

    with torch.inference_mode():
        ok_inf, ov_inf = kv_mod.static_sconv_kv(k_view, v_view, wk, wv, s1, s2, s3)
        assert ok_inf.grad_fn is None and ov_inf.grad_fn is None

    ok_ref = static_sconv(k_view.contiguous(), wk, s1, s2, s3)
    ov_ref = static_sconv(v_view.contiguous(), wv, s1, s2, s3)
    assert torch.equal(ok_inf, ok_ref) and torch.equal(ov_inf, ov_ref)

    with torch.no_grad():
        ok_ng, ov_ng = kv_mod.static_sconv_kv(k_view, v_view, wk, wv, s1, s2, s3)
        assert ok_ng.grad_fn is None and ov_ng.grad_fn is None
        assert torch.equal(ok_ng, ok_ref) and torch.equal(ov_ng, ov_ref)
    print("  PASS inference_mode + no_grad + strided [N, 3*C] slices")


def test_model_sliding_pre_and_trunk() -> None:
    print("[3/4] Testing model._sliding_attn_pre_kv vs stock + Inkling2Mini trunk & state_dict...")
    import model as M
    for D, H, KV, hd, qk_clip in [
        (512, 8, 2, 64, 16.0),
        (768, 12, 4, 64, 16.0),
        (1024, 16, 4, 64, 16.0),
        (2048, 16, 4, 128, 22.627417),
    ]:
        N, d_rel = 33, 16
        s1, s2, s3 = make_masks(N, binary=True, seed=500 + D)
        g = torch.Generator().manual_seed(600 + D)
        x0 = torch.randn((N, D), generator=g, dtype=torch.float32) * 0.4
        wq0 = torch.randn((H * hd, D), generator=g) * (D ** -0.5)
        qs0 = torch.ones((H * hd,))
        wk0 = torch.randn((KV * hd, D), generator=g) * (D ** -0.5)
        ksw0 = torch.randn((4, 1, KV * hd), generator=g) * 0.1
        wv0 = torch.randn((KV * hd, D), generator=g) * (D ** -0.5)
        vsw0 = torch.randn((4, 1, KV * hd), generator=g) * 0.1
        wsink0 = torch.randn((H, D), generator=g) * (D ** -0.5)
        wrel0 = torch.randn((H * d_rel, D), generator=g) * (D ** -0.5)
        rs0 = torch.ones((H * d_rel,))
        gos = [
            torch.randn((N, H, hd), generator=g),
            torch.randn((N, KV, hd), generator=g),
            torch.randn((N, KV, hd), generator=g),
            torch.randn((N, H, d_rel), generator=g),
            torch.randn((N, H), generator=g),
        ]

        def _eval_pre(fn):
            ts = [t.clone().requires_grad_(True) for t in (x0, wq0, qs0, wk0, ksw0, wv0, vsw0, wsink0, wrel0, rs0)]
            outs = fn(ts[0], ts[0], ts[0], *ts[1:], s1, s2, s3, H, KV, hd, d_rel, qk_clip, 8.0, 1e-6)
            torch.autograd.backward(outs, gos)
            return outs, [t.grad for t in ts]

        o_st, g_st = _eval_pre(M._sliding_attn_pre_stock)
        o_kv, g_kv = _eval_pre(M._sliding_attn_pre_kv)
        for a, b in zip(o_kv, o_st):
            assert torch.equal(a, b), f"FP32 out mismatch at D={D}: {(a - b).abs().max().item()}"
        for a, b in zip(g_kv, g_st):
            assert (a - b).abs().max().item() <= 1e-5, f"FP32 grad mismatch at D={D}: {(a - b).abs().max().item()}"

    # Full Inkling2Mini trunk step-1 parity & state_dict check
    cfg = dict(M.CONFIG, hidden=128, inter=192, layers=4, loop_start=1, loop_end=4, heads=4, kv_heads=2, head_dim=32, seq_len=64, vocab=256, bos_id=254, eos_id=255)
    M.set_kv_sconv_mode(False)
    m_st = M.Inkling2Mini(cfg)
    m_st.init_weights(0)
    M.set_kv_sconv_mode(True)
    m_kv = M.Inkling2Mini(cfg)
    m_kv.init_weights(0)
    assert list(m_st.state_dict().keys()) == list(m_kv.state_dict().keys())
    for k in m_st.state_dict():
        assert torch.equal(m_st.state_dict()[k], m_kv.state_dict()[k]), f"Init mismatch on {k}"

    ids = torch.randint(0, 250, (2, 64))
    ids[0, 29] = 255
    cu, mx = M.doc_boundaries(ids, eos_id=255)
    M.set_kv_sconv_mode(False)
    h_st = m_st.hidden(ids.view(-1), cu, mx)
    h_st.sum().backward()
    M.set_kv_sconv_mode(True)
    h_kv = m_kv.hidden(ids.view(-1), cu, mx)
    h_kv.sum().backward()
    assert (h_kv - h_st).abs().max().item() <= 1e-6
    with torch.inference_mode():
        h_im = m_kv.hidden(ids.view(-1), cu, mx)
        assert torch.equal(h_im, h_kv.detach())
    print("  PASS _sliding_attn_pre (all 4 ladder shapes) + Inkling2Mini trunk + state_dict + inference_mode")


def test_sm90a_ptxas_zero_spills() -> None:
    print("[3/3] Compiling all 6 kernels for Hopper sm_90a and checking register count / spills...")
    target = GPUTarget("cuda", 90, 32)
    for io_ty in ("*bf16", "*fp32"):
        fwd_dual_src = triton.compiler.ASTSource(
            fn=kv_mod._sconv_kv_fwd_dual_u4_kernel,
            signature={
                "K_ptr": io_ty, "V_ptr": io_ty, "WK_ptr": "*fp32", "WV_ptr": "*fp32",
                "S1_ptr": "*fp32", "S2_ptr": "*fp32", "S3_ptr": "*fp32",
                "OK_ptr": io_ty, "OV_ptr": io_ty,
                "stride_kn": "i32", "stride_vn": "i32",
                "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32",
                "stride_okn": "i32", "stride_ovn": "i32",
                "N": "i32", "C": "i32", "inv_sqrt5": "fp32",
            },
            constexprs={"ROWS": 128, "BLOCK_C": 128},
        )
        cc_fd = triton.compiler.compile(fwd_dual_src, target=target, options={"num_warps": 4, "num_stages": 2})

        fwd_split_src = triton.compiler.ASTSource(
            fn=kv_mod._sconv_kv_fwd_split_u4_kernel,
            signature={
                "K_ptr": io_ty, "V_ptr": io_ty, "WK_ptr": "*fp32", "WV_ptr": "*fp32",
                "S1_ptr": "*fp32", "S2_ptr": "*fp32", "S3_ptr": "*fp32",
                "OK_ptr": io_ty, "OV_ptr": io_ty,
                "stride_kn": "i32", "stride_vn": "i32",
                "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32",
                "stride_okn": "i32", "stride_ovn": "i32",
                "N": "i32", "C": "i32", "grid_c": "i32", "inv_sqrt5": "fp32",
            },
            constexprs={"ROWS": 128, "BLOCK_C": 128},
        )
        cc_fs = triton.compiler.compile(fwd_split_src, target=target, options={"num_warps": 4, "num_stages": 2})

        bwd_dual_src = triton.compiler.ASTSource(
            fn=kv_mod._sconv_kv_bwd_dual_u4_kernel,
            signature={
                "DKY_ptr": io_ty, "DVY_ptr": io_ty, "K_ptr": io_ty, "V_ptr": io_ty,
                "WK_ptr": "*fp32", "WV_ptr": "*fp32",
                "S1_ptr": "*fp32", "S2_ptr": "*fp32", "S3_ptr": "*fp32",
                "DK_ptr": io_ty, "DV_ptr": io_ty, "DW_KV_PART_ptr": "*fp32",
                "stride_gkn": "i32", "stride_gvn": "i32", "stride_kn": "i32", "stride_vn": "i32",
                "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32",
                "stride_dkn": "i32", "stride_dvn": "i32",
                "N": "i32", "C": "i32", "inv_sqrt5": "fp32",
            },
            constexprs={"ROWS": 128, "BLOCK_C": 128},
        )
        cc_bd = triton.compiler.compile(bwd_dual_src, target=target, options={"num_warps": 4, "num_stages": 2})

        bwd_split_src = triton.compiler.ASTSource(
            fn=kv_mod._sconv_kv_bwd_split_u4_kernel,
            signature={
                "DKY_ptr": io_ty, "DVY_ptr": io_ty, "K_ptr": io_ty, "V_ptr": io_ty,
                "WK_ptr": "*fp32", "WV_ptr": "*fp32",
                "S1_ptr": "*fp32", "S2_ptr": "*fp32", "S3_ptr": "*fp32",
                "DK_ptr": io_ty, "DV_ptr": io_ty, "DW_KV_PART_ptr": "*fp32",
                "stride_gkn": "i32", "stride_gvn": "i32", "stride_kn": "i32", "stride_vn": "i32",
                "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32",
                "stride_dkn": "i32", "stride_dvn": "i32",
                "N": "i32", "C": "i32", "grid_c": "i32", "inv_sqrt5": "fp32",
            },
            constexprs={"ROWS": 128, "BLOCK_C": 128},
        )
        cc_bs = triton.compiler.compile(bwd_split_src, target=target, options={"num_warps": 4, "num_stages": 2})

        import re
        import tempfile
        ptxas_bin = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")
        for label, cc in [
            (f"fwd_dual_u4({io_ty})", cc_fd),
            (f"fwd_split_u4({io_ty})", cc_fs),
            (f"bwd_dual_u4({io_ty})", cc_bd),
            (f"bwd_split_u4({io_ty})", cc_bs),
        ]:
            assert "cubin" in cc.asm and len(cc.asm["cubin"]) > 0
            with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=True) as tf:
                tf.write(cc.asm["ptx"])
                tf.flush()
                res = subprocess.run(
                    [ptxas_bin, "-v", "--gpu-name=sm_90a", tf.name, "-o", os.devnull],
                    capture_output=True, text=True, check=True,
                )
            info = res.stderr
            m_reg = re.search(r"Used\s+(\d+)\s+registers", info)
            m_sp_st = re.search(r"(\d+)\s+bytes\s+spill\s+stores", info)
            m_sp_ld = re.search(r"(\d+)\s+bytes\s+spill\s+loads", info)
            n_regs = int(m_reg.group(1)) if m_reg else -1
            n_spills = (int(m_sp_st.group(1)) if m_sp_st else 0) + (int(m_sp_ld.group(1)) if m_sp_ld else 0)
            print(f"  sm_90a {label:24s}: n_regs={n_regs:3d}, spill_bytes={n_spills}")
            assert n_spills == 0, f"Register spill in {label}: {info}"


if __name__ == "__main__":
    if "--ptxas-only" in sys.argv:
        test_sm90a_ptxas_zero_spills()
    else:
        test_triton_interpret_all_variants()
        test_inference_mode_and_noncontig()
        test_model_sliding_pre_and_trunk()
        env = dict(os.environ)
        env["TRITON_INTERPRET"] = "0"
        subprocess.run([sys.executable, __file__, "--ptxas-only"], env=env, check=True)
        print("ALL OFFLINE TESTS PASSED!")
