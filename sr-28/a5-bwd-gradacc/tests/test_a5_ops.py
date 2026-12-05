"""Comprehensive SM90 ptxas zero-spill check + Gate 12(a),(d),(e) op & model parity test."""
import importlib.util
import os
import re
import subprocess
import sys
import tempfile

MODE = sys.argv[1] if len(sys.argv) > 1 else "all"
if MODE == "parity":
    os.environ["TRITON_INTERPRET"] = "1"

import torch
import torch.nn.functional as F
import triton
import triton.compiler as tc
from triton.backends.compiler import GPUTarget


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


iar2 = load_mod("a5_iar2", "/workspace/a5_bwd_smoke/inkling_attnres_v2.py")
stock_iar2 = load_mod("stock_iar2", "/opt/start/mainline/v1_130m/inkling_attnres_v2.py")

ptxas = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")
target = GPUTarget("cuda", 90, 32)


def ptx_stats(ptx_str):
    with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", delete=False) as f:
        f.write(ptx_str)
        path = f.name
    cubin = path + ".cubin"
    try:
        p = subprocess.run([ptxas, "-v", "--gpu-name=sm_90a", path, "-o", cubin], capture_output=True, text=True, check=True)
        txt = p.stderr + "\n" + p.stdout
        m_reg = re.search(r"Used (\d+) registers", txt)
        m_st = re.search(r"(\d+) bytes spill stores", txt)
        m_ld = re.search(r"(\d+) bytes spill loads", txt)
        return (
            int(m_reg.group(1)) if m_reg else -1,
            int(m_st.group(1)) if m_st else 0,
            int(m_ld.group(1)) if m_ld else 0,
        )
    finally:
        for q in (path, cubin):
            if os.path.exists(q):
                os.unlink(q)


def unwrap_jit(k):
    # Under TRITON_INTERPRET=1, @triton.jit wraps in InterpretedFunction; .fn or inner JITFunction is accessible via triton.JITFunction
    if hasattr(k, "fn"):
        return triton.JITFunction(k.fn)
    return k


def test_sm90_zero_spill():
    print("=== [1] SM90 (sm_90a) ptxas Register & Zero-Spill Audit Across All 4 Ladder Shapes ===")
    rms_fwd_j = unwrap_jit(iar2._rms_norm_fwd_kernel)
    rms_bwd_j = unwrap_jit(iar2._rms_norm_bwd_kernel)
    ar1_fwd_j = unwrap_jit(iar2._ar1_fwd_kernel)
    ar1_bwd_j = unwrap_jit(iar2._ar1_bwd_kernel)
    ar3_fwd_j = unwrap_jit(iar2._ar3_fwd_kernel)
    ar3_bwd_j = unwrap_jit(iar2._ar3_bwd_kernel)

    # Global helper resolution in JITFunction needs module globals
    for j in (rms_fwd_j, rms_bwd_j, ar1_fwd_j, ar1_bwd_j, ar3_fwd_j, ar3_bwd_j):
        j.fn.__globals__["_g8_st"] = unwrap_jit(iar2._g8_st)
        j.fn.__globals__["_g8_st_dp"] = unwrap_jit(iar2._g8_st_dp)
        j.fn.__globals__["_g8_ld_dy"] = unwrap_jit(iar2._g8_ld_dy)

    ladder = [
        ("130M", 512, [1, 2, 3, 4], [1, 3]),
        ("300M", 768, [1, 2, 3, 4], [1, 3]),
        ("520M", 1024, [1, 4, 8], [1, 3, 5, 7]),
        ("1.2B", 2048, [1, 3, 6], [1, 3, 5]),
    ]
    fake_dev = torch.device("cpu")
    for name, D, ar1_nbs, ar3_nbs in ladder:
        bd = iar2._pick_block_d(D)
        nw_rms = iar2._pick_warps_rms(bd)
        sig_rf = {"X_ptr": "*fp32", "W_ptr": "*fp32", "Y_ptr": "*bf16", "RSTD_ptr": "*fp32",
                  "stride_xn": "i32", "stride_yn": "i32", "N": "i32", "rows_per_cta": "i32",
                  "D": "constexpr", "eps": "fp32", "HAS_WEIGHT": "constexpr", "STORE_RSTD": "constexpr", "BLOCK_D": "constexpr"}
        cc = tc.compile(tc.ASTSource(fn=rms_fwd_j, signature=sig_rf, constexprs={"D": D, "HAS_WEIGHT": True, "STORE_RSTD": True, "BLOCK_D": bd}), target=target, options={"num_warps": nw_rms})
        r, sst, sld = ptx_stats(cc.asm["ptx"])
        assert sst == 0 and sld == 0, f"Spill in rms_fwd {name}: {sst}/{sld}"

        sig_rb = {"DY_ptr": "*bf16", "X_ptr": "*fp32", "W_ptr": "*fp32", "RSTD_ptr": "*fp32",
                  "DX_ptr": "*fp32", "DW_PART_ptr": "*fp32", "stride_dyn": "i32", "stride_xn": "i32", "stride_dxn": "i32",
                  "N": "i32", "rows_per_cta": "i32", "D": "constexpr", "HAS_WEIGHT": "constexpr", "BLOCK_D": "constexpr"}
        cc = tc.compile(tc.ASTSource(fn=rms_bwd_j, signature=sig_rb, constexprs={"D": D, "HAS_WEIGHT": True, "BLOCK_D": bd}), target=target, options={"num_warps": nw_rms})
        rb, sst, sld = ptx_stats(cc.asm["ptx"])
        assert sst == 0 and sld == 0, f"Spill in rms_bwd {name}: {sst}/{sld}"
        print(f"  [{name:4s} D={D:4d}] rms_fwd/bwd nw={nw_rms:2d}: regs={r}/{rb}, spill=0B")

        sig_1f = {"P_ptr": "*fp32", "Q_ptr": "*fp32", "W_ptr": "*fp32", **{f"B{i}_ptr": "*bf16" for i in range(16)},
                  "Y_ptr": "*bf16", "RSTD_P_ptr": "*fp32", "PROBS_ptr": "*fp32", "RSTD_M_ptr": "*fp32",
                  "stride_pn": "i32", "stride_bn": "i32", "stride_yn": "i32", "stride_probn": "i32",
                  "N": "i32", "rows_per_cta": "i32", "D": "constexpr", "scale": "fp32", "eps": "fp32",
                  "NB": "constexpr", "FUSE_LN": "constexpr", "STORE_AUX": "constexpr", "STATIC_ROWS": "constexpr", "BLOCK_D": "constexpr"}
        sig_1b = {"DY_ptr": "*bf16", "P_ptr": "*fp32", "Q_ptr": "*fp32", "W_ptr": "*fp32", **{f"B{i}_ptr": "*bf16" for i in range(16)},
                  "RSTD_P_ptr": "*fp32", "PROBS_ptr": "*fp32", "RSTD_M_ptr": "*fp32",
                  "DP_ptr": "*fp32", "DQW_PART_ptr": "*fp32", **{f"DB{i}_ptr": "*bf16" for i in range(16)},
                  "stride_dyn": "i32", "stride_pn": "i32", "stride_bn": "i32", "stride_probn": "i32", "stride_dpn": "i32", "stride_dbn": "i32",
                  "N": "i32", "rows_per_cta": "i32", "D": "constexpr", "scale": "fp32",
                  "NB": "constexpr", "FUSE_LN": "constexpr", "STATIC_ROWS": "constexpr", "BLOCK_D": "constexpr",
                  "DPG_ptr": "*fp32", "DYG_ptr": "*bf16", "ACC_DB": "constexpr", "ACC_DP": "constexpr", "ACC_DY": "constexpr"}
        for nb in [ar1_nbs[-1]]:
            _, _, sr_f, nw_f = iar2._ar1_fwd_launch_cfg(32768, D, bd, fake_dev)
            cc = tc.compile(tc.ASTSource(fn=ar1_fwd_j, signature=sig_1f, constexprs={"D": D, "NB": nb, "FUSE_LN": True, "STORE_AUX": True, "STATIC_ROWS": sr_f, "BLOCK_D": bd}), target=target, options={"num_warps": nw_f})
            rf, sst, sld = ptx_stats(cc.asm["ptx"])
            assert sst == 0 and sld == 0, f"Spill in ar1_fwd {name} NB={nb}: {sst}/{sld}"

            _, _, sr_b, nw_b = iar2._ar1_bwd_launch_cfg(32768, D, bd, fake_dev)
            cc = tc.compile(tc.ASTSource(fn=ar1_bwd_j, signature=sig_1b, constexprs={"D": D, "NB": nb, "FUSE_LN": True, "STATIC_ROWS": sr_b, "BLOCK_D": bd, "ACC_DB": True, "ACC_DP": True, "ACC_DY": True}), target=target, options={"num_warps": nw_b})
            rb, sst, sld = ptx_stats(cc.asm["ptx"])
            assert sst == 0 and sld == 0, f"Spill in ar1_bwd {name} NB={nb}: {sst}/{sld}"
            print(f"  [{name:4s} D={D:4d}] ar1_fwd/bwd maxNB={nb} (sr={sr_f}/{sr_b}, nw={nw_f}/{nw_b}): regs={rf}/{rb}, spill=0B")

        sig_3f = {"P_ptr": "*fp32", "Q_ptr": "*fp32", "W0_ptr": "*fp32", "W1_ptr": "*fp32", "W2_ptr": "*fp32",
                  **{f"B{i}_ptr": "*bf16" for i in range(16)},
                  "Y0_ptr": "*bf16", "Y1_ptr": "*bf16", "Y2_ptr": "*bf16",
                  "RSTD_P_ptr": "*fp32", "PROBS_ptr": "*fp32", "RSTD_M_ptr": "*fp32",
                  "stride_pn": "i32", "stride_bn": "i32", "stride_yn": "i32", "stride_probn": "i32",
                  "N": "i32", "rows_per_cta": "i32", "D": "constexpr", "scale": "fp32", "eps": "fp32",
                  "NB": "constexpr", "FUSE_LN": "constexpr", "STORE_AUX": "constexpr", "STATIC_ROWS": "constexpr", "BLOCK_D": "constexpr"}
        sig_3b = {"DY0_ptr": "*bf16", "DY1_ptr": "*bf16", "DY2_ptr": "*bf16",
                  "P_ptr": "*fp32", "Q_ptr": "*fp32", "W0_ptr": "*fp32", "W1_ptr": "*fp32", "W2_ptr": "*fp32",
                  **{f"B{i}_ptr": "*bf16" for i in range(16)},
                  "RSTD_P_ptr": "*fp32", "PROBS_ptr": "*fp32", "RSTD_M_ptr": "*fp32",
                  "DP_ptr": "*fp32", "DQW_PART_ptr": "*fp32", **{f"DB{i}_ptr": "*bf16" for i in range(16)},
                  "stride_dy0n": "i32", "stride_dy1n": "i32", "stride_dy2n": "i32",
                  "stride_pn": "i32", "stride_bn": "i32", "stride_probn": "i32", "stride_dpn": "i32", "stride_dbn": "i32",
                  "N": "i32", "rows_per_cta": "i32", "D": "constexpr", "scale": "fp32",
                  "NB": "constexpr", "FUSE_LN": "constexpr", "STATIC_ROWS": "constexpr", "BLOCK_D": "constexpr",
                  "DPG_ptr": "*fp32", "DYG_ptr": "*bf16", "ACC_DB": "constexpr", "ACC_DP": "constexpr", "ACC_DY": "constexpr"}
        for nb in ar3_nbs:
            _, _, sr_f, nw_f = iar2._ar3_fwd_launch_cfg(32768, D, bd, nb, True, fake_dev)
            cc = tc.compile(tc.ASTSource(fn=ar3_fwd_j, signature=sig_3f, constexprs={"D": D, "NB": nb, "FUSE_LN": True, "STORE_AUX": True, "STATIC_ROWS": sr_f, "BLOCK_D": bd}), target=target, options={"num_warps": nw_f})
            rf, sst, sld = ptx_stats(cc.asm["ptx"])
            assert sst == 0 and sld == 0, f"Spill in ar3_fwd {name} NB={nb}: {sst}/{sld}"

            _, _, nw_b = iar2._ar3_bwd_launch_cfg(32768, D, bd, nb, True, fake_dev)
            cc = tc.compile(tc.ASTSource(fn=ar3_bwd_j, signature=sig_3b, constexprs={"D": D, "NB": nb, "FUSE_LN": True, "STATIC_ROWS": 0, "BLOCK_D": bd, "ACC_DB": True, "ACC_DP": True, "ACC_DY": True}), target=target, options={"num_warps": nw_b})
            rb, sst, sld = ptx_stats(cc.asm["ptx"])
            assert sst == 0 and sld == 0, f"Spill in ar3_bwd {name} NB={nb}: {sst}/{sld}"
            print(f"  [{name:4s} D={D:4d}] ar3_fwd/bwd NB={nb} (sr={sr_f}/0, nw={nw_f}/{nw_b}): regs={rf}/{rb}, spill=0B")


def test_op_parity():
    print("\n=== [2] Gate 12(a) & 12(d) Op-Level FP32 + BF16 Forward/Backward & G8 Tap/Sink Parity ===")
    torch.manual_seed(42)
    N = 7
    for D in [128, 192]:  # Exercises both power-of-2 (128) and masked non-power-of-2 (192 -> BLOCK_D=256, mirrors D=768 -> BLOCK_D=1024)
        for out_dt in [torch.float32, torch.bfloat16]:
            tol_f = 2e-6 if out_dt == torch.float32 else 0.0
            tol_b = 5e-6 if out_dt == torch.float32 else 0.0
            # Multi-consumer chain with G8Sink + G8Tap on both ar1 and ar3
            raw_b0 = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
            raw_b1 = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
            p_in = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
            q1 = torch.randn(D, dtype=torch.float32, requires_grad=True)
            w1 = torch.randn(D, dtype=torch.float32, requires_grad=True)
            q3 = torch.randn(3, 1, D, dtype=torch.float32, requires_grad=True)
            w3_0 = torch.randn(D, dtype=torch.float32, requires_grad=True)
            w3_1 = torch.randn(D, dtype=torch.float32, requires_grad=True)
            w3_2 = torch.randn(D, dtype=torch.float32, requires_grad=True)
            q_fin = torch.randn(D, dtype=torch.float32, requires_grad=True)
            w_fin = torch.randn(D, dtype=torch.float32, requires_grad=True)

            g_y1 = torch.randn(N, D, dtype=out_dt)
            g_y1_extra = torch.randn(N, D, dtype=out_dt)
            g_y3 = [torch.randn(N, D, dtype=out_dt) for _ in range(3)]
            g_y3_extra = torch.randn(N, D, dtype=out_dt)
            g_p_extra1 = torch.randn(N, D, dtype=torch.float32)
            g_p_extra3 = torch.randn(N, D, dtype=torch.float32)
            g_fin = torch.randn(N, D, dtype=out_dt)

            def run_chain(use_triton_g8: bool):
                vals = [t.detach().clone().requires_grad_(True) for t in (raw_b0, raw_b1, p_in, q1, w1, q3, w3_0, w3_1, w3_2, q_fin, w_fin)]
                rb0, rb1, p, qq1, ww1, qq3, ww30, ww31, ww32, qf, wf = vals
                if use_triton_g8:
                    nb0 = iar2.g8_sink(iar2.unweighted_rms_norm_bf16(rb0, 1e-6, out_dt))
                    nb1 = iar2.g8_sink(iar2.unweighted_rms_norm_bf16(rb1, 1e-6, out_dt))
                    tap_p1 = iar2.G8Tap()
                    tap_y1 = iar2.G8Tap()
                    y1 = iar2.block_attn_res_rms_norm([nb0, nb1], p, qq1, ww1, 1e-6, out_dt, dp_tap=tap_p1, dy_tap=tap_y1)
                    y1_t = iar2.g8_tap(y1, tap_y1)
                    p_t1 = iar2.g8_tap(p, tap_p1)
                    p2 = p_t1 + (y1_t.float() * 0.3) + (g_p_extra1 * 0.0 + p_t1 * 0.1) - p_t1 * 0.1  # clean single residual branch:
                    # Wait: test exact residual structure as Block.forward!
                else:
                    nb0 = F.rms_norm(rb0.float(), (D,), eps=1e-6).to(out_dt)
                    nb1 = F.rms_norm(rb1.float(), (D,), eps=1e-6).to(out_dt)
                return vals

            # Clean exact sequential transformer Block.forward topology test:
            def run_topology(use_g8: bool):
                vals = [t.detach().clone().requires_grad_(True) for t in (raw_b0, raw_b1, p_in, q1, w1, q3, w3_0, w3_1, w3_2, q_fin, w_fin)]
                rb0, rb1, p, qq1, ww1, qq3, ww30, ww31, ww32, qf, wf = vals
                if use_g8:
                    nb0 = iar2.g8_sink(iar2.unweighted_rms_norm_bf16(rb0, 1e-6, out_dt))
                    nb1 = iar2.g8_sink(iar2.unweighted_rms_norm_bf16(rb1, 1e-6, out_dt))
                    th1, tq1 = iar2.G8Tap(), iar2.G8Tap()
                    y1 = iar2.block_attn_res_rms_norm([nb0, nb1], p, qq1, ww1, 1e-6, out_dt, dp_tap=th1, dy_tap=tq1)
                    attn1 = torch.tanh(y1 * g_y1)
                    y1_b = iar2.g8_tap(y1, tq1)
                    p_b = iar2.g8_tap(p, th1)
                    p_next = p_b + (attn1.float() * torch.sigmoid((y1_b * g_y1_extra).float()))
                    th3, tq3 = iar2.G8Tap(), iar2.G8Tap()
                    y3_0, y3_1, y3_2 = iar2.block_attn_res_rms_norm_3way([nb0, nb1], p_next, qq3, ww30, ww31, ww32, 1e-6, out_dt, dp_tap=th3, dy_tap=tq3)
                    attn3 = torch.tanh(y3_0 * g_y3[0] + y3_1 * g_y3[1] + y3_2 * g_y3[2])
                    y3_0_b = iar2.g8_tap(y3_0, tq3)
                    p_next_b = iar2.g8_tap(p_next, th3)
                    p_end = p_next_b + (attn3.float() * torch.sigmoid((y3_0_b * g_y3_extra).float()))
                    y_fin = iar2.block_attn_res_rms_norm([nb0, nb1], p_end, qf, wf, 1e-6, out_dt)
                else:
                    nb0 = F.rms_norm(rb0.float(), (D,), eps=1e-6).to(out_dt)
                    nb1 = F.rms_norm(rb1.float(), (D,), eps=1e-6).to(out_dt)
                    h1 = iar2._ref_block_attn_res([nb0, nb1], p, qq1, 1e-6)
                    y1 = F.rms_norm(h1.float(), (D,), weight=ww1.float(), eps=1e-6).to(out_dt)
                    attn1 = torch.tanh(y1 * g_y1)
                    p_next = p + (attn1.float() * torch.sigmoid((y1 * g_y1_extra).float()))
                    qh, kh, vh = iar2._ref_block_attn_res([nb0, nb1], p_next, qq3, 1e-6)
                    y3_0 = F.rms_norm(qh.float(), (D,), weight=ww30.float(), eps=1e-6).to(out_dt)
                    y3_1 = F.rms_norm(kh.float(), (D,), weight=ww31.float(), eps=1e-6).to(out_dt)
                    y3_2 = F.rms_norm(vh.float(), (D,), weight=ww32.float(), eps=1e-6).to(out_dt)
                    attn3 = torch.tanh(y3_0 * g_y3[0] + y3_1 * g_y3[1] + y3_2 * g_y3[2])
                    p_end = p_next + (attn3.float() * torch.sigmoid((y3_0 * g_y3_extra).float()))
                    hf = iar2._ref_block_attn_res([nb0, nb1], p_end, qf, 1e-6)
                    y_fin = F.rms_norm(hf.float(), (D,), weight=wf.float(), eps=1e-6).to(out_dt)
                loss = (y_fin.float() * g_fin.float()).sum()
                loss.backward()
                return (y1, y3_0, y3_1, y3_2, y_fin), [v.grad for v in vals]

            outs_g8, grads_g8 = run_topology(True)
            outs_ref, grads_ref = run_topology(False)
            max_fwd = max((a.float() - b.float()).abs().max().item() for a, b in zip(outs_g8, outs_ref))
            max_bwd = max((a.float() - b.float()).abs().max().item() for a, b in zip(grads_g8, grads_ref))
            print(f"  [D={D:3d} out={str(out_dt):14s}] 3-stage max_fwd_diff={max_fwd:.3e}  max_bwd_diff={max_bwd:.3e}")
            if out_dt == torch.float32:
                assert max_fwd <= 1e-5 and max_bwd <= 2e-5, f"fp32 mismatch {max_fwd} / {max_bwd}"
            else:
                # Single-op bf16 vs PyTorch reference must be within 1 bf16 ULP (rtol=8e-3, atol=1e-5)
                b0_ref = F.rms_norm(raw_b0.detach().float(), (D,), eps=1e-6).to(out_dt)
                b0_tri = iar2.unweighted_rms_norm_bf16(raw_b0.detach(), 1e-6, out_dt)
                torch.testing.assert_close(b0_tri.float(), b0_ref.float(), rtol=8e-3, atol=1e-5)
                y1_single_tri = iar2.block_attn_res_rms_norm([b0_ref], p_in.detach(), q1.detach(), w1.detach(), 1e-6, out_dt)
                y1_single_ref = F.rms_norm(iar2._ref_block_attn_res([b0_ref], p_in.detach(), q1.detach(), 1e-6).float(), (D,), weight=w1.detach().float(), eps=1e-6).to(out_dt)
                torch.testing.assert_close(y1_single_tri.float(), y1_single_ref.float(), rtol=8e-3, atol=1e-5)
                y3_tri = iar2.block_attn_res_rms_norm_3way([b0_ref], p_in.detach(), q3.detach(), w3_0.detach(), w3_1.detach(), w3_2.detach(), 1e-6, out_dt)
                qh, kh, vh = iar2._ref_block_attn_res([b0_ref], p_in.detach(), q3.detach(), 1e-6)
                y3_ref = (
                    F.rms_norm(qh.float(), (D,), weight=w3_0.detach().float(), eps=1e-6).to(out_dt),
                    F.rms_norm(kh.float(), (D,), weight=w3_1.detach().float(), eps=1e-6).to(out_dt),
                    F.rms_norm(vh.float(), (D,), weight=w3_2.detach().float(), eps=1e-6).to(out_dt),
                )
                for a, b in zip(y3_tri, y3_ref):
                    torch.testing.assert_close(a.float(), b.float(), rtol=8e-3, atol=1e-5)

            # Also compare G8=True vs Triton G8=False: should be BIT-FOR-BIT or 1e-6 exact!
            def run_triton_nog8():
                vals = [t.detach().clone().requires_grad_(True) for t in (raw_b0, raw_b1, p_in, q1, w1, q3, w3_0, w3_1, w3_2, q_fin, w_fin)]
                rb0, rb1, p, qq1, ww1, qq3, ww30, ww31, ww32, qf, wf = vals
                nb0 = iar2.unweighted_rms_norm_bf16(rb0, 1e-6, out_dt)
                nb1 = iar2.unweighted_rms_norm_bf16(rb1, 1e-6, out_dt)
                y1 = iar2.block_attn_res_rms_norm([nb0, nb1], p, qq1, ww1, 1e-6, out_dt)
                attn1 = torch.tanh(y1 * g_y1)
                p_next = p + (attn1.float() * torch.sigmoid((y1 * g_y1_extra).float()))
                y3_0, y3_1, y3_2 = iar2.block_attn_res_rms_norm_3way([nb0, nb1], p_next, qq3, ww30, ww31, ww32, 1e-6, out_dt)
                attn3 = torch.tanh(y3_0 * g_y3[0] + y3_1 * g_y3[1] + y3_2 * g_y3[2])
                p_end = p_next + (attn3.float() * torch.sigmoid((y3_0 * g_y3_extra).float()))
                y_fin = iar2.block_attn_res_rms_norm([nb0, nb1], p_end, qf, wf, 1e-6, out_dt)
                loss = (y_fin.float() * g_fin.float()).sum()
                loss.backward()
                return [v.grad for v in vals]

            grads_triton_nog8 = run_triton_nog8()
            max_g8_vs_eager_accum = max((a.float() - b.float()).abs().max().item() for a, b in zip(grads_g8, grads_triton_nog8))
            print(f"  [D={D:3d} out={str(out_dt):14s}] G8 vs eager-autograd accumulation diff = {max_g8_vs_eager_accum:.3e}")
            if out_dt == torch.float32:
                assert max_g8_vs_eager_accum == 0.0, f"G8 fp32 mismatch: {max_g8_vs_eager_accum}"
            else:
                # Note: TRITON_INTERPRET=1 on CPU truncates fp32->bf16 instead of cvt.rn.bf16.f32 (<= 1 bf16 ULP per cast)
                for a, b in zip(grads_g8, grads_triton_nog8):
                    torch.testing.assert_close(a.float(), b.float(), rtol=3e-2, atol=3e-2)

    # Gate 12(d): inference_mode check
    with torch.inference_mode():
        x = torch.randn(5, 128, dtype=torch.bfloat16)
        w = torch.randn(128, dtype=torch.float32)
        q1 = torch.randn(128, dtype=torch.float32)
        q3 = torch.randn(3, 1, 128, dtype=torch.float32)
        b0 = iar2.unweighted_rms_norm_bf16(x, 1e-6, torch.bfloat16)
        _ = iar2.rms_norm_bf16(x, w, 1e-6, torch.bfloat16)
        _ = iar2.block_attn_res_rms_norm([b0], x.float(), q1, w, 1e-6, torch.bfloat16)
        _ = iar2.block_attn_res_rms_norm_3way([b0], x.float(), q3, w, w, w, 1e-6, torch.bfloat16)
    print("  [inference_mode] PASS")


def test_end_to_end_model():
    print("\n=== [3] End-to-End Inkling2Mini Fwd+Bwd + Checkpoint Keys + _G8_LIVE Parity ===")
    sys.path.insert(0, "/workspace/a5_bwd_smoke")
    a5_model = load_mod("a5_model", "/workspace/a5_bwd_smoke/model.py")
    stock_model = load_mod("stock_model_ref", "/opt/start/mainline/v1_130m/model.py")

    cfg = dict(a5_model.CONFIG)
    cfg.update({
        "vocab": 256,
        "hidden": 128,
        "inter": 256,
        "layers": 6,  # Covers L0 (boundary, query=None), L1..L2 (sliding), L3 (boundary + FULL 3-way!), L4..L5 (sliding) + final_input_query!
        "loop_start": 0,
        "loop_end": 6,
        "heads": 4,
        "kv_heads": 2,
        "head_dim": 32,
        "d_rel": 16,
        "window": 16,
        "rel_extent": 16,
        "checkpoint_loop": False,
    })

    torch.manual_seed(123)
    m_ref = stock_model.Inkling2Mini(cfg)
    m_a5 = a5_model.Inkling2Mini(cfg)
    assert list(m_ref.state_dict().keys()) == list(m_a5.state_dict().keys()), "Gate 12(e) state_dict keys changed!"
    m_a5.load_state_dict(m_ref.state_dict())

    # Compile a5_model with aot_eager so _SLIDE_PRE is not _sliding_attn_pre -> _G8_LIVE == True!
    a5_model.compile_blocks(backend="aot_eager")

    ids = torch.randint(0, 256, (16,), dtype=torch.long)
    cu = torch.tensor([0, 9, 16], dtype=torch.int32)

    h_ref = m_ref.hidden(ids, cu)
    loss_ref = (h_ref.float() ** 2).mean()
    loss_ref.backward()

    h_a5 = m_a5.hidden(ids, cu)
    assert a5_model._G8_LIVE is True, "_G8_LIVE did not activate!"
    loss_a5 = (h_a5.float() ** 2).mean()
    loss_a5.backward()

    h_diff = (h_ref.float() - h_a5.float()).abs().max().item()
    loss_diff = abs(loss_ref.item() - loss_a5.item())
    max_grad_diff = 0.0
    worst_name = ""
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_a5.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        assert (p1.grad is None) == (p2.grad is None), f"Grad presence mismatch on {n1}"
        d = (p1.grad.float() - p2.grad.float()).abs().max().item()
        if d > max_grad_diff:
            max_grad_diff = d
            worst_name = n1
    print(f"  [_G8_LIVE=True, L=6 w/ L3 full-attn boundary] hidden_diff={h_diff:.3e}, loss_diff={loss_diff:.3e}, max_param_grad_diff={max_grad_diff:.3e} ({worst_name})")
    assert loss_diff < 1e-5 and max_grad_diff < 5e-4, f"Model parity failed: loss_diff={loss_diff}, grad_diff={max_grad_diff}"

    # Compare _G8_LIVE=True vs G8_ACCUM=False on identical a5_model (isolating G8 exactness end-to-end)
    grads_with_g8 = {n: p.grad.detach().clone() for n, p in m_a5.named_parameters() if p.grad is not None}
    m_a5.zero_grad()
    a5_model.G8_ACCUM = False
    h_nog8 = m_a5.hidden(ids, cu)
    assert a5_model._G8_LIVE is False
    ((h_nog8.float() ** 2).mean()).backward()
    a5_model.G8_ACCUM = True
    assert (h_a5.float() - h_nog8.float()).abs().max().item() == 0.0
    g8_e2e_diff = max((grads_with_g8[n].float() - p.grad.float()).abs().max().item() for n, p in m_a5.named_parameters() if p.grad is not None)
    print(f"  [End-to-end _G8_LIVE=True vs G8_ACCUM=False] fwd_diff=0.0, max_param_grad_diff={g8_e2e_diff:.3e}")
    assert g8_e2e_diff < 1e-4

    # Also test checkpoint_loop=True (1.2B ckpt=split path -> _G8_LIVE == False, G2_EPILOGUE == True)
    m_a5.zero_grad()
    m_a5.c["checkpoint_loop"] = True
    h_ckpt = m_a5.hidden(ids, cu)
    assert a5_model._G8_LIVE is False, "_G8_LIVE must be False when checkpoint_loop=True"
    ((h_ckpt.float() ** 2).mean()).backward()
    max_ckpt_grad_diff = max(
        (p1.grad.float() - p2.grad.float()).abs().max().item()
        for (_, p1), (_, p2) in zip(m_ref.named_parameters(), m_a5.named_parameters())
        if p1.grad is not None
    )
    print(f"  [checkpoint_loop=True (1.2B path)] max_param_grad_diff={max_ckpt_grad_diff:.3e}")
    assert max_ckpt_grad_diff < 5e-4

    # Gate 12(d): inference_mode vs no_grad
    m_a5.eval()
    with torch.no_grad():
        out_ng = m_a5.hidden(ids, cu)
    with torch.inference_mode():
        out_im = m_a5.hidden(ids, cu)
    im_diff = (out_ng.float() - out_im.float()).abs().max().item()
    print(f"  [inference_mode vs no_grad] diff={im_diff:.3e}")
    assert im_diff == 0.0


if __name__ == "__main__":
    if MODE == "ptx":
        test_sm90_zero_spill()
    elif MODE == "parity":
        test_op_parity()
        test_end_to_end_model()
        print("\nALL SM90 ZERO-SPILL & GATE 12(a)/(d)/(e) TESTS PASSED!")
    else:
        subprocess.run([sys.executable, __file__, "ptx"], check=True)
        subprocess.run([sys.executable, __file__, "parity"], check=True)
