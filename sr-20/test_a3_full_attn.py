#!/usr/bin/env python3
"""Area A3 (full-32K attention layers) FP32 reference, _FULL_PRE QSR fusion, & inference_mode test suite.

Verifies Rule 12(a) & 12(d) across all 4 main-line ladder GQA geometries:
  - 130M: D=512,  H=8,  KV=2, hd=64,  d_rel=16
  - 300M: D=768,  H=12, KV=4, hd=64,  d_rel=16
  - 520M: D=1024, H=16, KV=4, hd=64,  d_rel=16
  - 1.2B: D=2048, H=16, KV=4, hd=128, d_rel=16
and across all full-attention boundary regimes:
  1. m_far == 0 (all docs <= rel_ext, far is None)
  2. m_far == 1, single contiguous window [0, N] (cu_seqlens.numel() == 2)
  3. m_far == 1, mixed [short, long, short] docs
  4. m_far == 3, multiple long + short docs
  5. sliding-window control (is_sliding=True)
  6. torch.inference_mode() -> enable_grad() -> no_grad() round-trip safety (max |diff| == 0.0)
  7. Full-layer _FULL_PRE 16-row-aligned [wq; wsink_pad; wrel] single-GEMM forward & backward parity
"""
from __future__ import annotations

import argparse
import os
import sys


LADDER_SHAPES = [
    ("130m", 512,  8,  2, 64,  16),
    ("300m", 768,  12, 4, 64,  16),
    ("520m", 1024, 16, 4, 64,  16),
    ("1_2b", 2048, 16, 4, 128, 16),
]


def _rel_errs(a, b):
    af, bf = a.detach().float(), b.detach().float()
    diff = (af - bf).abs()
    rms = float(diff.norm() / bf.norm().clamp_min(1e-12))
    mx = float(diff.max() / bf.abs().max().clamp_min(1e-12))
    abs_mx = float(diff.max())
    return rms, mx, abs_mx


def _build_doc_bounds_from_cu(cu_seqlens, n_tok: int):
    import torch
    lens = cu_seqlens[1:] - cu_seqlens[:-1]
    doc_start = torch.repeat_interleave(cu_seqlens[:-1], lens).to(torch.int32)
    doc_end = torch.repeat_interleave(cu_seqlens[1:], lens).to(torch.int32)
    assert doc_start.numel() == n_tok and doc_end.numel() == n_tok
    return doc_start, doc_end


def _install_cpu_band_shim(IAF):
    """Exact FP32 band forward/backward shim used ONLY when CUDA is absent so SPLIT_FAR glue runs end-to-end on CPU."""
    import torch

    def _band_scores(qf, kf, rf, Pf, doc_start, is_sliding, window, rel_ext):
        N, H, HD = qf.shape
        KV = kf.shape[1]
        rep = H // KV
        ks = kf.repeat_interleave(rep, dim=1)
        sc = torch.einsum("qhd,khd->hqk", qf, ks) * (HD ** -0.5)
        idx = torch.arange(N, device=qf.device)
        lag = idx[:, None] - idx[None, :]
        same_doc = (doc_start[:, None] == doc_start[None, :])
        valid = same_doc & (lag >= 0)
        if is_sliding:
            valid = valid & (lag < window)
        rel_logits = torch.matmul(rf, Pf.t())  # [N, H, REL]
        lag_clamped = lag.clamp(0, rel_ext - 1)
        in_rel = valid & (lag < rel_ext)
        bias = torch.gather(
            rel_logits.permute(1, 0, 2),
            2,
            lag_clamped.unsqueeze(0).expand(H, N, N),
        )
        sc = sc + torch.where(in_rel.unsqueeze(0), bias, torch.zeros_like(bias))
        sc = sc.masked_fill(~valid.unsqueeze(0), float("-inf"))
        return sc, in_rel, lag_clamped

    def _cpu_band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext):
        N, H, HD = q.shape
        rep = H // k.shape[1]
        sc, _, _ = _band_scores(q.float(), k.float(), r.float(), P.float(), doc_start, is_sliding, window, rel_ext)
        sinks_col = sinks_f.float().t().unsqueeze(-1)  # [H, N, 1]
        sc_aug = torch.cat([sc, sinks_col], dim=-1)
        lse = torch.logsumexp(sc_aug, dim=-1).t().contiguous()  # [N, H]
        p = torch.exp(sc - lse.t().unsqueeze(-1))
        vs = v.float().repeat_interleave(rep, dim=1)
        out = torch.einsum("hqk,khd->qhd", p, vs).to(q.dtype).contiguous()
        return out, lse

    def _cpu_band_bwd(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
        N, H, HD = q.shape
        KV = k.shape[1]
        rep = H // KV
        DR = r.shape[-1]
        qf, kf, vf, rf, Pf, dof = q.float(), k.float(), v.float(), r.float(), P.float(), do.float()
        sc, in_rel, lag_clamped = _band_scores(qf, kf, rf, Pf, doc_start, is_sliding, window, rel_ext)
        p = torch.exp(sc - lse.float().t().unsqueeze(-1))  # [H, N, N] using MERGED lse!
        vs = vf.repeat_interleave(rep, dim=1)
        ks = kf.repeat_interleave(rep, dim=1)
        dp = torch.einsum("qhd,khd->hqk", dof, vs)
        ds = p * (dp - delta.float().t().unsqueeze(-1))    # [H, N, N] using MERGED delta!
        scale = HD ** -0.5
        dq = (torch.einsum("hqk,khd->qhd", ds, ks) * scale).to(q.dtype)
        dk = (torch.einsum("hqk,qhd->khd", ds, qf) * scale).view(N, KV, rep, HD).sum(2).to(k.dtype)
        dv = torch.einsum("hqk,qhd->khd", p, dof).view(N, KV, rep, HD).sum(2).to(v.dtype)
        ds_rel = torch.where(in_rel.unsqueeze(0), ds, torch.zeros_like(ds))
        d_rel_logits = torch.zeros((H, N, rel_ext), dtype=torch.float32, device=q.device)
        d_rel_logits.scatter_add_(2, lag_clamped.unsqueeze(0).expand(H, N, N), ds_rel)
        d_rel_nhr = d_rel_logits.permute(1, 0, 2).contiguous()  # [N, H, REL]
        dr = torch.matmul(d_rel_nhr, Pf).to(r.dtype)
        dP = torch.matmul(d_rel_nhr.reshape(-1, rel_ext).t(), rf.reshape(-1, DR))
        return dq, dk, dv, dr, dP

    IAF._band_fwd = _cpu_band_fwd
    IAF._band_bwd = _cpu_band_bwd


def run_unit_tests(sub_dir: str):
    sys.path.insert(0, os.path.abspath(sub_dir))

    import torch
    import torch.nn.functional as F
    import model as M
    import inkling_attn_fused as IAF
    try:
        import sr20_full_attn_bwd as SR20
    except ImportError:
        SR20 = None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        _install_cpu_band_shim(IAF)

    rel_ext = 64 if device.type == "cpu" else 1024
    window_slide = rel_ext
    n_tok = 256 if device.type == "cpu" else 4096
    window_full = n_tok

    if device.type == "cpu":
        regimes = [
            ("m_far0_all_short", [0, 48, 96, 160, 224, 256], False, window_full),
            ("m_far1_single_doc", [0, 256], False, window_full),
            ("m_far1_short_long_short", [0, 40, 220, 256], False, window_full),
            ("m_far3_multi_long", [0, 96, 112, 192, 256], False, window_full),
            ("sliding_ctrl", [0, 40, 220, 256], True, window_slide),
        ]
    else:
        regimes = [
            ("m_far0_all_short", [0, 512, 1280, 2048, 3072, 4096], False, window_full),
            ("m_far1_single_doc", [0, 4096], False, window_full),
            ("m_far1_short_long_short", [0, 512, 3584, 4096], False, window_full),
            ("m_far2_multi_long", [0, 1792, 2048, 4096], False, window_full),
            ("sliding_ctrl", [0, 512, 3584, 4096], True, window_slide),
        ]

    # 1. Test full attention SPLIT_FAR fwd + bwd + inference_mode->enable_grad->no_grad ordering
    for dtype_name, dt, rtol_rms, rtol_mx in [
        ("fp32", torch.float32, 2e-5, 2e-4),
        ("bf16", torch.bfloat16, 8e-3, 5e-2),
    ]:
        if device.type == "cuda" and dtype_name == "fp32":
            # Gluon/FA3 CUDA kernels operate on bf16/fp16; fp32 is tested against _far_fwd_torch/_far_bwd_torch via v3 if needed
            continue
        for shape_name, D, H, KV, hd, d_rel in LADDER_SHAPES:
            for reg_name, cu_list, is_sliding, win in regimes:
                g = torch.Generator(device="cpu").manual_seed(1337 + H * 17 + hd + len(cu_list))
                q0 = torch.randn((n_tok, H, hd), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
                k0 = torch.randn((n_tok, KV, hd), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
                v0 = torch.randn((n_tok, KV, hd), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
                r0 = torch.randn((n_tok, H, d_rel), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
                P0 = (torch.randn((rel_ext, d_rel), generator=g, dtype=torch.float32) * 0.5).to(device=device, dtype=torch.float32)
                s0 = (torch.randn((n_tok, H), generator=g, dtype=torch.float32) * 0.5).to(device=device, dtype=torch.float32)
                dout = torch.randn((n_tok, H, hd), generator=g, dtype=torch.float32).to(device=device, dtype=dt)

                cu = torch.tensor(cu_list, dtype=torch.int32, device=device)
                doc_start, doc_end = _build_doc_bounds_from_cu(cu, n_tok)

                # Call inference_mode FIRST to prove cached buffers never poison subsequent autograd calls!
                with torch.inference_mode():
                    out_im = IAF.inkling_attn_fused(
                        q0.clone(), k0.clone(), v0.clone(), r0.clone(), P0.clone(), s0.clone(),
                        doc_start.clone(), doc_end.clone(), is_sliding, win, rel_ext, cu_seqlens=cu.clone()
                    )

                qr = q0.detach().float().requires_grad_(True)
                kr = k0.detach().float().requires_grad_(True)
                vr = v0.detach().float().requires_grad_(True)
                rr = r0.detach().float().requires_grad_(True)
                Pr = P0.detach().float().requires_grad_(True)
                sr = s0.detach().float().requires_grad_(True)
                out_ref = M.inkling_attn_ref(qr, kr, vr, rr, Pr, sr, cu, is_sliding, win, rel_ext)
                out_ref.backward(dout.float())

                for pass_cu in (cu, None):
                    qc = q0.detach().clone().requires_grad_(True)
                    kc = k0.detach().clone().requires_grad_(True)
                    vc = v0.detach().clone().requires_grad_(True)
                    rc = r0.detach().clone().requires_grad_(True)
                    Pc = P0.detach().clone().requires_grad_(True)
                    sc = s0.detach().clone().requires_grad_(True)
                    out_cand = IAF.inkling_attn_fused(
                        qc, kc, vc, rc, Pc, sc, doc_start, doc_end, is_sliding, win, rel_ext, cu_seqlens=pass_cu
                    )
                    out_cand.backward(dout)

                    for cname, cand_t, ref_t in [
                        ("out", out_cand, out_ref),
                        ("dq", qc.grad, qr.grad),
                        ("dk", kc.grad, kr.grad),
                        ("dv", vc.grad, vr.grad),
                        ("dr", rc.grad, rr.grad),
                        ("dP", Pc.grad, Pr.grad),
                        ("dsinks", sc.grad, sr.grad),
                    ]:
                        rms, mx, abs_mx = _rel_errs(cand_t, ref_t)
                        if not (rms <= rtol_rms and mx <= rtol_mx):
                            raise AssertionError(
                                f"FAIL [{dtype_name}][{shape_name}][{reg_name}][cu={pass_cu is not None}] {cname}: "
                                f"rms={rms:.3e} (lim {rtol_rms:.1e}), max_rel={mx:.3e} (lim {rtol_mx:.1e}), abs={abs_mx:.3e}"
                            )
                    if pass_cu is not None:
                        assert torch.equal(out_cand.detach(), out_im), f"inference_mode mismatch on {shape_name}/{reg_name}"

                with torch.no_grad():
                    out_ng = IAF.inkling_attn_fused(
                        q0, k0, v0, r0, P0, s0, doc_start, doc_end, is_sliding, win, rel_ext, cu_seqlens=cu
                    )
                assert torch.equal(out_im, out_ng), f"no_grad mismatch on {shape_name}/{reg_name}"

        print(f"PASS [attn {dtype_name}] all 4 ladder shapes x 5 regimes (inference_mode->autograd->no_grad, cu & non-cu)")

    # 2. Test full_q_sink_rel_proj (16-aligned horizontal [wq; wsink_pad; wrel] single GEMM) across all 4 ladder shapes
    if SR20 is not None:
        for dtype_name, dt, tol_rms, tol_mx in [
            ("fp32", torch.float32, 1e-6, 1e-5),
            ("bf16", torch.bfloat16, 4e-3, 2e-2),
        ]:
            for shape_name, D, H, KV, hd, d_rel in LADDER_SHAPES:
                g = torch.Generator(device="cpu").manual_seed(4242 + D + H)
                x0 = torch.randn((128, D), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
                wq0 = (torch.randn((H * hd, D), generator=g, dtype=torch.float32) * 0.02).to(device=device)
                ws0 = (torch.randn((H, D), generator=g, dtype=torch.float32) * 0.02).to(device=device)
                wr0 = (torch.randn((H * d_rel, D), generator=g, dtype=torch.float32) * 0.02).to(device=device)
                gq = torch.randn((128, H, hd), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
                gs = torch.randn((128, H), generator=g, dtype=torch.float32).to(device=device)
                gr = torch.randn((128, H, d_rel), generator=g, dtype=torch.float32).to(device=device, dtype=dt)

                # Reference 3-GEMM FP32
                xr = x0.detach().float().requires_grad_(True)
                wqr = wq0.detach().float().requires_grad_(True)
                wsr = ws0.detach().float().requires_grad_(True)
                wrr = wr0.detach().float().requires_grad_(True)
                qr_raw = F.linear(xr, wqr).view(128, H, hd)
                sr_out = F.linear(xr, wsr).float()
                rr_raw = F.linear(xr, wrr).view(128, H, d_rel)
                loss_r = (qr_raw * gq.float()).sum() + (sr_out * gs.float()).sum() + (rr_raw * gr.float()).sum()
                loss_r.backward()

                # Candidate 16-aligned horizontal 1-GEMM
                with torch.inference_mode():
                    qi_raw, si_out, ri_raw = SR20.full_q_sink_rel_proj(x0.clone(), wq0, ws0, wr0, H, hd, d_rel)
                xc = x0.detach().clone().requires_grad_(True)
                wqc = wq0.detach().clone().requires_grad_(True)
                wsc = ws0.detach().clone().requires_grad_(True)
                wrc = wr0.detach().clone().requires_grad_(True)
                qc_raw, sc_out, rc_raw = SR20.full_q_sink_rel_proj(xc, wqc, wsc, wrc, H, hd, d_rel)
                assert torch.equal(qc_raw.detach(), qi_raw) and torch.equal(sc_out.detach(), si_out) and torch.equal(rc_raw.detach(), ri_raw)
                loss_c = (qc_raw.float() * gq.float()).sum() + (sc_out * gs.float()).sum() + (rc_raw.float() * gr.float()).sum()
                loss_c.backward()

                for cname, ct, rt in [
                    ("q_raw", qc_raw, qr_raw),
                    ("sinks", sc_out, sr_out),
                    ("rel_raw", rc_raw, rr_raw),
                    ("dx", xc.grad, xr.grad),
                    ("dwq", wqc.grad, wqr.grad),
                    ("dwsink", wsc.grad, wsr.grad),
                    ("dwrel", wrc.grad, wrr.grad),
                ]:
                    rms, mx, _ = _rel_errs(ct, rt)
                    if not (rms <= tol_rms and mx <= tol_mx):
                        raise AssertionError(f"FAIL [qsr {dtype_name}][{shape_name}] {cname}: rms={rms:.3e}, max_rel={mx:.3e}")

            print(f"PASS [full_q_sink_rel_proj {dtype_name}] all 4 ladder shapes (656 / 976 / 1296 / 2320 aligned cols)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sub_dir", nargs="?", default="/workspace/a3_partc_smoke")
    args = ap.parse_args()
    run_unit_tests(args.sub_dir)
