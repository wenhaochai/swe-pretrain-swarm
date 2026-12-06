"""H100 unit-test verification and 4-shape microbenchmark suite for sr35_static_sconv_kv (Area A4 Part C)."""
from __future__ import annotations

import atexit
import json
import os
import torch

import model as M
import inkling_static_sconv
import sr35_static_sconv_kv as kv_mod

_SMOKE_SUMMARY_LINES: list[str] = []


def _atexit_smoke_summary() -> None:
    for ln in _SMOKE_SUMMARY_LINES:
        print("[sr35-a4-kv summary] " + ln, flush=True)


atexit.register(_atexit_smoke_summary)


LADDER_SHAPES = [
    # (name, N_micro, n_micro, n_sliding, act_ckpt, D, H, KV, hd, qk_clip)
    ("130M", 65536, 1, 10, False, 512,  8,  2, 64,  16.0),
    ("300M", 65536, 1, 10, False, 768,  12, 4, 64,  16.0),
    ("520M", 32768, 4, 20, False, 1024, 16, 4, 64,  16.0),
    ("1.2B", 32768, 4, 15, True,  2048, 16, 4, 128, 16.0),
]


def _make_doc_masks(N: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if N == 0:
        z = torch.zeros((0, 1), dtype=torch.float32, device=device)
        return z, z, z
    seg = torch.zeros(N, dtype=torch.int32, device=device)
    for pos in range(1024, N, 1024):
        seg[pos:] += 1
    if N > 17:
        seg[17:] += 1
    s1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if N > 1 else torch.zeros((0, 1), device=device)
    s2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if N > 2 else torch.zeros((0, 1), device=device)
    s3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if N > 3 else torch.zeros((0, 1), device=device)
    return s1, s2, s3


def run_fp32_and_bf16_unit_tests(device: torch.device) -> dict:
    """Acceptance gate (a) + (d): FP32 & BF16 fwd+bwd + inference_mode across all 4 ladder shapes."""
    summary = {}
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_bwd_map = dict(inkling_static_sconv.BWD_IMPL)
    try:
        if device.type == "cuda":
            ch_all, _ = inkling_static_sconv.select_bwd_impl(device, [128, 256, 512], N=2048, iters=10)
            inkling_static_sconv.BWD_IMPL.update(ch_all)

        # 1. Op-level FP32 & BF16 tests across C_kv in {128, 256, 512} + edge lengths
        max_fp32_fwd = 0.0
        max_fp32_dkv = 0.0
        max_fp32_dw = 0.0
        max_bf16_vs_stock_fwd = 0.0
        max_bf16_vs_stock_dkv = 0.0
        max_bf16_ulp_vs_stock_dkv = 0
        max_bf16_ulp_vs_fp32_dkv = 0

        for C in (128, 256, 512):
            for N in (0, 1, 2, 3, 5, 7, 129, 2048):
                s1, s2, s3 = _make_doc_masks(N, device)
                for dtype in (torch.float32, torch.bfloat16):
                    g = torch.Generator(device=device).manual_seed(7000 + C * 31 + N * 7 + (1 if dtype == torch.bfloat16 else 0))
                    k0 = torch.randn((N, C), dtype=dtype, device=device, generator=g)
                    v0 = torch.randn((N, C), dtype=dtype, device=device, generator=g)
                    wk0 = torch.randn((4, 1, C), dtype=torch.float32, device=device, generator=g) * 0.25
                    wv0 = torch.randn((4, 1, C), dtype=torch.float32, device=device, generator=g) * 0.25
                    gk = torch.randn((N, C), dtype=dtype, device=device, generator=g)
                    gv = torch.randn((N, C), dtype=dtype, device=device, generator=g)

                    # PyTorch pure-FP32 reference (unrounded intermediate inputs when dtype=bf16 cast to fp32)
                    k_ref = k0.detach().float().requires_grad_(True)
                    v_ref = v0.detach().float().requires_grad_(True)
                    wk_ref = wk0.detach().clone().requires_grad_(True)
                    wv_ref = wv0.detach().clone().requires_grad_(True)
                    ok_ref, ov_ref = kv_mod.static_sconv_kv_ref(k_ref, v_ref, wk_ref, wv_ref, s1, s2, s3)
                    if N > 0:
                        torch.autograd.backward((ok_ref, ov_ref), (gk.float(), gv.float()))

                    # Stock Triton op
                    k_st = k0.detach().clone().requires_grad_(True)
                    v_st = v0.detach().clone().requires_grad_(True)
                    wk_st = wk0.detach().clone().requires_grad_(True)
                    wv_st = wv0.detach().clone().requires_grad_(True)
                    ok_st = inkling_static_sconv.static_sconv(k_st, wk_st, s1, s2, s3)
                    ov_st = inkling_static_sconv.static_sconv(v_st, wv_st, s1, s2, s3)
                    if N > 0:
                        torch.autograd.backward((ok_st, ov_st), (gk, gv))

                    # Candidate paired custom op
                    k_cd = k0.detach().clone().requires_grad_(True)
                    v_cd = v0.detach().clone().requires_grad_(True)
                    wk_cd = wk0.detach().clone().requires_grad_(True)
                    wv_cd = wv0.detach().clone().requires_grad_(True)
                    ok_cd, ov_cd = kv_mod.static_sconv_kv(k_cd, v_cd, wk_cd, wv_cd, s1, s2, s3)
                    if N > 0:
                        torch.autograd.backward((ok_cd, ov_cd), (gk, gv))

                    if dtype == torch.float32 and N > 0:
                        f_err = max((ok_cd - ok_ref).abs().max().item(), (ov_cd - ov_ref).abs().max().item())
                        d_err = max((k_cd.grad - k_ref.grad).abs().max().item(), (v_cd.grad - v_ref.grad).abs().max().item())
                        w_err = max((wk_cd.grad - wk_ref.grad).abs().max().item(), (wv_cd.grad - wv_ref.grad).abs().max().item())
                        max_fp32_fwd = max(max_fp32_fwd, f_err)
                        max_fp32_dkv = max(max_fp32_dkv, d_err)
                        max_fp32_dw = max(max_fp32_dw, w_err)
                        assert f_err <= 1e-5, f"FP32 fwd err {f_err} at N={N}, C={C}"
                        assert d_err <= 1e-5, f"FP32 dkv err {d_err} at N={N}, C={C}"
                        assert w_err <= 1e-3, f"FP32 dw err {w_err} at N={N}, C={C}"
                    elif dtype == torch.bfloat16 and N > 0:
                        f_st = max((ok_cd.float() - ok_st.float()).abs().max().item(),
                                   (ov_cd.float() - ov_st.float()).abs().max().item())
                        d_st = max((k_cd.grad.float() - k_st.grad.float()).abs().max().item(),
                                   (v_cd.grad.float() - v_st.grad.float()).abs().max().item())
                        f_ulp = max(kv_mod.bf16_ulp_max(ok_cd, ok_st), kv_mod.bf16_ulp_max(ov_cd, ov_st))
                        d_ulp_st = max(kv_mod.bf16_ulp_max(k_cd.grad, k_st.grad), kv_mod.bf16_ulp_max(v_cd.grad, v_st.grad))
                        d_ulp_ref = max(
                            kv_mod.bf16_ulp_max(k_cd.grad, k_ref.grad.to(torch.bfloat16)),
                            kv_mod.bf16_ulp_max(v_cd.grad, v_ref.grad.to(torch.bfloat16)),
                        )
                        d_rel_st = max(
                            (k_cd.grad.float() - k_st.grad.float()).norm().item() / max(k_st.grad.float().norm().item(), 1e-12),
                            (v_cd.grad.float() - v_st.grad.float()).norm().item() / max(v_st.grad.float().norm().item(), 1e-12),
                        )
                        _, exp_kr = torch.frexp(k_ref.grad.double().abs())
                        _, exp_vr = torch.frexp(v_ref.grad.double().abs())
                        kb64 = torch.ldexp(torch.ones_like(exp_kr, dtype=torch.float64), exp_kr - 8) + 1e-6
                        vb64 = torch.ldexp(torch.ones_like(exp_vr, dtype=torch.float64), exp_vr - 8) + 1e-6
                        ok_ref_close = (
                            not bool(((k_cd.grad.double() - k_ref.grad.double()).abs() > kb64).any().item())
                            and not bool(((v_cd.grad.double() - v_ref.grad.double()).abs() > vb64).any().item())
                        )
                        max_bf16_vs_stock_fwd = max(max_bf16_vs_stock_fwd, f_st)
                        max_bf16_vs_stock_dkv = max(max_bf16_vs_stock_dkv, d_st)
                        max_bf16_ulp_vs_stock_dkv = max(max_bf16_ulp_vs_stock_dkv, d_ulp_st)
                        max_bf16_ulp_vs_fp32_dkv = max(max_bf16_ulp_vs_fp32_dkv, d_ulp_ref)
                        assert f_ulp == 0, f"BF16 fwd vs stock Triton ULP={f_ulp} ({f_st}) at N={N}, C={C}"
                        assert ok_ref_close, f"BF16 dkv vs FP32 ref >1-ULP mismatch (max_ulp={d_ulp_ref}) at N={N}, C={C}"
                        assert d_rel_st <= 2e-4, (
                            f"BF16 dkv vs stock Triton mismatch (abs={d_st}, rel={d_rel_st}, max_ulp={d_ulp_st}) at N={N}, C={C}"
                        )

                    with torch.inference_mode():
                        ok_im, ov_im = kv_mod.static_sconv_kv(k0, v0, wk0, wv0, s1, s2, s3)
                        assert torch.equal(ok_im, ok_cd.detach()) and torch.equal(ov_im, ov_cd.detach())

                    # Wave 2: zero-copy strided `static_sconv_kv_packed` must be 0-ULP bit-identical to `static_sconv_kv`
                    kv_pack0 = torch.cat((k0.detach(), v0.detach()), dim=-1).contiguous()
                    kv_pk = kv_pack0.clone().requires_grad_(True)
                    wk_pk = wk0.detach().clone().requires_grad_(True)
                    wv_pk = wv0.detach().clone().requires_grad_(True)
                    ok_pk, ov_pk = kv_mod.static_sconv_kv_packed(kv_pk, wk_pk, wv_pk, s1, s2, s3)
                    assert torch.equal(ok_pk, ok_cd.detach()) and torch.equal(ov_pk, ov_cd.detach()), (
                        f"packed fwd not 0-ULP vs unpacked at N={N}, C={C}, dtype={dtype}"
                    )
                    if N > 0:
                        torch.autograd.backward((ok_pk, ov_pk), (gk, gv))
                        assert torch.equal(kv_pk.grad[:, :C], k_cd.grad) and torch.equal(kv_pk.grad[:, C:], v_cd.grad), (
                            f"packed dkv not 0-ULP vs unpacked at N={N}, C={C}, dtype={dtype}"
                        )
                        assert torch.equal(wk_pk.grad, wk_cd.grad) and torch.equal(wv_pk.grad, wv_cd.grad), (
                            f"packed dw not 0-ULP vs unpacked at N={N}, C={C}, dtype={dtype}"
                        )
                    with torch.inference_mode():
                        ok_pim, ov_pim = kv_mod.static_sconv_kv_packed(kv_pack0, wk0, wv0, s1, s2, s3)
                        assert torch.equal(ok_pim, ok_cd.detach()) and torch.equal(ov_pim, ov_cd.detach())

        # 1b. Wave 3: sweep all FWD_KV_VARIANTS & BWD_KV_VARIANTS + _reduce_dw_kv epilogue on strided [N, 2*C]
        max_epilogue_diff = 0.0
        if device.type == "cuda":
            for C in (128, 256, 512):
                N_v = 301
                s1_v, s2_v, s3_v = _make_doc_masks(N_v, device)
                g_v = torch.Generator(device=device).manual_seed(8100 + C)
                kv_v0 = torch.randn((N_v, 2 * C), dtype=torch.bfloat16, device=device, generator=g_v)
                wk_v = torch.randn((4, 1, C), dtype=torch.float32, device=device, generator=g_v) * 0.25
                wv_v = torch.randn((4, 1, C), dtype=torch.float32, device=device, generator=g_v) * 0.25
                gk_v = torch.randn((N_v, C), dtype=torch.bfloat16, device=device, generator=g_v)
                gv_v = torch.randn((N_v, C), dtype=torch.bfloat16, device=device, generator=g_v)
                ok_v0, ov_v0 = kv_mod._launch_fwd_kv(
                    kv_v0[:, :C], kv_v0[:, C:], wk_v, wv_v, s1_v, s2_v, s3_v, impl="fused_u4_r64_bc64_w4"
                )
                dk_v0, dv_v0, dwk_v0, dwv_v0 = kv_mod._launch_bwd_kv(
                    kv_v0[:, :C], kv_v0[:, C:], wk_v, wv_v, s1_v, s2_v, s3_v, gk_v, gv_v, impl="fused_u4_r64_bc64_w4"
                )
                for fnm in kv_mod.FWD_KV_VARIANTS:
                    ok_i, ov_i = kv_mod._launch_fwd_kv(
                        kv_v0[:, :C], kv_v0[:, C:], wk_v, wv_v, s1_v, s2_v, s3_v, impl=fnm
                    )
                    assert torch.equal(ok_i, ok_v0) and torch.equal(ov_i, ov_v0), f"fwd variant {fnm} mismatch at C={C}"
                for bnm in kv_mod.BWD_KV_VARIANTS:
                    dk_i, dv_i, dwk_i, dwv_i = kv_mod._launch_bwd_kv(
                        kv_v0[:, :C], kv_v0[:, C:], wk_v, wv_v, s1_v, s2_v, s3_v, gk_v, gv_v, impl=bnm
                    )
                    assert torch.equal(dk_i, dk_v0) and torch.equal(dv_i, dv_v0), f"bwd variant {bnm} dkv mismatch at C={C}"
                    w_rel = max(
                        (dwk_i - dwk_v0).norm().item() / max(dwk_v0.norm().item(), 1e-12),
                        (dwv_i - dwv_v0).norm().item() / max(dwv_v0.norm().item(), 1e-12),
                    )
                    assert w_rel <= 1e-5, f"bwd variant {bnm} dw rel={w_rel} at C={C}"
                part_v = torch.randn((256, 8, C), dtype=torch.float32, device=device, generator=g_v)
                dwk_ep, dwv_ep = kv_mod._reduce_dw_kv(part_v, wk_v, wv_v)
                s_ref = part_v.sum(dim=0)
                ep_diff = max(
                    (dwk_ep - s_ref[:4].view_as(wk_v)).abs().max().item(),
                    (dwv_ep - s_ref[4:].view_as(wv_v)).abs().max().item(),
                )
                max_epilogue_diff = max(max_epilogue_diff, ep_diff)
                assert ep_diff <= 1e-5, f"_reduce_dw_kv diff={ep_diff} at C={C}"

        # 2. Full _sliding_attn_pre_kv vs _sliding_attn_pre_stock across all 4 ladder shapes (IEEE FP32 + BF16 + inference_mode)
        max_pre_fp32_out = 0.0
        max_pre_fp32_grad = 0.0
        max_pre_bf16_grad_rel = 0.0
        for name, _, _, _, _, D, H, KV, hd, qk_clip in LADDER_SHAPES:
            N = 512
            d_rel = 16
            rel_clip = 8.0
            eps = 1e-6
            s1, s2, s3 = _make_doc_masks(N, device)
            for dtype in (torch.float32, torch.bfloat16):
                g = torch.Generator(device=device).manual_seed(9100 + D + (1 if dtype == torch.bfloat16 else 0))
                x_base = torch.randn((N, D), dtype=dtype, device=device, generator=g) * 0.5
                wq0 = torch.randn((H * hd, D), dtype=torch.float32, device=device, generator=g) * (D ** -0.5)
                qs0 = torch.ones((H * hd,), dtype=torch.float32, device=device)
                wk0 = torch.randn((KV * hd, D), dtype=torch.float32, device=device, generator=g) * (D ** -0.5)
                ksw0 = torch.randn((4, 1, KV * hd), dtype=torch.float32, device=device, generator=g) * 0.05
                wv0 = torch.randn((KV * hd, D), dtype=torch.float32, device=device, generator=g) * (D ** -0.5)
                vsw0 = torch.randn((4, 1, KV * hd), dtype=torch.float32, device=device, generator=g) * 0.05
                wsink0 = torch.randn((H, D), dtype=torch.float32, device=device, generator=g) * (D ** -0.5)
                wrel0 = torch.randn((H * d_rel, D), dtype=torch.float32, device=device, generator=g) * (D ** -0.5)
                rs0 = torch.ones((H * d_rel,), dtype=torch.float32, device=device)

                gq = torch.randn((N, H, hd), dtype=dtype, device=device, generator=g)
                gk = torch.randn((N, KV, hd), dtype=dtype, device=device, generator=g)
                gv = torch.randn((N, KV, hd), dtype=dtype, device=device, generator=g)
                grel = torch.randn((N, H, d_rel), dtype=dtype, device=device, generator=g)
                gsink = torch.randn((N, H), dtype=torch.float32, device=device, generator=g)

                def _run(fn):
                    t_list = [
                        x_base.detach().clone().requires_grad_(True),
                        wq0.detach().clone().requires_grad_(True),
                        qs0.detach().clone().requires_grad_(True),
                        wk0.detach().clone().requires_grad_(True),
                        ksw0.detach().clone().requires_grad_(True),
                        wv0.detach().clone().requires_grad_(True),
                        vsw0.detach().clone().requires_grad_(True),
                        wsink0.detach().clone().requires_grad_(True),
                        wrel0.detach().clone().requires_grad_(True),
                        rs0.detach().clone().requires_grad_(True),
                    ]
                    xi, wq, qs, wk, ksw, wv, vsw, wsink, wrel, rs = t_list
                    outs = fn(
                        xi, xi, xi, wq, qs, wk, ksw, wv, vsw, wsink, wrel, rs,
                        s1, s2, s3, H, KV, hd, d_rel, qk_clip, rel_clip, eps,
                    )
                    loss = (
                        (outs[0].float() * gq.float()).sum()
                        + (outs[1].float() * gk.float()).sum()
                        + (outs[2].float() * gv.float()).sum()
                        + (outs[3].float() * grel.float()).sum()
                        + (outs[4].float() * gsink.float()).sum()
                    )
                    loss.backward()
                    return outs, [t.grad for t in t_list]

                if dtype == torch.float32:
                    # Force true IEEE FP32 sgemm (`train.py` enables allow_tf32 globally, where 10-bit TF32
                    # input rounding has 2^-10 ~ 1e-3 steps on 1-ULP FP32 differences).
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False
                    try:
                        outs_st, grads_st = _run(M._sliding_attn_pre_stock)
                        outs_kv, grads_kv = _run(M._sliding_attn_pre_kv)
                        with torch.inference_mode():
                            outs_im = M._sliding_attn_pre_kv(
                                x_base, x_base, x_base, wq0, qs0, wk0, ksw0, wv0, vsw0, wsink0, wrel0, rs0,
                                s1, s2, s3, H, KV, hd, d_rel, qk_clip, rel_clip, eps,
                            )
                    finally:
                        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
                else:
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False
                    try:
                        x_f32_save = x_base
                        x_base = x_f32_save.float()
                        outs_f32, grads_f32 = _run(M._sliding_attn_pre_stock)
                        x_base = x_f32_save
                    finally:
                        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
                    outs_st, grads_st = _run(M._sliding_attn_pre_stock)
                    outs_kv, grads_kv = _run(M._sliding_attn_pre_kv)
                    with torch.inference_mode():
                        outs_im = M._sliding_attn_pre_kv(
                            x_base, x_base, x_base, wq0, qs0, wk0, ksw0, wv0, vsw0, wsink0, wrel0, rs0,
                            s1, s2, s3, H, KV, hd, d_rel, qk_clip, rel_clip, eps,
                        )

                out_err = max((a.float() - b.float()).abs().max().item() for a, b in zip(outs_kv, outs_st))
                out_rel_err = max(
                    (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-12)
                    for a, b in zip(outs_kv, outs_st)
                )
                grad_err = max((a.float() - b.float()).abs().max().item() for a, b in zip(grads_kv, grads_st))
                grad_rel_err = max(
                    (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-12)
                    for a, b in zip(grads_kv, grads_st)
                )
                if dtype == torch.float32:
                    max_pre_fp32_out = max(max_pre_fp32_out, out_err)
                    max_pre_fp32_grad = max(max_pre_fp32_grad, grad_err)
                    assert out_rel_err <= 1e-5 and out_err <= 1e-4, (
                        f"_sliding_attn_pre FP32 out rel={out_rel_err} abs={out_err} at {name}"
                    )
                    assert grad_rel_err <= 1e-5 and grad_err <= 5e-4, (
                        f"_sliding_attn_pre FP32 grad rel={grad_rel_err} abs={grad_err} at {name}"
                    )
                else:
                    st_grad_rel_f32 = max(
                        (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-12)
                        for a, b in zip(grads_st, grads_f32)
                    )
                    kv_grad_rel_f32 = max(
                        (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-12)
                        for a, b in zip(grads_kv, grads_f32)
                    )
                    max_pre_bf16_grad_rel = max(max_pre_bf16_grad_rel, kv_grad_rel_f32)
                    assert out_rel_err <= 1.5e-3, (
                        f"_sliding_attn_pre BF16 out rel err {out_rel_err} (abs {out_err}) at {name}"
                    )
                    assert kv_grad_rel_f32 <= max(4.5e-3, 1.05 * st_grad_rel_f32) and grad_rel_err <= 5.0e-3, (
                        f"_sliding_attn_pre BF16 grad rel_f32={kv_grad_rel_f32} (stock={st_grad_rel_f32}, vs_st={grad_rel_err}) at {name}"
                    )

                for a, b in zip(outs_im, outs_kv):
                    assert torch.equal(a, b.detach())

                # Also verify unpacked fallback when `k_in is not v_in` (`messages is not None`)
                v_sep = x_base.detach().clone()
                with torch.inference_mode():
                    outs_sep_kv = M._sliding_attn_pre_kv(
                        x_base, x_base, v_sep, wq0, qs0, wk0, ksw0, wv0, vsw0, wsink0, wrel0, rs0,
                        s1, s2, s3, H, KV, hd, d_rel, qk_clip, rel_clip, eps,
                    )
                    outs_sep_st = M._sliding_attn_pre_stock(
                        x_base, x_base, v_sep, wq0, qs0, wk0, ksw0, wv0, vsw0, wsink0, wrel0, rs0,
                        s1, s2, s3, H, KV, hd, d_rel, qk_clip, rel_clip, eps,
                    )
                if dtype == torch.bfloat16:
                    for a, b in zip(outs_sep_kv, outs_sep_st):
                        assert torch.equal(a, b), f"unpacked fallback (`k_in is not v_in`) mismatch at {name}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(prev_bwd_map)

    summary["unit_tests"] = {
        "ok": True,
        "max_fp32_fwd": max_fp32_fwd,
        "max_fp32_dkv": max_fp32_dkv,
        "fp32_op_max_dx": max_fp32_dkv,
        "max_fp32_dw": max_fp32_dw,
        "max_bf16_vs_stock_fwd": max_bf16_vs_stock_fwd,
        "max_bf16_vs_stock_dkv": max_bf16_vs_stock_dkv,
        "max_bf16_ulp_vs_stock_dkv": max_bf16_ulp_vs_stock_dkv,
        "max_bf16_ulp_vs_fp32_dkv": max_bf16_ulp_vs_fp32_dkv,
        "max_pre_fp32_out": max_pre_fp32_out,
        "max_pre_fp32_grad": max_pre_fp32_grad,
        "max_pre_bf16_grad_rel": max_pre_bf16_grad_rel,
        "n_fwd_variants_verified": len(kv_mod.FWD_KV_VARIANTS),
        "n_bwd_variants_verified": len(kv_mod.BWD_KV_VARIANTS),
        "max_epilogue_diff": max_epilogue_diff,
    }
    return summary


def run_four_shape_bench(device: torch.device, warmup: int = 8, iters: int = 30, compile_pre: bool = False) -> dict:
    """Benchmark stock 2x static_sconv vs sr35 static_sconv_kv (and optionally compiled _sliding_attn_pre) on 4 shapes."""
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    bench = {}

    prev_bwd_map = dict(inkling_static_sconv.BWD_IMPL)
    prev_fwd_kv = kv_mod.FWD_KV_IMPL
    prev_bwd_kv = kv_mod.BWD_KV_IMPL
    prev_fwd_by_c = dict(kv_mod.FWD_KV_BY_C)
    prev_bwd_by_c = dict(kv_mod.BWD_KV_BY_C)
    prev_fwd_by_nc = dict(kv_mod.FWD_KV_BY_NC)
    prev_bwd_by_nc = dict(kv_mod.BWD_KV_BY_NC)
    prev_pk_by_c = dict(kv_mod.PACKED_KV_BY_C)
    prev_pk_by_cd = dict(kv_mod.PACKED_KV_BY_CD)

    try:
        for name, N, n_micro, n_sl, act_ckpt, D, H, KV, hd, qk_clip in LADDER_SHAPES:
            if compile_pre:
                torch._dynamo.reset()
                comp_stock = torch.compile(M._sliding_attn_pre_stock)
                comp_kv = torch.compile(M._sliding_attn_pre_kv)
            else:
                comp_stock = None
                comp_kv = None
            C = KV * hd
            ch, _ = inkling_static_sconv.select_bwd_impl(device, [C], N=N, iters=20)
            inkling_static_sconv.BWD_IMPL.update(ch)
            fwd_impl, bwd_impl, kv_sel_stats = kv_mod.select_kv_impl(N, C, device=device, warmup=6, iters=30, D=D)
            e2e_sel = kv_sel_stats.get("e2e", {})

            s1, s2, s3 = _make_doc_masks(N, device)
            g = torch.Generator(device=device).manual_seed(4200 + C)
            k = torch.randn((N, C), dtype=torch.bfloat16, device=device, generator=g, requires_grad=True)
            v = torch.randn((N, C), dtype=torch.bfloat16, device=device, generator=g, requires_grad=True)
            wk = (torch.randn((4, 1, C), dtype=torch.float32, device=device, generator=g) * 0.1).requires_grad_(True)
            wv = (torch.randn((4, 1, C), dtype=torch.float32, device=device, generator=g) * 0.1).requires_grad_(True)
            gk = torch.randn((N, C), dtype=torch.bfloat16, device=device, generator=g)
            gv = torch.randn((N, C), dtype=torch.bfloat16, device=device, generator=g)

            # Op-level FWD timing
            with torch.no_grad():
                for _ in range(warmup):
                    _ = inkling_static_sconv.static_sconv(k, wk, s1, s2, s3)
                    _ = inkling_static_sconv.static_sconv(v, wv, s1, s2, s3)
                torch.cuda.synchronize()
                s_ev.record()
                for _ in range(iters):
                    _ = inkling_static_sconv.static_sconv(k, wk, s1, s2, s3)
                    _ = inkling_static_sconv.static_sconv(v, wv, s1, s2, s3)
                e_ev.record()
                torch.cuda.synchronize()
                st_fwd_us = s_ev.elapsed_time(e_ev) * 1000.0 / iters

                for _ in range(warmup):
                    _ = kv_mod.static_sconv_kv(k, v, wk, wv, s1, s2, s3)
                torch.cuda.synchronize()
                s_ev.record()
                for _ in range(iters):
                    _ = kv_mod.static_sconv_kv(k, v, wk, wv, s1, s2, s3)
                e_ev.record()
                torch.cuda.synchronize()
                kv_fwd_us = s_ev.elapsed_time(e_ev) * 1000.0 / iters

            # Op-level FWD+BWD timing
            for _ in range(warmup):
                ok = inkling_static_sconv.static_sconv(k, wk, s1, s2, s3)
                ov = inkling_static_sconv.static_sconv(v, wv, s1, s2, s3)
                torch.autograd.backward((ok, ov), (gk, gv))
                k.grad = v.grad = wk.grad = wv.grad = None
            torch.cuda.synchronize()
            s_ev.record()
            for _ in range(iters):
                ok = inkling_static_sconv.static_sconv(k, wk, s1, s2, s3)
                ov = inkling_static_sconv.static_sconv(v, wv, s1, s2, s3)
                torch.autograd.backward((ok, ov), (gk, gv))
                k.grad = v.grad = wk.grad = wv.grad = None
            e_ev.record()
            torch.cuda.synchronize()
            st_fb_us = s_ev.elapsed_time(e_ev) * 1000.0 / iters

            for _ in range(warmup):
                ok, ov = kv_mod.static_sconv_kv(k, v, wk, wv, s1, s2, s3)
                torch.autograd.backward((ok, ov), (gk, gv))
                k.grad = v.grad = wk.grad = wv.grad = None
            torch.cuda.synchronize()
            s_ev.record()
            for _ in range(iters):
                ok, ov = kv_mod.static_sconv_kv(k, v, wk, wv, s1, s2, s3)
                torch.autograd.backward((ok, ov), (gk, gv))
                k.grad = v.grad = wk.grad = wv.grad = None
            e_ev.record()
            torch.cuda.synchronize()
            kv_fb_us = s_ev.elapsed_time(e_ev) * 1000.0 / iters

            pre_st_us = 0.0
            pre_kv_us = 0.0
            if compile_pre and comp_stock is not None and comp_kv is not None:
                d_rel = 16
                x_in = torch.randn((N, D), dtype=torch.bfloat16, device=device, generator=g, requires_grad=True)
                wq = (torch.randn((H * hd, D), dtype=torch.float32, device=device, generator=g) * (D ** -0.5)).requires_grad_(True)
                qs = torch.ones((H * hd,), dtype=torch.float32, device=device, requires_grad=True)
                wk_l = (torch.randn((C, D), dtype=torch.float32, device=device, generator=g) * (D ** -0.5)).requires_grad_(True)
                wv_l = (torch.randn((C, D), dtype=torch.float32, device=device, generator=g) * (D ** -0.5)).requires_grad_(True)
                wsink = (torch.randn((H, D), dtype=torch.float32, device=device, generator=g) * (D ** -0.5)).requires_grad_(True)
                wrel = (torch.randn((H * d_rel, D), dtype=torch.float32, device=device, generator=g) * (D ** -0.5)).requires_grad_(True)
                rs = torch.ones((H * d_rel,), dtype=torch.float32, device=device, requires_grad=True)
                gq_p = torch.randn((N, H, hd), dtype=torch.bfloat16, device=device, generator=g)
                gk_p = torch.randn((N, KV, hd), dtype=torch.bfloat16, device=device, generator=g)
                gv_p = torch.randn((N, KV, hd), dtype=torch.bfloat16, device=device, generator=g)
                grel_p = torch.randn((N, H, d_rel), dtype=torch.bfloat16, device=device, generator=g)
                gsink_p = torch.randn((N, H), dtype=torch.float32, device=device, generator=g)
                grad_list = [x_in, wq, qs, wk_l, wk, wv_l, wv, wsink, wrel, rs]

                pre_iters = 20 if D >= 2048 else 30

                def _time_pre(fn):
                    for _ in range(6):
                        outs = fn(
                            x_in, x_in, x_in, wq, qs, wk_l, wk, wv_l, wv, wsink, wrel, rs,
                            s1, s2, s3, H, KV, hd, d_rel, qk_clip, 8.0, 1e-6,
                        )
                        torch.autograd.backward(outs, (gq_p, gk_p, gv_p, grel_p, gsink_p))
                        for t in grad_list:
                            t.grad = None
                    torch.cuda.synchronize()
                    s_ev.record()
                    for _ in range(pre_iters):
                        outs = fn(
                            x_in, x_in, x_in, wq, qs, wk_l, wk, wv_l, wv, wsink, wrel, rs,
                            s1, s2, s3, H, KV, hd, d_rel, qk_clip, 8.0, 1e-6,
                        )
                        torch.autograd.backward(outs, (gq_p, gk_p, gv_p, grel_p, gsink_p))
                        for t in grad_list:
                            t.grad = None
                    e_ev.record()
                    torch.cuda.synchronize()
                    return s_ev.elapsed_time(e_ev) * 1000.0 / pre_iters

                pre_st_us = _time_pre(comp_stock)
                pre_kv_us = _time_pre(comp_kv)
                del x_in, wq, qs, wk_l, wv_l, wsink, wrel, rs, gq_p, gk_p, gv_p, grel_p, gsink_p

            calls = n_sl * n_micro
            st_bwd_us = st_fb_us - st_fwd_us
            kv_bwd_us = kv_fb_us - kv_fwd_us
            if act_ckpt:
                step_op_saved_ms = calls * ((2.0 * st_fwd_us + st_bwd_us) - (2.0 * kv_fwd_us + kv_bwd_us)) / 1000.0
            else:
                step_op_saved_ms = calls * (st_fb_us - kv_fb_us) / 1000.0

            e2e_unp_us = float(e2e_sel.get("unpacked_us", 0.0))
            e2e_pk_us = float(e2e_sel.get("packed_us", 0.0))
            pk_on = bool(e2e_sel.get("packed", 1.0) > 0.5)
            gemm_pack_saved_ms = (
                calls * max(0.0, e2e_unp_us - e2e_pk_us) / 1000.0 if pk_on and e2e_pk_us > 0 else 0.0
            )
            bench[name] = {
                "N_micro": N,
                "C_kv": C,
                "fwd_impl": fwd_impl,
                "bwd_impl": bwd_impl,
                "stock_fwd_us": round(st_fwd_us, 2),
                "kv_fwd_us": round(kv_fwd_us, 2),
                "fwd_speedup": round(st_fwd_us / max(kv_fwd_us, 1e-6), 3),
                "stock_bwd_us": round(st_bwd_us, 2),
                "kv_bwd_us": round(kv_bwd_us, 2),
                "bwd_speedup": round(st_bwd_us / max(kv_bwd_us, 1e-6), 3),
                "stock_fb_us": round(st_fb_us, 2),
                "kv_fb_us": round(kv_fb_us, 2),
                "fb_speedup": round(st_fb_us / max(kv_fb_us, 1e-6), 3),
                "compiled_pre_stock_fb_us": round(pre_st_us, 2),
                "compiled_pre_kv_fb_us": round(pre_kv_us, 2),
                "compiled_pre_speedup": round(pre_st_us / max(pre_kv_us, 1e-6), 3) if pre_kv_us > 0 else 0.0,
                "e2e_unpacked_us": round(e2e_unp_us, 2),
                "e2e_packed_us": round(e2e_pk_us, 2),
                "e2e_packed_speedup": round(e2e_unp_us / max(e2e_pk_us, 1e-6), 3) if e2e_pk_us > 0 else 0.0,
                "packed_active": pk_on,
                "est_op_saved_ms_per_step": round(step_op_saved_ms, 3),
                "est_total_saved_ms_per_step": round(step_op_saved_ms + gemm_pack_saved_ms, 3),
            }
            del k, v, wk, wv, gk, gv, s1, s2, s3
            torch.cuda.empty_cache()
    finally:
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(prev_bwd_map)
        kv_mod.FWD_KV_IMPL = prev_fwd_kv
        kv_mod.BWD_KV_IMPL = prev_bwd_kv
        kv_mod.FWD_KV_BY_C.clear()
        kv_mod.FWD_KV_BY_C.update(prev_fwd_by_c)
        kv_mod.BWD_KV_BY_C.clear()
        kv_mod.BWD_KV_BY_C.update(prev_bwd_by_c)
        kv_mod.FWD_KV_BY_NC.clear()
        kv_mod.FWD_KV_BY_NC.update(prev_fwd_by_nc)
        kv_mod.BWD_KV_BY_NC.clear()
        kv_mod.BWD_KV_BY_NC.update(prev_bwd_by_nc)
        kv_mod.PACKED_KV_BY_C.clear()
        kv_mod.PACKED_KV_BY_C.update(prev_pk_by_c)
        kv_mod.PACKED_KV_BY_CD.clear()
        kv_mod.PACKED_KV_BY_CD.update(prev_pk_by_cd)

    return bench


def run_smoke_checks(
    device: torch.device, out_dir: str | None = None, compile_pre: bool = False, emit_atexit: bool = True
) -> dict:
    res = run_fp32_and_bf16_unit_tests(device)
    res["bench"] = run_four_shape_bench(device, compile_pre=compile_pre)
    u_line = f"[sr35-a4-kv-verify] UNIT_TESTS={json.dumps(res['unit_tests'])}"
    print(u_line, flush=True)
    if emit_atexit:
        _SMOKE_SUMMARY_LINES.append(u_line)
    for name, row in res["bench"].items():
        b_line = f"[sr35-a4-kv-bench] {name}: {json.dumps(row)}"
        print(b_line, flush=True)
        if emit_atexit:
            _SMOKE_SUMMARY_LINES.append(b_line)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "sr35_a4_kv_verify.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return res
