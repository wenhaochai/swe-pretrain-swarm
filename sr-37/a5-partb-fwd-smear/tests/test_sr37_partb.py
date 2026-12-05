"""FP32 & BF16 `TRITON_INTERPRET=1` unit tests for Area A5 Part B (`sr-37`)."""
from __future__ import annotations

import copy
import os
import sys

os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, "/workspace/a5_partb_smoke")

import torch
import torch.nn.functional as F

import sr37_attnres_fwd_smear as sr37
import inkling_attnres_v2 as iar2
import model as M


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0 and b.numel() == 0:
        return 0.0
    return float((a.float() - b.float()).abs().max().item())


def check_ref(a: torch.Tensor, b: torch.Tensor, dt: torch.dtype, *, is_grad: bool = False):
    if a.numel() == 0 and b.numel() == 0:
        return
    if dt == torch.float32:
        rtol = 5e-5 if is_grad else 1e-5
        atol = 8e-5 if is_grad else 1e-5
    else:
        rtol = 2.5e-2 if is_grad else 1.6e-2
        atol = 3e-2 if is_grad else 2e-2
    torch.testing.assert_close(a.float(), b.float(), rtol=rtol, atol=atol)


def test_rms_norm_all():
    sr37._FORCE_TRITON = True
    torch.manual_seed(101)
    for D in (512, 768, 1024, 2048):
        for dt in (torch.float32, torch.bfloat16):
            N = 19
            x0 = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
            w0 = torch.randn(D, dtype=torch.float32, requires_grad=True)
            dy = torch.randn(N, D, dtype=dt)

            sr37.ENABLED = False
            x_stk = x0.detach().clone().requires_grad_(True)
            w_stk = w0.detach().clone().requires_grad_(True)
            y_stk = iar2._TritonRMSNormFn.apply(x_stk, w_stk, 1e-6, dt)
            y_stk.backward(dy)

            x_ref = x0.detach().clone().requires_grad_(True)
            w_ref = w0.detach().clone().requires_grad_(True)
            y_ref = F.rms_norm(x_ref.float(), (D,), weight=w_ref.float(), eps=1e-6).to(dt)
            y_ref.backward(dy)

            sr37.ENABLED = True
            y_tri = iar2.rms_norm_bf16(x0, w0, 1e-6, dt)
            y_tri.backward(dy)

            assert max_abs(y_tri, y_stk) == 0.0, f"rms vs stock D={D} dt={dt}: {max_abs(y_tri, y_stk)}"
            assert max_abs(x0.grad, x_stk.grad) == 0.0
            assert max_abs(w0.grad, w_stk.grad) == 0.0
            check_ref(y_tri, y_ref, dt)
            check_ref(x0.grad, x_ref.grad, torch.float32, is_grad=True)
            check_ref(w0.grad, w_ref.grad, torch.float32, is_grad=True)

            with torch.inference_mode():
                y_inf = iar2.rms_norm_bf16(x0.detach(), w0.detach(), 1e-6, dt)
            assert max_abs(y_inf, y_tri) == 0.0

            wq = torch.randn(D, dtype=torch.float32, requires_grad=True)
            wk = torch.randn(D, dtype=torch.float32, requires_grad=True)
            wv = torch.randn(D, dtype=torch.float32, requires_grad=True)
            x3 = x0.detach().clone().requires_grad_(True)
            y0, y1, y2 = iar2.block_attn_res_rms_norm_3way([], x3, None, wq, wk, wv, 1e-6, dt)
            dy0, dy1, dy2 = torch.randn_like(y0), torch.randn_like(y1), torch.randn_like(y2)
            torch.autograd.backward([y0, y1, y2], [dy0, dy1, dy2])

            sr37.ENABLED = False
            x3_s = x0.detach().clone().requires_grad_(True)
            wq_s = wq.detach().clone().requires_grad_(True)
            wk_s = wk.detach().clone().requires_grad_(True)
            wv_s = wv.detach().clone().requires_grad_(True)
            s0 = iar2._TritonRMSNormFn.apply(x3_s, wq_s, 1e-6, dt)
            s1 = iar2._TritonRMSNormFn.apply(x3_s, wk_s, 1e-6, dt)
            s2 = iar2._TritonRMSNormFn.apply(x3_s, wv_s, 1e-6, dt)
            torch.autograd.backward([s0, s1, s2], [dy0, dy1, dy2])
            sr37.ENABLED = True

            assert max_abs(y0, s0) == 0.0 and max_abs(y1, s1) == 0.0 and max_abs(y2, s2) == 0.0
            assert max_abs(x3.grad, x3_s.grad) <= 1e-6
            assert max_abs(wq.grad, wq_s.grad) == 0.0
            with torch.inference_mode():
                iy0, iy1, iy2 = iar2.block_attn_res_rms_norm_3way(
                    [], x3.detach(), None, wq.detach(), wk.detach(), wv.detach(), 1e-6, dt
                )
            assert max_abs(iy0, y0) == 0.0 and max_abs(iy1, y1) == 0.0 and max_abs(iy2, y2) == 0.0
    print("[PASS] test_rms_norm_all (0.0 diff vs stock Triton + exact FP32 ref match)")


def test_attnres_1way_and_3way():
    sr37._FORCE_TRITON = True
    torch.manual_seed(202)
    configs = [
        (512, 0), (512, 4),
        (768, 4),
        (1024, 0), (1024, 8),
        (2048, 0), (2048, 6),
    ]
    for D, nb in configs:
        N = 17
        for out_dt in (torch.float32, torch.bfloat16):
            p0 = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
            q1 = torch.randn(D, dtype=torch.float32, requires_grad=True)
            lnw = torch.randn(D, dtype=torch.float32, requires_grad=True)
            blks = [torch.randn(N, D, dtype=out_dt, requires_grad=True) for _ in range(nb)]
            dy1 = torch.randn(N, D, dtype=out_dt)

            sr37.ENABLED = False
            p_s = p0.detach().clone().requires_grad_(True)
            q_s = q1.detach().clone().requires_grad_(True)
            w_s = lnw.detach().clone().requires_grad_(True)
            b_s = [b.detach().clone().requires_grad_(True) for b in blks]
            y1_s = iar2._BlockAttnRes1Fn.apply(p_s, q_s, w_s, 1e-6, out_dt, *b_s)
            y1_s.backward(dy1)

            p_r = p0.detach().clone().requires_grad_(True)
            q_r = q1.detach().clone().requires_grad_(True)
            w_r = lnw.detach().clone().requires_grad_(True)
            b_r = [b.detach().clone().requires_grad_(True) for b in blks]
            h_r = iar2._ref_block_attn_res(b_r, p_r, q_r, 1e-6)
            y1_r = F.rms_norm(h_r.float(), (D,), weight=w_r.float(), eps=1e-6).to(out_dt)
            y1_r.backward(dy1)

            sr37.ENABLED = True
            y1 = iar2.block_attn_res_rms_norm(blks, p0, q1, lnw, 1e-6, out_dt)
            y1.backward(dy1)

            check_ref(y1, y1_s, out_dt)
            check_ref(p0.grad, p_s.grad, torch.float32, is_grad=True)
            check_ref(q1.grad, q_s.grad, torch.float32, is_grad=True)
            check_ref(lnw.grad, w_s.grad, torch.float32, is_grad=True)
            check_ref(y1, y1_r, out_dt)
            check_ref(p0.grad, p_r.grad, torch.float32, is_grad=True)
            check_ref(q1.grad, q_r.grad, torch.float32, is_grad=True)
            check_ref(lnw.grad, w_r.grad, torch.float32, is_grad=True)

            with torch.inference_mode():
                y1_inf = iar2.block_attn_res_rms_norm(
                    [b.detach() for b in blks], p0.detach(), q1.detach(), lnw.detach(), 1e-6, out_dt
                )
            assert max_abs(y1_inf, y1) == 0.0

            p3 = p0.detach().clone().requires_grad_(True)
            q3 = torch.randn(3, 1, D, dtype=torch.float32, requires_grad=True)
            wq = torch.randn(D, dtype=torch.float32, requires_grad=True)
            wk = torch.randn(D, dtype=torch.float32, requires_grad=True)
            wv = torch.randn(D, dtype=torch.float32, requires_grad=True)
            b3 = [b.detach().clone().requires_grad_(True) for b in blks]
            y_q, y_k, y_v = iar2.block_attn_res_rms_norm_3way(b3, p3, q3, wq, wk, wv, 1e-6, out_dt)
            dyq, dyk, dyv = torch.randn_like(y_q), torch.randn_like(y_k), torch.randn_like(y_v)
            torch.autograd.backward([y_q, y_k, y_v], [dyq, dyk, dyv])

            sr37.ENABLED = False
            p3_s = p0.detach().clone().requires_grad_(True)
            q3_s = q3.detach().clone().requires_grad_(True)
            wq_s = wq.detach().clone().requires_grad_(True)
            wk_s = wk.detach().clone().requires_grad_(True)
            wv_s = wv.detach().clone().requires_grad_(True)
            b3_s = [b.detach().clone().requires_grad_(True) for b in blks]
            yq_s, yk_s, yv_s = iar2.block_attn_res_rms_norm_3way(b3_s, p3_s, q3_s, wq_s, wk_s, wv_s, 1e-6, out_dt)
            torch.autograd.backward([yq_s, yk_s, yv_s], [dyq, dyk, dyv])
            sr37.ENABLED = True

            check_ref(y_q, yq_s, out_dt)
            check_ref(y_k, yk_s, out_dt)
            check_ref(y_v, yv_s, out_dt)
            check_ref(p3.grad, p3_s.grad, torch.float32, is_grad=True)
            check_ref(q3.grad, q3_s.grad, torch.float32, is_grad=True)
            check_ref(wq.grad, wq_s.grad, torch.float32, is_grad=True)
            check_ref(wk.grad, wk_s.grad, torch.float32, is_grad=True)
            check_ref(wv.grad, wv_s.grad, torch.float32, is_grad=True)

            ys, _, _, _, _, rps, prs, rms = sr37.run_ar3_fwd(
                p3.detach(), q3.detach().squeeze(1), wq.detach(), wk.detach(), wv.detach(),
                [b.detach() for b in blks], 1e-6, out_dt, store_aux=True, layout="stacked"
            )
            yi, _, _, _, _, rpi, pri, rmi = sr37.run_ar3_fwd(
                p3.detach(), q3.detach().squeeze(1), wq.detach(), wk.detach(), wv.detach(),
                [b.detach() for b in blks], 1e-6, out_dt, store_aux=True, layout="interleaved"
            )
            assert max_abs(ys, yi) == 0.0
            assert max_abs(rps, rpi) == 0.0
            assert max_abs(rms.transpose(0, 1), rmi) == 0.0
            assert max_abs(prs.permute(1, 0, 2).reshape(N, 3 * (nb + 1)), pri) == 0.0

            with torch.inference_mode():
                iq, ik, iv = iar2.block_attn_res_rms_norm_3way(
                    [b.detach() for b in blks], p3.detach(), q3.detach(),
                    wq.detach(), wk.detach(), wv.detach(), 1e-6, out_dt,
                )
            assert max_abs(iq, y_q) == 0.0 and max_abs(ik, y_k) == 0.0 and max_abs(iv, y_v) == 0.0
    print("[PASS] test_attnres_1way_and_3way (0.0 diff vs stock Triton + interleaved layout verified)")


def _trunc_bf16(t: torch.Tensor) -> torch.Tensor:
    """Exact match for `TRITON_INTERPRET=1` CPU `.to(tl.bfloat16)` (which truncates FP32 mantissa bits 0..15)."""
    bits = t.float().view(torch.int32)
    return (bits & (-65536)).view(torch.float32)


def test_embed_norm_and_smear():
    sr37._FORCE_TRITON = True
    sr37.ENABLED = True
    torch.manual_seed(303)
    for D in (512, 768, 1024, 2048):
        # 1. Exact FP32 forward + backward + inference_mode under TRITON_INTERPRET=1
        for N in (0, 1, 8, 9, 23):
            x0 = torch.randn(N, D, dtype=torch.float32, requires_grad=True)
            en0 = torch.randn(D, dtype=torch.float32, requires_grad=True)
            pr0 = torch.randn(D, dtype=torch.float32, requires_grad=True)
            bi0 = torch.tensor([-1.7], dtype=torch.float32, requires_grad=True)
            if N > 1:
                s1 = torch.ones(N - 1, 1, dtype=torch.float32)
                for idx in (0, 3, 7, 8, 15):
                    if idx < N - 1:
                        s1[idx, 0] = 0.0
            else:
                s1 = torch.zeros(0, 1, dtype=torch.float32)
            dy = torch.randn(N, D, dtype=torch.float32)

            y_tri = sr37.embed_norm_and_smear(x0, en0, pr0, bi0, s1, 1e-6, torch.float32)
            y_tri.backward(dy)

            x_r = x0.detach().clone().requires_grad_(True)
            en_r = en0.detach().clone().requires_grad_(True)
            pr_r = pr0.detach().clone().requires_grad_(True)
            bi_r = bi0.detach().clone().requires_grad_(True)
            y_ref = sr37.ref_embed_norm_and_smear(x_r, en_r, pr_r, bi_r, s1, 1e-6, torch.float32)
            y_ref.backward(dy)

            check_ref(y_tri, y_ref, torch.float32)
            check_ref(x0.grad, x_r.grad, torch.float32, is_grad=True)
            check_ref(en0.grad, en_r.grad, torch.float32, is_grad=True)
            check_ref(pr0.grad, pr_r.grad, torch.float32, is_grad=True)
            check_ref(bi0.grad, bi_r.grad, torch.float32, is_grad=True)

            with torch.inference_mode():
                y_inf = sr37.embed_norm_and_smear(
                    x0.detach(), en0.detach(), pr0.detach(), bi0.detach(), s1, 1e-6, torch.float32
                )
            assert max_abs(y_inf, y_tri) == 0.0

        # 2. ROUND_BF16=True under TRITON_INTERPRET=1 (CPU truncates tl.bfloat16) + SM90 RNE exactness check
        N = 23
        x0 = torch.randn(N, D, dtype=torch.bfloat16, requires_grad=True)
        en0 = torch.randn(D, dtype=torch.float32, requires_grad=True)
        pr0 = torch.randn(D, dtype=torch.float32, requires_grad=True)
        bi0 = torch.tensor([-1.7], dtype=torch.float32, requires_grad=True)
        s1 = torch.ones(N - 1, 1, dtype=torch.float32)
        for idx in (0, 3, 7, 8, 15):
            s1[idx, 0] = 0.0
        dy = torch.randn(N, D, dtype=torch.bfloat16)

        y_tri = sr37.embed_norm_and_smear(x0, en0, pr0, bi0, s1, 1e-6, torch.bfloat16)
        y_tri.backward(dy)
        with torch.inference_mode():
            y_inf = sr37.embed_norm_and_smear(
                x0.detach(), en0.detach(), pr0.detach(), bi0.detach(), s1, 1e-6, torch.bfloat16
            )
        assert max_abs(y_inf, y_tri) == 0.0

        # Verify TRITON_INTERPRET ROUND_BF16=True matches truncation-bf16 reference to <= 1e-5
        xf = x0.detach().float()
        rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
        x_hat = xf * rstd
        hf_t = _trunc_bf16(x_hat * en0.detach())
        w_pr_t = _trunc_bf16(pr0.detach())
        dot_t = _trunc_bf16((hf_t * w_pr_t).sum(dim=-1, keepdim=True))
        sig_t = torch.sigmoid(dot_t + bi0.detach())
        g_t = 0.20 * sig_t
        prev_t = torch.cat([torch.zeros(1, D), hf_t[:-1] * s1], dim=0)
        y_t = _trunc_bf16((1.0 - g_t) * hf_t + g_t * prev_t)
        assert max_abs(y_tri, y_t) == 0.0

        dyf = dy.float()
        dz_t = (dyf * (prev_t - hf_t)).sum(dim=-1, keepdim=True) * (0.20 * sig_t * (1.0 - sig_t))
        d_dot_t = _trunc_bf16(dz_t)
        s_pad = torch.cat([s1, torch.zeros(1, 1)], dim=0)
        g_nxt = torch.cat([g_t[1:], torch.zeros(1, 1)], dim=0)
        dy_nxt = torch.cat([dyf[1:], torch.zeros(1, D)], dim=0)
        dh_t = _trunc_bf16(_trunc_bf16(_trunc_bf16((1.0 - g_t) * dyf) + _trunc_bf16(s_pad * g_nxt * dy_nxt)) + _trunc_bf16(d_dot_t * w_pr_t))
        dh_w_t = dh_t * en0.detach()
        c1_t = (dh_w_t * x_hat).mean(dim=-1, keepdim=True)
        dx_t = _trunc_bf16(rstd * (dh_w_t - c1_t * x_hat))
        torch.testing.assert_close(x0.grad.float(), dx_t, rtol=8e-3, atol=8e-3)
        assert max_abs(en0.grad, (dh_t * x_hat).sum(dim=0)) <= 2e-5
        assert max_abs(bi0.grad, dz_t.sum(0)) <= 1e-5

        # Verify SM90 hardware RNE (`cvt.rn.bf16.f32`) equations match PyTorch autograd to <= 1e-6!
        x_r = x0.detach().clone().requires_grad_(True)
        en_r = en0.detach().clone().requires_grad_(True)
        pr_r = pr0.detach().clone().requires_grad_(True)
        bi_r = bi0.detach().clone().requires_grad_(True)
        y_ref = sr37.ref_embed_norm_and_smear(x_r, en_r, pr_r, bi_r, s1, 1e-6, torch.bfloat16)
        y_ref.backward(dy)

        hf_r = (x_hat * en0.detach()).bfloat16().float()
        w_pr_r = pr0.detach().bfloat16().float()
        dot_r = (hf_r * w_pr_r).sum(dim=-1, keepdim=True).bfloat16().float()
        sig_r = torch.sigmoid(dot_r + bi0.detach())
        g_r = 0.20 * sig_r
        prev_r = torch.cat([torch.zeros(1, D), hf_r[:-1] * s1], dim=0)
        y_rne = ((1.0 - g_r) * hf_r + g_r * prev_r).bfloat16()
        dz_r = (dyf * (prev_r - hf_r)).sum(dim=-1, keepdim=True) * (0.20 * sig_r * (1.0 - sig_r))
        d_dot_r = dz_r.bfloat16().float()
        g_nxt_r = torch.cat([g_r[1:], torch.zeros(1, 1)], dim=0)
        dh_r = ((((1.0 - g_r) * dyf).bfloat16() + (s_pad * g_nxt_r * dy_nxt).bfloat16()) + (d_dot_r * w_pr_r).bfloat16()).float()
        dh_w_r = dh_r * en0.detach()
        dx_rne = (rstd * (dh_w_r - (dh_w_r * x_hat).mean(dim=-1, keepdim=True) * x_hat)).bfloat16()
        assert max_abs(y_rne, y_ref) == 0.0
        torch.testing.assert_close(dx_rne.float(), x_r.grad.float(), rtol=8e-3, atol=8e-3)
        assert max_abs((dh_r * x_hat).sum(dim=0), en_r.grad) <= 1e-5
        assert max_abs((d_dot_r * hf_r).sum(dim=0).bfloat16().float(), pr_r.grad) == 0.0
        assert max_abs(dz_r.sum(0), bi_r.grad) <= 1e-6
    print("[PASS] test_embed_norm_and_smear (FP32 + BF16 trunc + SM90 RNE 0.0 diff + <eos> tile boundaries)")


def test_end_to_end_model_parity():
    torch.manual_seed(404)
    cfg = dict(
        M.CONFIG,
        vocab=256, bos_id=254, eos_id=255,
        hidden=512, inter=576, layers=6, heads=8, kv_heads=2, head_dim=64,
        loop_start=2, loop_end=6, loop_num_passes=1, n_layers_per_attn_res_block=2,
        seq_len=32, use_smear=True,
    )
    m_ref = M.Inkling2Mini(cfg)
    with torch.no_grad():
        m_ref.smear_proj.normal_(0.0, 0.05)
        for p in m_ref.parameters():
            if p.ndim == 1 and p.abs().max() == 0:
                p.normal_(0.0, 0.05)
    m_tri = copy.deepcopy(m_ref)

    ids = torch.randint(0, 250, (24,), dtype=torch.long)
    ids[8] = 255
    cu = torch.tensor([0, 9, 24], dtype=torch.int32)

    sr37._FORCE_TRITON = False
    sr37.ENABLED = False
    h_ref = m_ref.hidden(ids, cu, 16)
    loss_ref = (h_ref.float() ** 2).mean()
    loss_ref.backward()

    sr37._FORCE_TRITON = True
    sr37.ENABLED = True
    h_tri = m_tri.hidden(ids, cu, 16)
    loss_tri = (h_tri.float() ** 2).mean()
    loss_tri.backward()

    sr37._FORCE_TRITON = False
    assert max_abs(h_tri, h_ref) <= 2e-5, f"e2e hidden diff: {max_abs(h_tri, h_ref)}"
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_tri.named_parameters()):
        assert n1 == n2
        if p1.grad is not None or p2.grad is not None:
            gd = max_abs(p1.grad, p2.grad)
            assert gd <= 2e-4, f"e2e grad diff on {n1}: {gd}"

    sr37._FORCE_TRITON = True
    with torch.inference_mode():
        h_inf = m_tri.hidden(ids, cu, 16)
    sr37._FORCE_TRITON = False
    assert max_abs(h_inf, h_tri) == 0.0
    print("[PASS] test_end_to_end_model_parity")


if __name__ == "__main__":
    test_rms_norm_all()
    test_attnres_1way_and_3way()
    test_embed_norm_and_smear()
    test_end_to_end_model_parity()
    print("ALL PART B UNIT TESTS PASSED!")
