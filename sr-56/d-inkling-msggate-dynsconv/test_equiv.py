"""Forward, backward, edge-case, torch.compile, and sr-71/d-inkling-ckpt equivalence tests.

Run both ways:
  1) TRITON_INTERPRET=1 python3 -IB test_equiv.py   # exercises every @triton.jit kernel line-by-line
  2) python3 -IB test_equiv.py                      # exercises CPU custom_op fallback + torch.compile
"""
from __future__ import annotations

import copy
import importlib.util
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/opt/start/arch/inkling_2_mini")

import inkling_dyn_sconv as DS
import inkling_msg_gate as MG


def _load_fresh_model_module(tag: str):
    spec = importlib.util.spec_from_file_location(f"inkling_model_{tag}", "/opt/start/arch/inkling_2_mini/model.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item()) if a.numel() else 0.0


def test_dyn_sconv_unit():
    print(f"[test_dyn_sconv_unit] TRITON_INTERPRET={os.environ.get('TRITON_INTERPRET', '0')}", flush=True)
    M_ref = _load_fresh_model_module("sconv_ref")
    torch.manual_seed(5601)

    # Include edge N=0, N=1, N=2, N=3, non-multiples of BLOCK_N=32, multi-doc boundaries, bf16 & fp32
    cases = [
        (0, 2, 32, 64, torch.bfloat16, []),
        (1, 2, 64, 128, torch.bfloat16, [0]),
        (2, 4, 64, 96, torch.float32, [0, 1]),
        (3, 4, 32, 64, torch.bfloat16, [0, 2]),
        (17, 4, 48, 96, torch.bfloat16, [0, 1, 2, 7, 8, 16]),
        (33, 2, 64, 128, torch.bfloat16, [0, 5, 31, 32]),
        (129, 2, 128, 128, torch.bfloat16, [0, 12, 13, 64, 65, 66, 127]),
        (95, 4, 64, 128, torch.float32, [0, 19, 20, 47, 90]),
    ]
    for N, kv, hd, D, dt, starts in cases:
        C = kv * hd
        if N == 0:
            cu = torch.tensor([0], dtype=torch.int32)
        else:
            starts_sorted = sorted(set([0] + [s for s in starts if 0 <= s < N]))
            cu = torch.tensor(starts_sorted + [N], dtype=torch.int32)
        doc_start, _doc_end, _log_scale, same1, same2, same3 = M_ref.build_doc_meta(cu, N, 8192, 0.1)

        x0 = (torch.randn((N, C), dtype=torch.float32) * 1.5).to(dt)
        dyn_in0 = (torch.randn((N, D), dtype=torch.float32) * 1.1).to(torch.bfloat16)
        st_w0 = torch.randn((4, 1, C), dtype=torch.float32) * 0.5
        w_proj0 = torch.randn((kv * 4, D), dtype=torch.float32) * 0.25
        gy = torch.randn((N, C), dtype=torch.float32).to(dt)

        # Reference
        xr = x0.clone().requires_grad_(True)
        dinr = dyn_in0.clone().requires_grad_(True)
        swr = st_w0.clone().requires_grad_(True)
        wpr = w_proj0.clone().requires_grad_(True)
        yr = M_ref.dynamic_sconv(xr, dinr, swr, wpr, same1, same2, same3, kv)
        if N > 0:
            (yr.float() * gy.float()).sum().backward()

        # Mode A: same1..3 drop-in
        xa = x0.clone().requires_grad_(True)
        dina = dyn_in0.clone().requires_grad_(True)
        swa = st_w0.clone().requires_grad_(True)
        wpa = w_proj0.clone().requires_grad_(True)
        ya = DS.dynamic_sconv(xa, dina, swa, wpa, same1, same2, same3, kv)
        if N > 0:
            (ya.float() * gy.float()).sum().backward()

        # Mode B: direct doc_start API (#8081b9c Item 1b)
        xb = x0.clone().requires_grad_(True)
        dinb = dyn_in0.clone().requires_grad_(True)
        swb = st_w0.clone().requires_grad_(True)
        wpb = w_proj0.clone().requires_grad_(True)
        yb = DS.dyn_sconv_triton(xb, dinb, swb, wpb, doc_start, kv)
        if N > 0:
            (yb.float() * gy.float()).sum().backward()

        if dt == torch.float32:
            assert _max_abs(ya, yr) <= 1e-5, f"sconv ya diff {_max_abs(ya, yr)} (N={N}, dt={dt})"
            assert _max_abs(yb, yr) <= 1e-5, f"sconv yb diff {_max_abs(yb, yr)} (N={N}, dt={dt})"
        else:
            # TRITON_INTERPRET=1 truncates fp32->bf16 (<= 1 BF16 ULP), while SM90 hardware uses cvt.rn.bf16.f32 (0 ULP)
            if N > 0:
                max_ulp_a = int((ya.view(torch.int16).int() - yr.view(torch.int16).int()).abs().max().item())
                max_ulp_b = int((yb.view(torch.int16).int() - yr.view(torch.int16).int()).abs().max().item())
                assert max_ulp_a <= 1 and max_ulp_b <= 1, f"sconv bf16 ULP diff {max_ulp_a}, {max_ulp_b} (N={N})"
        assert _max_abs(ya, yb) == 0.0, f"same1..3 vs doc_start mismatch {_max_abs(ya, yb)}"
        tol_dx = 2e-5 if dt == torch.float32 else 8e-2
        tol_dw = 3e-4 if dt == torch.float32 else 5e-3
        if N > 0:
            assert _max_abs(xa.grad, xr.grad) <= tol_dx, f"dx diff {_max_abs(xa.grad, xr.grad)} (N={N}, dt={dt})"
            assert _max_abs(xb.grad, xr.grad) <= tol_dx, f"dx doc diff {_max_abs(xb.grad, xr.grad)}"
            assert _max_abs(dina.grad, dinr.grad) <= 2e-2, f"ddyn_in diff {_max_abs(dina.grad, dinr.grad)}"
            assert _max_abs(dinb.grad, dinr.grad) <= 2e-2, f"ddyn_in doc diff {_max_abs(dinb.grad, dinr.grad)}"
            assert _max_abs(wpa.grad, wpr.grad) <= 2e-2, f"dw_proj diff {_max_abs(wpa.grad, wpr.grad)}"
            assert _max_abs(wpb.grad, wpr.grad) <= 2e-2, f"dw_proj doc diff {_max_abs(wpb.grad, wpr.grad)}"
            assert _max_abs(swa.grad, swr.grad) <= tol_dw, f"dst_w diff {_max_abs(swa.grad, swr.grad)} (N={N}, dt={dt})"
            assert _max_abs(swb.grad, swr.grad) <= tol_dw, f"dst_w doc diff {_max_abs(swb.grad, swr.grad)}"
    print("  PASS test_dyn_sconv_unit (all edge N, doc_start vs same1..3, bf16 & fp32)", flush=True)


def test_msg_gate_unit():
    print(f"[test_msg_gate_unit] TRITON_INTERPRET={os.environ.get('TRITON_INTERPRET', '0')}", flush=True)
    M_ref = _load_fresh_model_module("mg_ref")
    torch.manual_seed(5602)
    eps = 1e-6

    # Test standalone msg_gate_fused across edge N, non-power-of-2 D, R in {16, 32}, bf16 & fp32 h, fp32 & bf16 weights, extreme tanh saturation
    is_interp = os.environ.get("TRITON_INTERPRET") == "1"
    for N, D, R, h_dt, w_dt, wf_mult in [
        (0, 64, 16, torch.bfloat16, torch.float32, 1.0),
        (1, 64, 16, torch.bfloat16, torch.float32, 1.0),
        (19, 96, 16, torch.float32, torch.float32, 1.0),
        (65, 128, 32, torch.bfloat16, torch.bfloat16, 1.0),
        (37, 64, 16, torch.bfloat16, torch.float32, 10.0),  # extreme saturation |x| > 25 inside tanh
    ]:
        h0 = torch.randn((N, D), dtype=torch.float32).to(h_dt)
        m0 = torch.randn((N, D), dtype=torch.float32).to(torch.bfloat16)
        wd0 = (torch.randn((R, 2 * D), dtype=torch.float32) * ((2 * D) ** -0.5)).to(w_dt)
        wf0 = (torch.randn((D, R), dtype=torch.float32) * (R ** -0.5 * wf_mult)).to(w_dt)
        wm0 = (torch.randn((D, R), dtype=torch.float32) * (R ** -0.5 * wf_mult)).to(w_dt)
        gy = torch.randn((N, D), dtype=torch.float32)

        hr, mr = h0.clone().requires_grad_(True), m0.clone().requires_grad_(True)
        wdr, wfr, wmr = wd0.clone().requires_grad_(True), wf0.clone().requires_grad_(True), wm0.clone().requires_grad_(True)
        yr = M_ref._msg_gate_fn(hr, mr, wdr, wfr, wmr, eps)
        if N > 0:
            (yr * gy).mean().backward()

        hf, mf = h0.clone().requires_grad_(True), m0.clone().requires_grad_(True)
        wdf, wff, wmf = wd0.clone().requires_grad_(True), wf0.clone().requires_grad_(True), wm0.clone().requires_grad_(True)
        yf = MG.msg_gate_fused(hf, mf, wdf, wff, wmf, eps)
        if N > 0:
            (yf * gy).mean().backward()

        assert not torch.isnan(yf).any() and not torch.isinf(yf).any(), "NaN/Inf in msg_gate_fused fwd"
        # Also verify blend + _tanh_f32 kernel directly from identical g (isolating TRITON_INTERPRET bf16 truncation)
        if N > 0:
            out_raw, _cat, _rh, _rm, g_raw = MG.msg_gate_fwd(h0, m0, wd0, wf0, wm0, eps)
            fg_exact = torch.tanh(F.linear(g_raw, wf0.float()))
            mg_exact = torch.tanh(F.linear(g_raw, wm0.float()))
            y_exact_from_g = (1.0 - fg_exact) * h0.float() + mg_exact * m0.float()
            assert _max_abs(out_raw, y_exact_from_g) <= 5e-5, (
                f"blend/_tanh_f32 kernel error {_max_abs(out_raw, y_exact_from_g)} (wf_mult={wf_mult})"
            )

        # TRITON_INTERPRET=1 software fp32->bf16 truncates by 1 BF16 ULP (scaled by wf_mult in g @ wf.T); SM90 hardware uses RNE (0 ULP)
        tol_f = (3e-2 * wf_mult) if is_interp else 3e-2
        assert _max_abs(yf, yr) <= tol_f, f"mg y diff {_max_abs(yf, yr)} > {tol_f} (N={N}, D={D}, R={R}, wf_mult={wf_mult})"
        if N > 0:
            for name, ga, gb in [
                ("dh", hf.grad, hr.grad),
                ("dm", mf.grad, mr.grad),
                ("dw_down", wdf.grad, wdr.grad),
                ("dw_forget", wff.grad, wfr.grad),
                ("dw_msg", wmf.grad, wmr.grad),
            ]:
                assert ga.dtype == gb.dtype, f"{name} dtype mismatch {ga.dtype} vs {gb.dtype}"
                assert not torch.isnan(ga).any() and not torch.isinf(ga).any(), f"NaN/Inf in {name}"
                atol_g = (5e-3 * wf_mult) if is_interp else 5e-3
                torch.testing.assert_close(ga.float(), gb.float(), rtol=2e-2, atol=atol_g)

    # Test fused Gate + Post-Gate RMSNorm AND shared-h_in sliding QKV 3-gate + shared input_layernorm
    for N, D, R, h_dt in [(1, 64, 16, torch.bfloat16), (35, 128, 16, torch.float32), (67, 96, 32, torch.bfloat16)]:
        g_mod_ref = M_ref.MessageGate(D, R, eps)
        q_mod_ref = M_ref.MessageGate(D, R, eps)
        k_mod_ref = M_ref.MessageGate(D, R, eps)
        v_mod_ref = M_ref.MessageGate(D, R, eps)
        for mod in (g_mod_ref, q_mod_ref, k_mod_ref, v_mod_ref):
            mod.down_proj.weight.data.normal_(0.0, (2 * D) ** -0.5)
            mod.forget_gate_proj.weight.data.normal_(0.0, R ** -0.5)
            mod.message_gate_proj.weight.data.normal_(0.0, R ** -0.5)
        ln_w0 = torch.randn((D,), dtype=torch.float32) * 0.2 + 1.0
        ln_sh0 = torch.randn((D,), dtype=torch.float32) * 0.2 + 1.0

        g_mod_f = copy.deepcopy(g_mod_ref)
        q_mod_f = copy.deepcopy(q_mod_ref)
        k_mod_f = copy.deepcopy(k_mod_ref)
        v_mod_f = copy.deepcopy(v_mod_ref)
        ln_wr, ln_wf = ln_w0.clone().requires_grad_(True), ln_w0.clone().requires_grad_(True)
        ln_sr, ln_sf = ln_sh0.clone().requires_grad_(True), ln_sh0.clone().requires_grad_(True)

        h0 = torch.randn((N, D), dtype=torch.float32).to(h_dt)
        m0 = torch.randn((N, D), dtype=torch.float32).to(torch.bfloat16)
        mq0 = torch.randn((N, D), dtype=torch.float32).to(torch.bfloat16)
        mk0 = torch.randn((N, D), dtype=torch.float32).to(torch.bfloat16)
        mv0 = torch.randn((N, D), dtype=torch.float32).to(torch.bfloat16)
        go = torch.randn((N, D), dtype=torch.bfloat16)
        goq = torch.randn((N, D), dtype=torch.bfloat16)
        gok = torch.randn((N, D), dtype=torch.bfloat16)
        gov = torch.randn((N, D), dtype=torch.bfloat16)

        # Single gate+ln (msg_gate_rms_norm(h, m, gate, ln_w, eps, out_dtype))
        hr, mr = h0.clone().requires_grad_(True), m0.clone().requires_grad_(True)
        yr = M_ref.rms_norm_f32(g_mod_ref(hr, mr), ln_wr, eps).to(torch.bfloat16)
        (yr.float() * go.float()).mean().backward()

        hf, mf = h0.clone().requires_grad_(True), m0.clone().requires_grad_(True)
        yf = MG.msg_gate_rms_norm(hf, mf, g_mod_f, ln_wf, eps, torch.bfloat16)
        (yf.float() * go.float()).mean().backward()

        torch.testing.assert_close(yf.float(), yr.float(), rtol=2e-2, atol=3.5e-2)
        for a, b in [(hf.grad, hr.grad), (mf.grad, mr.grad), (ln_wf.grad, ln_wr.grad)]:
            torch.testing.assert_close(a.float(), b.float(), rtol=2e-2, atol=5e-3)
        for pf, pr in zip(g_mod_f.parameters(), g_mod_ref.parameters()):
            torch.testing.assert_close(pf.grad.float(), pr.grad.float(), rtol=2e-2, atol=5e-3)

        # Sliding 3-gate QKV + shared input_layernorm
        hr2 = h0.clone().requires_grad_(True)
        mqr, mkr, mvr = mq0.clone().requires_grad_(True), mk0.clone().requires_grad_(True), mv0.clone().requires_grad_(True)
        yqr = M_ref.rms_norm_f32(q_mod_ref(hr2, mqr), ln_sr, eps).to(torch.bfloat16)
        ykr = M_ref.rms_norm_f32(k_mod_ref(hr2, mkr), ln_sr, eps).to(torch.bfloat16)
        yvr = M_ref.rms_norm_f32(v_mod_ref(hr2, mvr), ln_sr, eps).to(torch.bfloat16)
        ((yqr.float() * goq.float()) + (ykr.float() * gok.float()) + (yvr.float() * gov.float())).mean().backward()

        hf2 = h0.clone().requires_grad_(True)
        mqf, mkf, mvf = mq0.clone().requires_grad_(True), mk0.clone().requires_grad_(True), mv0.clone().requires_grad_(True)
        yqf, ykf, yvf = MG.sliding_qkv_msg_gate_norm(
            hf2, mqf, mkf, mvf, q_mod_f, k_mod_f, v_mod_f, ln_sf, eps, torch.bfloat16,
        )
        ((yqf.float() * goq.float()) + (ykf.float() * gok.float()) + (yvf.float() * gov.float())).mean().backward()

        for yf_i, yr_i in [(yqf, yqr), (ykf, ykr), (yvf, yvr)]:
            torch.testing.assert_close(yf_i.float(), yr_i.float(), rtol=2e-2, atol=3.5e-2)
        for ga, gb in [(hf2.grad, hr2.grad), (mqf.grad, mqr.grad), (mkf.grad, mkr.grad), (mvf.grad, mvr.grad), (ln_sf.grad, ln_sr.grad)]:
            torch.testing.assert_close(ga.float(), gb.float(), rtol=2e-2, atol=5e-3)
        for mod_f, mod_r in [(q_mod_f, q_mod_ref), (k_mod_f, k_mod_ref), (v_mod_f, v_mod_ref)]:
            for pf, pr in zip(mod_f.parameters(), mod_r.parameters()):
                torch.testing.assert_close(pf.grad.float(), pr.grad.float(), rtol=2e-2, atol=5e-3)
    print("  PASS test_msg_gate_unit (standalone, gate+RMSNorm, sliding QKV 3-gate+RMSNorm, saturation)", flush=True)


def test_full_model_and_compile_and_ckpt():
    print(f"[test_full_model_and_compile_and_ckpt] TRITON_INTERPRET={os.environ.get('TRITON_INTERPRET', '0')}", flush=True)
    M_ref = _load_fresh_model_module("full_ref")
    M_jit = _load_fresh_model_module("full_jit")  # 1e-4 BF16 jitter floor across 24 layers
    M_p1 = _load_fresh_model_module("full_p1")    # patch BEFORE compile_blocks
    M_p2 = _load_fresh_model_module("full_p2")    # patch AFTER compile_blocks
    M_p3 = _load_fresh_model_module("full_p3")    # sr-71/d-inkling-ckpt split-checkpoint compatibility

    cfg = dict(
        M_ref.CONFIG,
        vocab=512, hidden=128, inter=192, layers=12, heads=4, kv_heads=2, head_dim=32,
        sliding_window_size=32, d_rel=8, rel_extent=32, loop_start=3, loop_end=9,
        loop_num_passes=3, loop_gate_rank=16, seq_len=128, checkpoint_loop=True,
    )
    ref_model = M_ref.Inkling2Mini(cfg)
    ref_model.init_weights(5603)
    # Give message_queries & conv taps non-zero values so cross-pass message gates & dynamic_sconv have full gradient signal on step 0!
    g = torch.Generator().manual_seed(5604)
    with torch.no_grad():
        ref_model.message_queries.copy_(torch.randn(ref_model.message_queries.shape, generator=g) * 0.25)
        for blk in ref_model.layers:
            if not blk.is_sliding:
                blk.k_sconv_static.copy_(torch.randn(blk.k_sconv_static.shape, generator=g) * 0.1)
                blk.v_sconv_static.copy_(torch.randn(blk.v_sconv_static.shape, generator=g) * 0.1)

    jit_model = M_jit.Inkling2Mini(cfg)
    jit_model.load_state_dict(copy.deepcopy(ref_model.state_dict()))
    gj = torch.Generator().manual_seed(5699)
    with torch.no_grad():
        for p in jit_model.parameters():
            p.add_(torch.randn(p.shape, generator=gj, dtype=p.dtype) * 1e-4)

    p1_model = M_p1.Inkling2Mini(cfg)
    p1_model.load_state_dict(copy.deepcopy(ref_model.state_dict()))

    p2_model = M_p2.Inkling2Mini(cfg)
    p2_model.load_state_dict(copy.deepcopy(ref_model.state_dict()))

    p3_model = M_p3.Inkling2Mini(cfg)
    p3_model.load_state_dict(copy.deepcopy(ref_model.state_dict()))

    DS.patch(M_p1)
    MG.patch(M_p1)
    if os.environ.get("TRITON_INTERPRET") != "1":
        # Verify M.compile_blocks() does NOT clobber M._MSG_GATE in either order!
        M_p1.compile_blocks(backend="aot_eager", dynamic=False)
        assert M_p1._MSG_GATE is MG.msg_gate_fused, "compile_blocks overwrote M_p1._MSG_GATE!"

        M_p2.compile_blocks(backend="aot_eager", dynamic=False)
        DS.patch(M_p2)
        MG.patch(M_p2)
        assert M_p2._MSG_GATE is MG.msg_gate_fused, "patch after compile_blocks did not set M_p2._MSG_GATE!"
    else:
        DS.patch(M_p2)
        MG.patch(M_p2)

    # Test sr-71/d-inkling-ckpt split-checkpoint contract via MG.patch_ckpt
    from torch.utils.checkpoint import checkpoint as _torch_ckpt
    class _DummyCkptMod:
        STATS = {"split_visits": 0}
        @staticmethod
        def _pre(M, blk, hidden_states, normed_blocks, messages, meta):
            raise AssertionError("_pre was not patched by MG.patch_ckpt!")
        @staticmethod
        def _attn(M, blk, q, k, v, rel_states, sinks, meta):
            doc_start, doc_end, _ls, _s1, _s2, _s3, cu_seqlens = meta
            return M.inkling_attn_ref(q, k, v, rel_states, blk.rel_proj.weight, sinks, cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext)
        @staticmethod
        def _post(M, blk, attn_out, q_in, hidden_states, normed_blocks, messages, meta):
            _ds, _de, _ls, same1, same2, same3, _cu = meta
            dtype = hidden_states.dtype
            a_f32 = M._ATTN_POST(attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight, blk.post_attn_sconv, same1, same2, same3)
            if blk.is_block_boundary:
                normed_br = M.unweighted_rms_norm_f32(hidden_states, blk.eps).to(dtype)
                mlp_blocks = [*normed_blocks, normed_br]
                residual = a_f32
            else:
                normed_br = None
                mlp_blocks = normed_blocks
                residual = hidden_states.float() + a_f32
            m_in = M._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
            if messages is not None:
                m_in = blk.mlp_msg_gate(m_in, messages[3])
            m_f32 = M._MLP_POST(
                m_in, blk.post_attention_layernorm, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
            )
            return (residual + m_f32).to(dtype), normed_br
        @classmethod
        def patch(cls, M):
            def grad_ckpt(fn, *args, use_reentrant=False, **kw):
                if isinstance(fn, M.Block) and not kw:
                    cls.STATS["split_visits"] += 1
                    q, k, v, rel_states, sinks, q_in = _torch_ckpt(cls._pre, M, fn, *args, use_reentrant=False)
                    attn_out = cls._attn(M, fn, q, k, v, rel_states, sinks, args[-1])
                    return _torch_ckpt(cls._post, M, fn, attn_out, q_in, *args, use_reentrant=False)
                return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)
            M.grad_ckpt = grad_ckpt
            return M

    DS.patch(M_p3)
    MG.patch(M_p3)
    _DummyCkptMod.patch(M_p3)
    MG.patch_ckpt(_DummyCkptMod)

    # Packed multi-doc sequence (B=2, T=36 with EOS_ID boundaries inside both rows)
    M_ref.EOS_ID = M_jit.EOS_ID = M_p1.EOS_ID = M_p2.EOS_ID = M_p3.EOS_ID = 2
    tok = torch.randint(3, 512, (2, 36), dtype=torch.long)
    tok[0, 9] = 2
    tok[0, 23] = 2
    tok[1, 0] = 2
    tok[1, 15] = 2
    tok[1, 16] = 2
    target = torch.randint(0, 512, (2, 36), dtype=torch.long)
    cu, mx = M_ref.doc_boundaries(tok)

    h_ref = ref_model.hidden(tok.flatten(), cu, mx)
    loss_ref = F.cross_entropy(ref_model.lm_head(h_ref.float()), target.view(-1))
    loss_ref.backward()

    h_jit = jit_model.hidden(tok.flatten(), cu, mx)
    loss_jit = F.cross_entropy(jit_model.lm_head(h_jit.float()), target.view(-1))
    loss_jit.backward()
    jit_loss_diff = abs(float(loss_jit.item() - loss_ref.item()))
    jit_h_diff = _max_abs(h_jit, h_ref)
    jit_g_diff = max(_max_abs(pj.grad, pr.grad) for (_, pr), (_, pj) in zip(ref_model.named_parameters(), jit_model.named_parameters()))
    print(f"  [ref_jitter_1e-4]      loss_diff={jit_loss_diff:.3e}, hidden_max_diff={jit_h_diff:.3e}, grad_max_diff={jit_g_diff:.3e}", flush=True)

    for label, mod in [
        ("patch_before_compile", p1_model),
        ("patch_after_compile", p2_model),
        ("patch_with_inkling_ckpt", p3_model),
    ]:
        h_f = mod.hidden(tok.flatten(), cu, mx)
        loss_f = F.cross_entropy(mod.lm_head(h_f.float()), target.view(-1))
        loss_f.backward()
        loss_diff = abs(float(loss_f.item() - loss_ref.item()))
        h_diff = _max_abs(h_f, h_ref)
        max_g_diff = 0.0
        for (n, pr), (_, pf) in zip(ref_model.named_parameters(), mod.named_parameters()):
            assert pf.grad is not None and not torch.isnan(pf.grad).any(), f"NaN/None grad on {n}"
            max_g_diff = max(max_g_diff, _max_abs(pf.grad, pr.grad))
        print(f"  [{label:23s}] loss_diff={loss_diff:.3e}, hidden_max_diff={h_diff:.3e}, grad_max_diff={max_g_diff:.3e}", flush=True)
        assert loss_diff < 1.5e-2, f"{label} loss_diff={loss_diff}"
        assert h_diff < 0.35, f"{label} h_diff={h_diff}"
        assert max_g_diff < max(2.0, jit_g_diff), f"{label} max_g_diff={max_g_diff}"

    assert _DummyCkptMod.STATS["split_visits"] == 18, f"Expected 18 split_visits, got {_DummyCkptMod.STATS['split_visits']}"
    print("  PASS test_full_model_and_compile_and_ckpt (including sr-71/d-inkling-ckpt split visits=18)", flush=True)


if __name__ == "__main__":
    test_dyn_sconv_unit()
    test_msg_gate_unit()
    test_full_model_and_compile_and_ckpt()
    print("ALL EQUIVALENCE TESTS PASSED.", flush=True)
