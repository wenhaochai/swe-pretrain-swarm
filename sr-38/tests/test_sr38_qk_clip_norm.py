"""Unit, autograd, inference_mode, and AOTAutograd tests for sr38_qk_clip_norm (Area A5 Part C).

Run both:
  1. `TRITON_INTERPRET=1 python3 tests/test_sr38_qk_clip_norm.py`  (executes the @triton.jit kernels)
  2. `python3 tests/test_sr38_qk_clip_norm.py`                     (executes CPU custom_op + Dynamo/AOT checks)
"""
from __future__ import annotations

import os
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

import sr38_qk_clip_norm as sr38
import model as M


LADDER_SHAPES = [
    ("130m", 8, 2, 64, 16),
    ("300m", 12, 4, 64, 16),
    ("520m", 16, 4, 64, 16),
    ("1_2b", 16, 4, 128, 16),
]


def ref_q_rel_clip(
    q_raw: torch.Tensor,
    q_scale: torch.Tensor,
    rel_raw: torch.Tensor,
    rel_scale: torch.Tensor,
    qk_clip: float,
    rel_clip: float,
    log_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, H, HD = q_raw.shape
    DR = rel_raw.shape[2]
    dt = q_raw.dtype
    q = M.scaled_l2_clip(q_raw, q_scale.view(H, HD), qk_clip)
    rel = M.scaled_l2_clip(rel_raw, rel_scale.view(H, DR), rel_clip)
    if log_scale is not None:
        ls = log_scale[:, None, None]
        q = (q.float() * ls).to(dt)
        rel = (rel.float() * ls).to(dt)
    return q, rel


def ref_kv_clip_norm(
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    qk_clip: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = k_conv.dtype
    k = M.l2_clip(k_conv, qk_clip)
    v = M.unweighted_rms_norm_f32(v_conv, eps).to(dt)
    return k, v


def _max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _max_rel_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = max(float(b.float().abs().max().item()), 1.0)
    return _max_diff(a, b) / denom


def _det_seed(*parts: object) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) & 0x7FFFFFFF


def _assert_bf16_close(got: torch.Tensor, ref: torch.Tensor, max_ulps: int = 2) -> None:
    assert got.dtype == ref.dtype == torch.bfloat16 and got.shape == ref.shape
    # Compute 1 BF16 ULP at each reference magnitude (7 mantissa bits -> spacing <= 2^-7 * 2^floor(log2(|x|)))
    ulp = (torch.nextafter(ref.abs(), torch.full_like(ref, float("inf"))).float() - ref.abs().float()).clamp(min=1e-4)
    diff = (got.float() - ref.float()).abs()
    bad = diff > (max_ulps * ulp)
    if bad.any():
        idx = torch.nonzero(bad)[0].tolist()
        raise AssertionError(
            f"BF16 diff exceeds {max_ulps} ULPs at {idx}: got={float(got[tuple(idx)])}, "
            f"ref={float(ref[tuple(idx)])}, diff={float(diff[tuple(idx)])}, ulp={float(ulp[tuple(idx)])}"
        )


def test_fp32_and_bf16_kernels() -> None:
    sr38.set_enabled(True)
    interp = os.environ.get("TRITON_INTERPRET") == "1"
    n_list = [1, 7, 37] if interp else [0, 1, 7, 19, 64, 259]

    for name, H, KV, HD, DR in LADDER_SHAPES:
        for N in n_list:
            for dtype in (torch.float32, torch.bfloat16):
                for has_ls in (False, True):
                    g = torch.Generator().manual_seed(_det_seed(name, N, str(dtype), has_ls))
                    # Mix unclipped, clipped, and exact-zero rows to exercise all branches.
                    q0 = torch.randn((N, H, HD), generator=g, dtype=torch.float32) * 3.5
                    r0 = torch.randn((N, H, DR), generator=g, dtype=torch.float32) * 4.0
                    if N >= 3:
                        q0[0].zero_()
                        r0[0].zero_()
                        q0[1] *= 0.01
                        r0[1] *= 0.01
                        q0[2] *= 10.0
                        r0[2] *= 10.0
                    # In Inkling2Mini, q_scale and rel_scale are FP32 parameters even when activations are BF16;
                    # test both FP32 scale (has_ls=True) and matching-dtype scale (has_ls=False).
                    sc_dt = torch.float32 if has_ls else dtype
                    qs0 = (torch.randn((H * HD,), generator=g, dtype=torch.float32) * 0.5 + 1.0).to(sc_dt)
                    rs0 = (torch.randn((H, DR), generator=g, dtype=torch.float32) * 0.5 + 1.0).to(sc_dt)
                    q0 = q0.to(dtype)
                    r0 = r0.to(dtype)
                    ls = (torch.rand((N,), generator=g, dtype=torch.float32) * 1.5 + 0.5) if has_ls else None

                    dq_u = torch.randn((N, H, HD), generator=g, dtype=dtype)
                    dr_u = torch.randn((N, H, DR), generator=g, dtype=dtype)

                    # Reference
                    q_ref_in = q0.detach().clone().requires_grad_(True)
                    qs_ref_in = qs0.detach().clone().requires_grad_(True)
                    r_ref_in = r0.detach().clone().requires_grad_(True)
                    rs_ref_in = rs0.detach().clone().requires_grad_(True)
                    q_ref, rel_ref = ref_q_rel_clip(q_ref_in, qs_ref_in, r_ref_in, rs_ref_in, 8.0, 6.0, ls)
                    if N > 0:
                        torch.autograd.backward([q_ref, rel_ref], [dq_u, dr_u])

                    # Candidate
                    q_in = q0.detach().clone().requires_grad_(True)
                    qs_in = qs0.detach().clone().requires_grad_(True)
                    r_in = r0.detach().clone().requires_grad_(True)
                    rs_in = rs0.detach().clone().requires_grad_(True)
                    q_got, rel_got = sr38.fused_q_rel_clip(q_in, qs_in, r_in, rs_in, 8.0, 6.0, ls)
                    if N > 0:
                        torch.autograd.backward([q_got, rel_got], [dq_u, dr_u])

                    if N > 0:
                        if dtype == torch.float32:
                            assert _max_diff(q_got, q_ref) <= 2e-6, (name, N, has_ls, _max_diff(q_got, q_ref))
                            assert _max_diff(rel_got, rel_ref) <= 2e-6, (name, N, has_ls, _max_diff(rel_got, rel_ref))
                            assert _max_diff(q_in.grad, q_ref_in.grad) <= 5e-6, (
                                name, N, has_ls, _max_diff(q_in.grad, q_ref_in.grad)
                            )
                            assert _max_diff(r_in.grad, r_ref_in.grad) <= 5e-6, (
                                name, N, has_ls, _max_diff(r_in.grad, r_ref_in.grad)
                            )
                            assert _max_rel_diff(qs_in.grad, qs_ref_in.grad) <= 2e-6, (
                                name, N, has_ls, _max_rel_diff(qs_in.grad, qs_ref_in.grad)
                            )
                            assert _max_rel_diff(rs_in.grad, rs_ref_in.grad) <= 2e-6, (
                                name, N, has_ls, _max_rel_diff(rs_in.grad, rs_ref_in.grad)
                            )
                        elif not interp:
                            _assert_bf16_close(q_got.detach(), q_ref.detach(), max_ulps=0)
                            _assert_bf16_close(rel_got.detach(), rel_ref.detach(), max_ulps=0)
                            _assert_bf16_close(q_in.grad, q_ref_in.grad, max_ulps=2)
                            _assert_bf16_close(r_in.grad, r_ref_in.grad, max_ulps=2)
                            if sc_dt == torch.float32:
                                assert _max_rel_diff(qs_in.grad, qs_ref_in.grad) <= 2e-6
                                assert _max_rel_diff(rs_in.grad, rs_ref_in.grad) <= 2e-6
                            else:
                                _assert_bf16_close(qs_in.grad, qs_ref_in.grad, max_ulps=2)
                                _assert_bf16_close(rs_in.grad, rs_ref_in.grad, max_ulps=2)
                        else:
                            # Triton's Python interpreter stores bf16 via uint16 RTZ truncation (SM90 PTX emits cvt.rn.bf16.f32),
                            # which accumulates <= 0.5 bf16 ULP/row across N rows on scale grads.
                            _assert_bf16_close(q_got.detach(), q_ref.detach(), max_ulps=3 if has_ls else 1)
                            _assert_bf16_close(rel_got.detach(), rel_ref.detach(), max_ulps=3 if has_ls else 1)
                            torch.testing.assert_close(q_in.grad, q_ref_in.grad, rtol=2.5e-2, atol=2e-2)
                            torch.testing.assert_close(r_in.grad, r_ref_in.grad, rtol=2.5e-2, atol=2e-2)
                            ds_atol = max(3e-2, 5e-3 * N)
                            torch.testing.assert_close(qs_in.grad, qs_ref_in.grad, rtol=2.5e-2, atol=ds_atol)
                            torch.testing.assert_close(rs_in.grad, rs_ref_in.grad, rtol=2.5e-2, atol=ds_atol)

                # Test fused_kv_clip_norm
                g2 = torch.Generator().manual_seed(_det_seed(name, N, str(dtype), "kv"))
                k0 = (torch.randn((N, KV, HD), generator=g2, dtype=torch.float32) * 3.5).to(dtype)
                v0 = (torch.randn((N, KV, HD), generator=g2, dtype=torch.float32) * 2.0).to(dtype)
                if N >= 2:
                    k0[0].zero_()
                    v0[0].zero_()
                dk_u = torch.randn((N, KV, HD), generator=g2, dtype=dtype)
                dv_u = torch.randn((N, KV, HD), generator=g2, dtype=dtype)

                k_ref_in = k0.detach().clone().requires_grad_(True)
                v_ref_in = v0.detach().clone().requires_grad_(True)
                k_ref, v_ref = ref_kv_clip_norm(k_ref_in, v_ref_in, 8.0, 1e-6)
                if N > 0:
                    torch.autograd.backward([k_ref, v_ref], [dk_u, dv_u])

                k_in = k0.detach().clone().requires_grad_(True)
                v_in = v0.detach().clone().requires_grad_(True)
                k_got, v_got = sr38.fused_kv_clip_norm(k_in, v_in, 8.0, 1e-6)
                if N > 0:
                    torch.autograd.backward([k_got, v_got], [dk_u, dv_u])

                if N > 0:
                    if dtype == torch.float32:
                        assert _max_diff(k_got, k_ref) <= 2e-6, (name, N, _max_diff(k_got, k_ref))
                        assert _max_diff(v_got, v_ref) <= 2e-6, (name, N, _max_diff(v_got, v_ref))
                        assert _max_diff(k_in.grad, k_ref_in.grad) <= 5e-6, (
                            name, N, _max_diff(k_in.grad, k_ref_in.grad)
                        )
                        assert _max_diff(v_in.grad, v_ref_in.grad) <= 5e-6, (
                            name, N, _max_diff(v_in.grad, v_ref_in.grad)
                        )
                    elif not interp:
                        _assert_bf16_close(k_got.detach(), k_ref.detach(), max_ulps=0)
                        _assert_bf16_close(v_got.detach(), v_ref.detach(), max_ulps=1)
                        _assert_bf16_close(k_in.grad, k_ref_in.grad, max_ulps=2)
                        _assert_bf16_close(v_in.grad, v_ref_in.grad, max_ulps=2)
                    else:
                        _assert_bf16_close(k_got.detach(), k_ref.detach(), max_ulps=1)
                        _assert_bf16_close(v_got.detach(), v_ref.detach(), max_ulps=1)
                        torch.testing.assert_close(k_in.grad, k_ref_in.grad, rtol=2.5e-2, atol=2e-2)
                        torch.testing.assert_close(v_in.grad, v_ref_in.grad, rtol=2.5e-2, atol=2e-2)

    print(f"[OK] test_fp32_and_bf16_kernels (TRITON_INTERPRET={int(interp)}) across {len(LADDER_SHAPES)} ladder shapes")


def test_inference_mode_and_partial_grads() -> None:
    sr38.set_enabled(True)
    N, H, KV, HD, DR = 17, 8, 2, 64, 16
    with torch.inference_mode():
        q = torch.randn(N, H, HD, dtype=torch.bfloat16)
        qs = torch.ones(H, HD, dtype=torch.bfloat16)
        r = torch.randn(N, H, DR, dtype=torch.bfloat16)
        rs = torch.ones(H, DR, dtype=torch.bfloat16)
        ls = torch.linspace(1.0, 1.5, N, dtype=torch.float32)
        qo, ro = sr38.fused_q_rel_clip(q, qs, r, rs, 8.0, 6.0, ls)
        k = torch.randn(N, KV, HD, dtype=torch.bfloat16)
        v = torch.randn(N, KV, HD, dtype=torch.bfloat16)
        ko, vo = sr38.fused_kv_clip_norm(k, v, 8.0, 1e-6)
        qu, ku, vu, ru = sr38.fused_qkv_rel_clip_norm(q, qs, r, rs, k, v, 8.0, 6.0, 1e-6, ls)
        qo_ref, ro_ref = ref_q_rel_clip(q, qs, r, rs, 8.0, 6.0, ls)
        ko_ref, vo_ref = ref_kv_clip_norm(k, v, 8.0, 1e-6)
        _assert_bf16_close(qo, qo_ref, max_ulps=3)
        _assert_bf16_close(ro, ro_ref, max_ulps=3)
        _assert_bf16_close(ko, ko_ref, max_ulps=1)
        _assert_bf16_close(vo, vo_ref, max_ulps=1)
        assert torch.equal(qu, qo) and torch.equal(ku, ko) and torch.equal(vu, vo) and torch.equal(ru, ro)

    # Differentiate only one output of each pair + unified N=0 & partial grads
    q2 = torch.randn(N, H, HD, dtype=torch.float32, requires_grad=True)
    qs2 = torch.ones(H, HD, dtype=torch.float32, requires_grad=True)
    r2 = torch.randn(N, H, DR, dtype=torch.float32, requires_grad=True)
    rs2 = torch.ones(H, DR, dtype=torch.float32, requires_grad=True)
    k2 = torch.randn(N, KV, HD, dtype=torch.float32, requires_grad=True)
    v2 = torch.randn(N, KV, HD, dtype=torch.float32, requires_grad=True)
    qo2, ko2, vo2, ro2 = sr38.fused_qkv_rel_clip_norm(q2, qs2, r2, rs2, k2, v2, 8.0, 6.0, 1e-6)
    (qo2.sum() + vo2.sum()).backward()
    assert q2.grad is not None and r2.grad is not None and float(r2.grad.abs().max()) == 0.0
    assert k2.grad is not None and v2.grad is not None and float(k2.grad.abs().max()) == 0.0
    q0_z, k0_z, v0_z, r0_z = sr38.fused_qkv_rel_clip_norm(
        q2[:0], qs2, r2[:0], rs2, k2[:0], v2[:0], 8.0, 6.0, 1e-6
    )
    assert q0_z.shape[0] == 0 and k0_z.shape[0] == 0 and v0_z.shape[0] == 0 and r0_z.shape[0] == 0
    print("[OK] test_inference_mode_and_partial_grads")


def test_model_attn_pre_and_aot_partition() -> None:
    if os.environ.get("TRITON_INTERPRET") == "1":
        # Keep TRITON_INTERPRET run focused on kernel numerical tests; model + AOT runs in fast CPU pass.
        N = 16
    else:
        N = 64

    D, H, KV, HD, DR = 128, 8, 2, 16, 16
    for dtype in (torch.float32, torch.bfloat16):
        g = torch.Generator().manual_seed(1234 if dtype == torch.float32 else 5678)
        cu = torch.tensor([0, N // 2, N], dtype=torch.int32)
        _, _, ls, same, same2, same3 = M.build_doc_meta(cu, N, 8, 0.2)

        def make_inputs():
            tensors = {
                "q_in": (torch.randn(N, D, generator=g, dtype=dtype) * 0.5),
                "k_in": (torch.randn(N, D, generator=g, dtype=dtype) * 0.5),
                "v_in": (torch.randn(N, D, generator=g, dtype=dtype) * 0.5),
                "wq": (torch.randn(H * HD, D, generator=g, dtype=torch.float32) * 0.2),
                "q_scale": torch.ones(H * HD, dtype=torch.float32),
                "wk": (torch.randn(KV * HD, D, generator=g, dtype=torch.float32) * 0.2),
                "k_sconv_w": (torch.randn(4, 1, KV * HD, generator=g, dtype=torch.float32) * 0.1),
                "k_static_w": (torch.randn(4, 1, KV * HD, generator=g, dtype=torch.float32) * 0.1),
                "k_wproj": (torch.randn(KV * 4, D, generator=g, dtype=torch.float32) * 0.1),
                "wv": (torch.randn(KV * HD, D, generator=g, dtype=torch.float32) * 0.2),
                "v_sconv_w": (torch.randn(4, 1, KV * HD, generator=g, dtype=torch.float32) * 0.1),
                "v_static_w": (torch.randn(4, 1, KV * HD, generator=g, dtype=torch.float32) * 0.1),
                "v_wproj": (torch.randn(KV * 4, D, generator=g, dtype=torch.float32) * 0.1),
                "wsink": (torch.randn(H, D, generator=g, dtype=torch.float32) * 0.1),
                "wrel": (torch.randn(H * DR, D, generator=g, dtype=torch.float32) * 0.2),
                "rel_scale": torch.ones(H * DR, dtype=torch.float32),
            }
            return tensors

        base = make_inputs()
        uq = torch.randn(N, H, HD, generator=g, dtype=dtype)
        uk = torch.randn(N, KV, HD, generator=g, dtype=dtype)
        uv = torch.randn(N, KV, HD, generator=g, dtype=dtype)
        urel = torch.randn(N, H, DR, generator=g, dtype=dtype)
        usink = torch.randn(N, H, generator=g, dtype=torch.float32)

        for is_full in (False, True):
            res_map = {}
            for mode_name, enabled in (("ref", False), ("sr38", True)):
                sr38.set_enabled(enabled)
                inp = {k: v.detach().clone().requires_grad_(True) for k, v in base.items()}
                if not is_full:
                    outs = M._sliding_attn_pre(
                        inp["q_in"], inp["k_in"], inp["v_in"],
                        inp["wq"], inp["q_scale"],
                        inp["wk"], inp["k_sconv_w"],
                        inp["wv"], inp["v_sconv_w"],
                        inp["wsink"], inp["wrel"], inp["rel_scale"],
                        same, same2, same3,
                        H, KV, HD, DR, 8.0, 6.0, 1e-6,
                    )
                else:
                    outs = M._full_attn_pre(
                        inp["q_in"], inp["k_in"], inp["v_in"],
                        inp["wq"], inp["q_scale"],
                        inp["wk"], inp["k_static_w"], inp["k_wproj"],
                        inp["wv"], inp["v_static_w"], inp["v_wproj"],
                        inp["wsink"], inp["wrel"], inp["rel_scale"],
                        ls, same, same2, same3,
                        H, KV, HD, DR, 8.0, 6.0, 1e-6,
                    )
                torch.autograd.backward(list(outs), [uq, uk, uv, urel, usink])
                res_map[mode_name] = (outs, inp)

            outs_ref, inp_ref = res_map["ref"]
            outs_got, inp_got = res_map["sr38"]
            interp = os.environ.get("TRITON_INTERPRET") == "1"
            for o_g, o_r in zip(outs_got, outs_ref):
                if dtype == torch.float32:
                    assert _max_diff(o_g, o_r) <= 1e-5, (is_full, _max_diff(o_g, o_r))
                elif not interp:
                    assert _max_diff(o_g, o_r) <= 2e-2, (is_full, _max_diff(o_g, o_r))
                else:
                    torch.testing.assert_close(o_g, o_r, rtol=2.5e-2, atol=4e-2)
            for k in inp_ref:
                if inp_ref[k].grad is not None:
                    if dtype == torch.float32:
                        assert _max_diff(inp_got[k].grad, inp_ref[k].grad) <= 1e-5, (
                            is_full, k, _max_diff(inp_got[k].grad, inp_ref[k].grad)
                        )
                    elif not interp:
                        assert _max_diff(inp_got[k].grad, inp_ref[k].grad) <= 2e-2, (
                            is_full, k, _max_diff(inp_got[k].grad, inp_ref[k].grad)
                        )
                    else:
                        torch.testing.assert_close(inp_got[k].grad, inp_ref[k].grad, rtol=3e-2, atol=8e-2)

    if os.environ.get("TRITON_INTERPRET") != "1":
        from torch._subclasses.fake_tensor import FakeTensorMode
        from functorch.compile import aot_function, make_boxed_func, min_cut_rematerialization_partition

        sr38.set_enabled(True)
        for sz_name, D_s, H_s, KV_s, HD_s in (("520m", 1024, 16, 4, 64), ("1_2b", 2048, 16, 4, 128)):
            N_s, DR_s = 32768, 16
            captured = {}

            def fw_compiler(gm, _):
                captured["fw"] = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
                saved = [n for n in gm.graph.nodes if n.op == "output"][0].args[0]
                captured["saved_bytes"] = sum(
                    s.numel() * s.element_size() for s in saved[5:] if isinstance(s, torch.Tensor)
                )
                return make_boxed_func(gm.forward)

            def bw_compiler(gm, _):
                captured["bw"] = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
                return make_boxed_func(gm.forward)

            with FakeTensorMode() as mode:
                q_in = torch.empty((N_s, D_s), dtype=torch.bfloat16)
                k_in = torch.empty((N_s, D_s), dtype=torch.bfloat16)
                v_in = torch.empty((N_s, D_s), dtype=torch.bfloat16)
                wq = torch.empty((H_s * HD_s, D_s), dtype=torch.float32)
                qs = torch.empty((H_s * HD_s,), dtype=torch.float32)
                wk = torch.empty((KV_s * HD_s, D_s), dtype=torch.float32)
                ksw = torch.empty((4, 1, KV_s * HD_s), dtype=torch.float32)
                wv = torch.empty((KV_s * HD_s, D_s), dtype=torch.float32)
                vsw = torch.empty((4, 1, KV_s * HD_s), dtype=torch.float32)
                wsink = torch.empty((H_s, D_s), dtype=torch.float32)
                wrel = torch.empty((H_s * DR_s, D_s), dtype=torch.float32)
                rs = torch.empty((H_s * DR_s,), dtype=torch.float32)
                s1 = torch.ones((N_s - 1, 1), dtype=torch.float32)
                s2 = torch.ones((N_s - 2, 1), dtype=torch.float32)
                s3 = torch.ones((N_s - 3, 1), dtype=torch.float32)
                args = [q_in, k_in, v_in, wq, qs, wk, ksw, wv, vsw, wsink, wrel, rs]
                for t in args:
                    t.requires_grad_(True)

                exp = torch._dynamo.explain(M._sliding_attn_pre)(
                    *args, s1, s2, s3, H_s, KV_s, HD_s, DR_s, 8.0, 6.0, 1e-6
                )
                assert exp.graph_break_count == 0, f"Unexpected graph breaks: {exp}"

                fn = lambda *a: M._sliding_attn_pre(
                    *a, H_s, KV_s, HD_s, DR_s, 8.0, 6.0, 1e-6
                )
                aot_fn = aot_function(
                    fn,
                    fw_compiler=fw_compiler,
                    bw_compiler=bw_compiler,
                    partition_fn=min_cut_rematerialization_partition,
                )
                outs = aot_fn(*args, s1, s2, s3)
                loss = sum(o.float().sum() for o in outs)
                loss.backward()

            assert "sr38.fused_qkv_rel_clip_norm_fwd.default" in captured["fw"], captured["fw"]
            assert "sr38.fused_qkv_rel_clip_norm_bwd.default" in captured["bw"], captured["bw"]
            assert "aten.linalg_vector_norm.default" not in captured["fw"], captured["fw"]
            assert "aten.sum.dim_IntList" not in captured["bw"], captured["bw"]

            # Also verify CUDA triton_op path decomposes directly into C++ triton_kernel_wrapper
            # (1 heterogeneous fwd launch, 2 bwd launches, 0 Python custom_op callbacks).
            import triton
            from triton.backends.compiler import GPUTarget

            class _MockSM90Driver:
                def get_current_target(self):
                    return GPUTarget("cuda", 90, 32)

                def get_active_torch_device(self):
                    return torch.device("cpu")

            captured_triton = {}
            orig_use_cuda = sr38._use_cuda_triton
            orig_driver = getattr(triton.runtime.driver, "_active", None)
            sr38._use_cuda_triton = lambda _x: True
            if not torch.cuda.is_available():
                triton.runtime.driver.set_active(_MockSM90Driver())
            try:
                def fw_triton(gm, _):
                    captured_triton["fw"] = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
                    return make_boxed_func(gm.forward)

                def bw_triton(gm, _):
                    captured_triton["bw"] = [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]
                    return make_boxed_func(gm.forward)

                with FakeTensorMode():
                    q_t = torch.empty((N_s, H_s, HD_s), dtype=torch.bfloat16, requires_grad=True)
                    qs_t = torch.empty((H_s * HD_s,), dtype=torch.float32, requires_grad=True)
                    r_t = torch.empty((N_s, H_s, DR_s), dtype=torch.bfloat16, requires_grad=True)
                    rs_t = torch.empty((H_s * DR_s,), dtype=torch.float32, requires_grad=True)
                    k_t = torch.empty((N_s, KV_s, HD_s), dtype=torch.bfloat16, requires_grad=True)
                    v_t = torch.empty((N_s, KV_s, HD_s), dtype=torch.bfloat16, requires_grad=True)
                    ls_t = torch.empty((N_s,), dtype=torch.float32)

                    fn_t = lambda qa, qsa, ra, rsa, ka, va, lsa: sr38.fused_qkv_rel_clip_norm(
                        qa, qsa, ra, rsa, ka, va, 16.0, 16.0, 1e-6, lsa
                    )
                    aot_t = aot_function(
                        fn_t,
                        fw_compiler=fw_triton,
                        bw_compiler=bw_triton,
                        partition_fn=min_cut_rematerialization_partition,
                    )
                    outs_t = aot_t(q_t, qs_t, r_t, rs_t, k_t, v_t, ls_t)
                    sum(o.float().sum() for o in outs_t).backward()
            finally:
                sr38._use_cuda_triton = orig_use_cuda
                if not torch.cuda.is_available():
                    triton.runtime.driver._active = orig_driver

            fw_wraps = [t for t in captured_triton["fw"] if "triton_kernel_wrapper" in t]
            bw_wraps = [t for t in captured_triton["bw"] if "triton_kernel_wrapper" in t]
            assert len(fw_wraps) == 1, captured_triton["fw"]
            assert len(bw_wraps) == 2, captured_triton["bw"]
            assert not any("sr38.fused_qkv_rel_clip_norm" in t for t in captured_triton["fw"] + captured_triton["bw"])
            print(
                f"[OK] AOTAutograd {sz_name}: 0 graph breaks, 0 norm/sum ops, "
                f"triton_op=(fw={len(fw_wraps)}, bw={len(bw_wraps)}), "
                f"saved={captured['saved_bytes']/1e6:.2f} MB"
            )

        # Verify state_dict keys & shapes invariance
        tiny_cfg = {
            "vocab": 256, "hidden": 64, "inter": 128, "layers": 2,
            "heads": 4, "kv_heads": 2, "head_dim": 16,
            "loop_num_passes": 1, "loop_start": 0, "loop_end": 0,
        }
        M.configure_kernel_set("v2_base")
        m_ref = M.Inkling2Mini(tiny_cfg)
        sd_ref = {k: tuple(v.shape) for k, v in m_ref.state_dict().items()}
        M.configure_kernel_set("gd_joint_opt")
        m_opt = M.Inkling2Mini(tiny_cfg)
        sd_opt = {k: tuple(v.shape) for k, v in m_opt.state_dict().items()}
        assert sd_ref == sd_opt, "state_dict keys/shapes changed!"
        print(f"[OK] state_dict invariance ({len(sd_opt)} keys identical)")


def test_sm90_binder_and_dynamic_n_cubins() -> None:
    if os.environ.get("TRITON_INTERPRET") == "1" or not getattr(sr38, "_HAS_TRITON", False):
        return
    import triton
    import triton.compiler as tc
    from triton.backends.compiler import GPUTarget
    from triton.runtime.jit import create_function_from_signature

    target = GPUTarget("cuda", 90, 32)
    backend = triton.compiler.make_backend(target)

    class _FakePtr:
        def __init__(self, dtype, ptr=0x100000):
            self.dtype = dtype
            self._ptr = ptr

        def data_ptr(self):
            return self._ptr

    def _compile_one(jit_fn, args, kwargs):
        binder = create_function_from_signature(jit_fn.signature, jit_fn.params, backend)
        bound_args, specialization, options = binder(*args, **kwargs)
        options, signature, constexprs, attrs = jit_fn._pack_args(
            backend, kwargs, bound_args, specialization, options
        )
        src = tc.ASTSource(fn=jit_fn, signature=signature, constexprs=constexprs, attrs=attrs)
        triton.compile(src, target=target, options=options.__dict__)

    bf16_p = _FakePtr(torch.bfloat16)
    fp32_p = _FakePtr(torch.float32)
    compiled_cnt = 0
    for N, H, KV, HD in [
        (1, 1, 1, 64),
        (1, 8, 2, 64),
        (17, 12, 4, 64),
        (32768, 16, 4, 64),
        (32768, 16, 4, 128),
    ]:
        bm, bh, q_tiles, mkv, kv_tiles = sr38._pick_het_fwd_cfg(N, H, KV, HD, True)
        gh = triton.cdiv(H, bh)
        q_ctas = triton.cdiv(N, q_tiles * bm) * gh
        for has_ls in (False, True):
            _compile_one(
                sr38._het_qkv_rel_fwd_kernel,
                (bf16_p, fp32_p, bf16_p, fp32_p, fp32_p, bf16_p, bf16_p, bf16_p, bf16_p, bf16_p, bf16_p,
                 N, N * KV, 16.0, 8.0, 1e-6, 1.0 / HD, q_ctas),
                dict(GRID_H=gh, H=H, HD=HD, DR=16, BM=bm, BH=bh, Q_TILES=q_tiles, MKV=mkv, KV_TILES=kv_tiles,
                     HAS_LOG_SCALE=has_ls, OUT_BF16=True, num_warps=4),
            )
            compiled_cnt += 1

        bh_b, rows_q, mkv_b, kv_tiles_b = sr38._pick_het_bwd_cfg(N, H, KV, HD, True)
        gh_b = triton.cdiv(H, bh_b)
        grid_n = triton.cdiv(N, rows_q)
        q_ctas_b = grid_n * gh_b
        for has_ls in (False, True):
            _compile_one(
                sr38._het_qkv_rel_bwd_kernel,
                (bf16_p, bf16_p, bf16_p, bf16_p, bf16_p, fp32_p, bf16_p, fp32_p, fp32_p, bf16_p, bf16_p,
                 bf16_p, bf16_p, bf16_p, bf16_p, fp32_p,
                 N, N * KV, 16.0, 8.0, 1e-6, 1.0 / HD, q_ctas_b),
                dict(GRID_H=gh_b, H=H, HD=HD, DR=16, BH=bh_b, ROWS_Q=rows_q, MKV=mkv_b, KV_TILES=kv_tiles_b,
                     HAS_LOG_SCALE=has_ls, OUT_BF16=True, num_warps=4),
            )
            compiled_cnt += 1

    binder_f = create_function_from_signature(
        sr38._het_qkv_rel_fwd_kernel.signature, sr38._het_qkv_rel_fwd_kernel.params, backend
    )
    keys = set()
    for N in [1, 2, 15, 16, 17, 63, 64, 517, 19189, 32768]:
        bm, bh, q_tiles, mkv, kv_tiles = sr38._pick_het_fwd_cfg(N, 8, 2, 64, True)
        gh = triton.cdiv(8, bh)
        q_ctas = triton.cdiv(N, q_tiles * bm) * gh
        for has_ls in (False, True):
            _, spec, _ = binder_f(
                bf16_p, fp32_p, bf16_p, fp32_p, fp32_p, bf16_p, bf16_p, bf16_p, bf16_p, bf16_p, bf16_p,
                N, N * 2, 16.0, 8.0, 1e-6, 1.0 / 64, q_ctas,
                GRID_H=gh, H=8, HD=64, DR=16, BM=bm, BH=bh, Q_TILES=q_tiles, MKV=mkv, KV_TILES=kv_tiles,
                HAS_LOG_SCALE=has_ls, OUT_BF16=True, num_warps=4,
            )
            keys.add((str(spec), has_ls))
    assert len(keys) == 2, f"Expected 2 cubin keys across dynamic N, got {len(keys)}"
    print(f"[OK] SM90 C++ binder + {compiled_cnt} cubins + 2-key dynamic-N scoring invariance")


if __name__ == "__main__":
    test_fp32_and_bf16_kernels()
    test_inference_mode_and_partial_grads()
    test_model_attn_pre_and_aot_partition()
    test_sm90_binder_and_dynamic_n_cubins()
    print("ALL TESTS PASSED")
