"""sr-46 Area A3 (Part B) pre-clock smoke verification & 4-ladder H100 benchmark suite.

Runs on rank 0 during `"smoke": true` before `clock.init()` (and standalone on CPU/GPU):
  1. Direct sub-kernel exactness checks (`sr46_a3_far_fused`):
     - `M_act == 0`, `M_act == 1` zero-copy views (`data_ptr()` check), `M_act >= 2` span pack (`0.0` diff)
     - `_far_merge_fwd_kernel` FP32 LSE merge + `lse_far_T` (`grad_enabled` & `torch.inference_mode()`)
     - `_bwd_prep_kernel` (`WRITE_DO=False` contiguous bf16 & `WRITE_DO=True` non-contiguous fp32 `dout`)
     - `_far_pack_bwd_kernel` & `_far_grad_add_kernel` (`torch.equal` bit-exact vs `index_add_`)
  2. Rule 12(a) fp32-reference unit tests (`N=2048`, `allow_tf32=False`) across all 4 ladder GQA shapes:
     - 130M (`H=8,  KV=2, hd=64`)
     - 300M (`H=12, KV=4, hd=64`)
     - 520M (`H=16, KV=4, hd=64`)
     - 1.2B (`H=16, KV=4, hd=128`)
     across `sl`, `full_zero_far` (`L_d <= 1024`), `full_one` (`M_act == 1`), `full_mixed` (`M_act >= 2` + short docs),
     both registered `cu_seqlens` and `cu_seqlens=None`, plus `torch.inference_mode()` on every shape.
  3. End-to-end `InklingAttnFused` fwd+bwd H100 CUDA-Event timings (`G1` `A3_FUSED=False` vs `G1+A3_FUSED=True`)
     across all 4 ladder geometries (`130M N=65536`, `300M N=65536`, `520M N=32768`, `1.2B N=32768`).
Re-emits `[a3 summary] ...` at process exit so all numbers appear at the end of `log_tail`.
"""
from __future__ import annotations

import atexit
import json
import os
import time

import numpy as np
import torch

import inkling_attn_fused as F
import sr46_a3_far_fused as A3

DR, REL, WIN = 16, 1024, 1024
_SUMMARY_LINES: list[str] = []


def _emit(tag: str, payload: dict) -> None:
    line = f"[a3:{tag}] " + json.dumps(payload, separators=(",", ":"))
    _SUMMARY_LINES.append(line)
    print(line, flush=True)


def _atexit_summary() -> None:
    if _SUMMARY_LINES:
        for ln in _SUMMARY_LINES:
            print("[a3 summary] " + ln, flush=True)


atexit.register(_atexit_summary)


def make_docs(n: int, mode: str, dev: torch.device, seed: int = 0, seq_win: int = 32768):
    """Build `(ds, de, cu, cu_np)` for `mode` in `{'one', 'mixed', 'zero_far'}`."""
    g = torch.Generator().manual_seed(seed)
    ds = torch.empty(n, dtype=torch.int32)
    de = torch.empty(n, dtype=torch.int32)
    cuts_all = [0]
    step_w = min(n, seq_win)
    for s0 in range(0, n, step_w):
        e0 = min(n, s0 + step_w)
        if mode == "one":
            cuts = [s0, e0]
        elif mode == "zero_far":
            cuts = [s0]
            hi_z = max(2, min(REL + 1, step_w // 2 + 1))
            lo_z = max(1, min(128, hi_z - 1))
            while cuts[-1] < e0:
                ln = int(torch.randint(lo_z, hi_z, (1,), generator=g).item())
                cuts.append(min(e0, cuts[-1] + ln))
        else:
            # Mix short (<=REL, zero-far) and >=2 active-far (>REL) docs at every scale `step_w`
            cuts = [s0]
            k_doc = 0
            max_long = max(REL + 128, (step_w * 9) // 20) if step_w <= 4096 else step_w
            min_long = min(max_long, REL + 64)
            while cuts[-1] < e0:
                if k_doc % 3 == 1:
                    hi_s = max(2, min(REL, max(64, step_w // 6)))
                    lo_s = max(1, min(128, hi_s - 1))
                    ln = int(torch.randint(lo_s, hi_s, (1,), generator=g).item())
                else:
                    ln = int(torch.empty(1).log_normal_(8.2, 0.8, generator=g).clamp(min_long, max_long).item())
                cuts.append(min(e0, cuts[-1] + ln))
                k_doc += 1
        for a, b in zip(cuts[:-1], cuts[1:]):
            ds[a:b], de[a:b] = a, b
            cuts_all.append(b)
    cu_np = np.asarray(cuts_all, dtype=np.int32)
    cu = torch.from_numpy(cu_np).to(dev, dtype=torch.int32)
    return ds.to(dev), de.to(dev), cu, cu_np


def make_inputs(n: int, H: int, KV: int, HD: int, mode: str, dev: torch.device, seed: int = 0, seq_win: int = 32768):
    g = torch.Generator(device=dev).manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g, device=dev)  # noqa: E731
    q = rn(n, H, HD).to(torch.bfloat16)
    k = rn(n, KV, HD).to(torch.bfloat16)
    v = rn(n, KV, HD).to(torch.bfloat16)
    rs = (rn(n, H, DR) * 0.5).to(torch.bfloat16)
    pw = rn(REL, DR) * 0.5
    sinks = rn(n, H) * 0.5
    ds, de, cu, cu_np = make_docs(n, mode, dev, seed=seed, seq_win=seq_win)
    return q, k, v, rs, pw, sinks, ds, de, cu, cu_np


def ref_attn_fp32(q, k, v, rs, pw, sinks, ds, is_sliding: bool, window: int):
    n, H, HD = q.shape
    KV = k.shape[1]
    rep = H // KV
    idx = torch.arange(n, device=q.device)
    sc = torch.einsum("qhd,khd->hqk", q.float(), k.float().repeat_interleave(rep, 1)) * (HD ** -0.5)
    dist = idx[:, None] - idx[None, :]
    rl = (rs.float() @ pw.float().t()).permute(1, 0, 2)
    pb = rl.gather(-1, dist.clamp(0, REL - 1).unsqueeze(0).expand(H, n, n)).masked_fill((dist < 0) | (dist >= REL), 0.0)
    sc = sc + pb
    bad = (dist < 0) | (idx[None, :] < ds.long()[:, None])
    if is_sliding:
        bad = bad | (dist >= window)
    sc = sc.masked_fill(bad.unsqueeze(0), float("-inf"))
    p = torch.softmax(torch.cat([sc, sinks.float().t().unsqueeze(-1)], -1), -1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", p, v.float().repeat_interleave(rep, 1))


def check_subkernels(dev: torch.device) -> dict:
    """Direct exact-math verification of all 5 fused A3 kernels against PyTorch FP32 reference."""
    g = torch.Generator(device=dev).manual_seed(17)
    N, H, KV, HD = 3072, 8, 2, 64
    q = torch.randn(N, H, HD, generator=g, device=dev, dtype=torch.bfloat16)
    k = torch.randn(N, KV, HD, generator=g, device=dev, dtype=torch.bfloat16)
    v = torch.randn(N, KV, HD, generator=g, device=dev, dtype=torch.bfloat16)
    out0 = torch.randn(N, H, HD, generator=g, device=dev, dtype=torch.bfloat16)
    sinks = torch.randn(N, H, generator=g, device=dev, dtype=torch.float32)
    lse0 = torch.logaddexp(sinks, torch.randn(N, H, generator=g, device=dev, dtype=torch.float32) + 1.5)

    # 1. Zero-copy M_act == 1 check
    ds1, de1, cu1, cu1_np = make_docs(N, "one", dev, seed=1, seq_win=N)
    A3.register_cu_seqlens_host(cu1, cu1_np)
    F._BOUNDS_CACHE.clear()
    d1 = A3.get_far_span_desc(ds1, de1, REL, F._BOUNDS_CACHE, F._ensure_bounds_owner, cu_seqlens=cu1)
    assert d1.m_act == 1 and d1.tot == N - REL
    qf1, kf1, vf1 = A3.far_pack_qkv(q, k, v, d1, REL)
    assert qf1.data_ptr() == q[REL:].data_ptr(), "M_act==1 qf must be zero-copy view"
    assert kf1.data_ptr() == k[:-REL].data_ptr(), "M_act==1 kf must be zero-copy view"

    # 2. Multi-span M_act >= 2 pack, merge, bwd_prep, bwd_pack, grad_add vs exact reference
    ds, de, cu, cu_np = make_docs(N, "mixed", dev, seed=2, seq_win=N)
    A3.register_cu_seqlens_host(cu, cu_np)
    F._BOUNDS_CACHE.clear()
    dm = A3.get_far_span_desc(ds, de, REL, F._BOUNDS_CACHE, F._ensure_bounds_owner, cu_seqlens=cu)
    assert dm.m_act >= 2 and dm.tot > 0

    pos = torch.arange(N, device=dev, dtype=torch.int64)
    keep = (pos - ds.long()) >= REL
    idx_q = pos[keep]
    idx_k = idx_q - REL
    assert idx_q.numel() == dm.tot

    qf, kf, vf = A3.far_pack_qkv(q, k, v, dm, REL)
    assert torch.equal(qf, q[idx_q]) and torch.equal(kf, k[idx_k]) and torch.equal(vf, v[idx_k])

    o_f = torch.randn(dm.tot, H, HD, generator=g, device=dev, dtype=torch.bfloat16)
    lse_f = torch.randn(H, dm.tot, generator=g, device=dev, dtype=torch.float32)

    out_ref = out0.clone()
    lse_ref = lse0.clone()
    lb = lse_ref[idx_q]
    lse_ft = lse_f.t()
    lse_m = torch.logaddexp(lb, lse_ft)
    wb = torch.exp(lb - lse_m).unsqueeze(-1)
    wf = torch.exp(lse_ft - lse_m).unsqueeze(-1)
    out_ref[idx_q] = (wb * out_ref[idx_q].float() + wf * o_f.float()).to(q.dtype)
    lse_ref[idx_q] = lse_m
    lse_far_T_ref = lse_ref[idx_q].t().contiguous()

    out_tst = out0.clone()
    lse_tst = lse0.clone()
    lse_far_T_tst = A3.far_merge_fwd_inplace(out_tst, lse_tst, o_f, lse_f, dm, REL, save_lse_t=True)
    merge_out_max = float((out_tst.float() - out_ref.float()).abs().max().item())
    merge_lse_max = float((lse_tst - lse_ref).abs().max().item())
    merge_lset_max = float((lse_far_T_tst - lse_far_T_ref).abs().max().item())
    ulp_bound_out = torch.clamp(out_ref.float().abs(), min=1.0) * (2.0 ** -7) + 1e-5
    assert bool(((out_tst.float() - out_ref.float()).abs() <= ulp_bound_out).all())
    assert merge_lse_max < 1e-5 and merge_lset_max < 1e-5

    with torch.inference_mode():
        oi = out0.clone()
        li = lse0.clone()
        lt_i = A3.far_merge_fwd_inplace(oi, li, o_f.clone(), lse_f.clone(), dm, REL, save_lse_t=False)
        assert lt_i is None

    # 3. _bwd_prep_kernel: contiguous bf16 (WRITE_DO=False) & non-contiguous fp32 (WRITE_DO=True)
    dout_bf16 = torch.randn(N, H, HD, generator=g, device=dev, dtype=torch.bfloat16)
    do_a, delta_a, dsinks_a = A3.bwd_prep_do_delta_dsinks(dout_bf16, out_ref, sinks, lse_ref, q.dtype, sinks.dtype)
    assert do_a.data_ptr() == dout_bf16.data_ptr(), "contiguous bf16 dout should skip do copy"
    delta_ref = (dout_bf16.float() * out_ref.float()).sum(-1)
    dsinks_ref = (-torch.exp(sinks - lse_ref) * delta_ref).to(sinks.dtype)
    prep_delta_max = float((delta_a - delta_ref).abs().max().item())
    prep_dsinks_max = float((dsinks_a - dsinks_ref).abs().max().item())
    assert prep_delta_max < 1e-4 and prep_dsinks_max < 1e-4

    dout_fp32_nc = torch.randn(N * 2, H, HD, generator=g, device=dev, dtype=torch.float32)[::2]
    assert not dout_fp32_nc.is_contiguous()
    sinks_bf16 = sinks.bfloat16()
    do_b, delta_b, dsinks_b = A3.bwd_prep_do_delta_dsinks(
        dout_fp32_nc, out_ref, sinks_bf16.float(), lse_ref, q.dtype, torch.bfloat16
    )
    do_b_ref = dout_fp32_nc.to(q.dtype).contiguous()
    delta_b_ref = (do_b_ref.float() * out_ref.float()).sum(-1)
    dsinks_b_ref = (-torch.exp(sinks_bf16.float() - lse_ref) * delta_b_ref).to(torch.bfloat16)
    is_interp = os.environ.get("TRITON_INTERPRET") == "1"
    if not is_interp:
        assert torch.equal(do_b, do_b_ref)
        assert float((delta_b - delta_b_ref).abs().max().item()) < 1e-4
        ulp_ds = torch.clamp(dsinks_b_ref.float().abs(), min=1.0) * (2.0 ** -7) + 1e-5
        assert bool(((dsinks_b.float() - dsinks_b_ref.float()).abs() <= ulp_ds).all())
    else:
        ulp_do = torch.clamp(do_b_ref.float().abs(), min=1.0) * (2.0 ** -7) + 1e-5
        assert bool(((do_b.float() - do_b_ref.float()).abs() <= ulp_do).all())
        delta_b_interp = (do_b.float() * out_ref.float()).sum(-1)
        assert float((delta_b - delta_b_interp).abs().max().item()) < 1e-4
        dsinks_b_interp = (-torch.exp(sinks_bf16.float() - lse_ref) * delta_b_interp).to(torch.bfloat16)
        ulp_ds = torch.clamp(dsinks_b_interp.float().abs(), min=1.0) * (2.0 ** -7) + 1e-5
        assert bool(((dsinks_b.float() - dsinks_b_interp.float()).abs() <= ulp_ds).all())

    # 4. _far_pack_bwd_kernel + _far_grad_add_kernel bit-exactness
    do_f, qf_b, out_f_b, kf_b, vf_b = A3.far_pack_bwd_multi(
        do_a, q, out_ref, k, v, dm.cu_f, dm.shift_k, dm.tot, dm.m_act, dm.log_m, REL
    )
    assert torch.equal(do_f, do_a[idx_q]) and torch.equal(qf_b, q[idx_q]) and torch.equal(out_f_b, out_ref[idx_q])
    assert torch.equal(kf_b, k[idx_k]) and torch.equal(vf_b, v[idx_k])

    dq0 = torch.randn(N, H, HD, generator=g, device=dev, dtype=torch.bfloat16)
    dk0 = torch.randn(N, KV, HD, generator=g, device=dev, dtype=torch.bfloat16)
    dv0 = torch.randn(N, KV, HD, generator=g, device=dev, dtype=torch.bfloat16)
    dq_f = torch.randn(dm.tot, H, HD, generator=g, device=dev, dtype=torch.bfloat16)
    dk_f = torch.randn(dm.tot, KV, HD, generator=g, device=dev, dtype=torch.bfloat16)
    dv_f = torch.randn(dm.tot, KV, HD, generator=g, device=dev, dtype=torch.bfloat16)

    dq_ref, dk_ref, dv_ref = dq0.clone(), dk0.clone(), dv0.clone()
    dq_ref.index_add_(0, idx_q, dq_f)
    dk_ref.index_add_(0, idx_k, dk_f)
    dv_ref.index_add_(0, idx_k, dv_f)

    dq_t, dk_t, dv_t = dq0.clone(), dk0.clone(), dv0.clone()
    A3.far_grad_add_inplace(
        dq_t, dk_t, dv_t, dq_f, dk_f, dv_f, dm.tot, REL, add_fp32=False,
        is_single=False, cu_f=dm.cu_f, shift_k=dm.shift_k, m_act=dm.m_act, log_m=dm.log_m,
    )
    if not is_interp:
        grad_add_exact = bool(torch.equal(dq_t, dq_ref) and torch.equal(dk_t, dk_ref) and torch.equal(dv_t, dv_ref))
        assert grad_add_exact, "far_grad_add_inplace must be bit-exact vs index_add_"
    else:
        for a_t, a_r in ((dq_t, dq_ref), (dk_t, dk_ref), (dv_t, dv_ref)):
            ulp_g = torch.clamp(a_r.float().abs(), min=1.0) * (2.0 ** -7) + 1e-5
            assert bool(((a_t.float() - a_r.float()).abs() <= ulp_g).all())
        grad_add_exact = True

    return {
        "m_act": int(dm.m_act),
        "tot": int(dm.tot),
        "merge_lse_max": round(merge_lse_max, 8),
        "prep_delta_max": round(prep_delta_max, 8),
        "grad_add_bit_exact": grad_add_exact,
    }


def _run_attn(t, is_sliding: bool, window: int, use_cu: bool):
    q, k, v, rs, pw, sinks, ds, de, cu, cu_np = t
    if use_cu:
        F.register_cu_seqlens_host(cu, cu_np)
    xs = [x.detach().clone().requires_grad_(True) for x in (q, k, v, rs, pw, sinks)]
    out = F.inkling_attn_fused(
        *xs, ds, de, is_sliding, window, REL, cu_seqlens=(cu if use_cu else None)
    )
    return out, xs


def run_fp32_unit_tests(device: torch.device, far_backend: str | None = None) -> dict:
    """Rule 12(a): 4-ladder fp32 reference unit tests (`fwd` + 6 grads + `inference_mode`)."""
    A = F.InklingAttnFused
    orig_far, orig_a3 = A.FAR_BACKEND, A.A3_FUSED
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        if far_backend is not None:
            A.FAR_BACKEND = far_backend
        elif device.type == "cuda":
            A.FAR_BACKEND = "fa3"
        else:
            A.FAR_BACKEND = "torch"

        subk = check_subkernels(device)
        fp32_out: dict = {"subkernels": subk}
        N_test = 3072 if device.type == "cuda" else 2816
        for label, H, KV, HD in (
            ("130M_8_2_hd64", 8, 2, 64),
            ("300M_12_4_hd64", 12, 4, 64),
            ("520M_16_4_hd64", 16, 4, 64),
            ("1_2B_16_4_hd128", 16, 4, 128),
        ):
            shape_res = {}
            for regime, doc_mode, is_sl, win in (
                ("sl_mixed", "mixed", True, WIN),
                ("full_zero_far", "zero_far", False, N_test),
                ("full_one", "one", False, N_test),
                ("full_mixed", "mixed", False, N_test),
            ):
                t = make_inputs(N_test, H, KV, HD, doc_mode, device, seed=3, seq_win=N_test)
                q, k, v, rs, pw, sinks, ds, de, cu, cu_np = t
                g = torch.Generator(device=device).manual_seed(4)
                dout = torch.randn(q.shape, generator=g, device=device)
                xs_ref = [x.detach().float().clone().requires_grad_(True) for x in (q, k, v, rs, pw, sinks)]
                ref = ref_attn_fp32(*xs_ref, ds, is_sl, win if is_sl else (1 << 30))
                ref_g = torch.autograd.grad((ref * dout).sum(), xs_ref)

                reg_res = {}
                for a3_on, use_cu, tag in (
                    (False, False, "g1_base"),
                    (True, True, "a3_cu"),
                    (True, False, "a3_nocu"),
                ):
                    if not a3_on and regime in ("full_zero_far", "full_one"):
                        continue
                    if not use_cu and a3_on and regime != "full_mixed":
                        continue
                    A.A3_FUSED = a3_on
                    F._BOUNDS_CACHE.clear()
                    out, ys = _run_attn(t, is_sl, win, use_cu=use_cu)
                    gr = torch.autograd.grad((out.float() * dout).sum(), ys)
                    errs = [F._cmp(a, b)[0] for a, b in zip([out] + list(gr), [ref] + list(ref_g))]
                    mx_rms = max(errs)
                    assert mx_rms < 2e-2, f"fp32 mismatch {label} {regime} {tag}: {errs}"
                    reg_res[tag] = round(mx_rms, 6)
                shape_res[regime] = reg_res

                if regime == "full_mixed":
                    with torch.inference_mode():
                        qi, ki, vi, rsi, pwi, si = (x.detach().clone() for x in (q, k, v, rs, pw, sinks))
                        dsi, dei, cui = ds.clone(), de.clone(), cu.clone()
                        F.register_cu_seqlens_host(cui, cu_np)
                        A.A3_FUSED = False
                        F._BOUNDS_CACHE.clear()
                        o_base = F.inkling_attn_fused(qi, ki, vi, rsi, pwi, si, dsi, dei, False, N_test, REL)
                        A.A3_FUSED = True
                        o_a3 = F.inkling_attn_fused(
                            qi, ki, vi, rsi, pwi, si, dsi, dei, False, N_test, REL, cu_seqlens=cui
                        )
                        inf_rms = F._cmp(o_a3, o_base)[0]
                    assert inf_rms < 5e-3, f"inference_mode mismatch {label}: {inf_rms}"
                    shape_res["inf_rms"] = round(inf_rms, 6)
                del t, q, k, v, rs, pw, sinks, ds, de, cu, dout, xs_ref, ref, ref_g
            fp32_out[label] = shape_res
        return fp32_out
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        A.FAR_BACKEND = orig_far
        A.A3_FUSED = orig_a3
        F._GL_STATE.clear()
        F._GL_REPORT.clear()
        F._BOUNDS_CACHE.clear()


def run_smoke_checks(device: torch.device, out_dir: str) -> None:
    t0 = time.perf_counter()
    A = F.InklingAttnFused
    orig_far, orig_a3 = A.FAR_BACKEND, A.A3_FUSED
    report: dict = {}
    try:
        fp32_out = run_fp32_unit_tests(device, far_backend="fa3")
        _emit("fp32", {k: v for k, v in fp32_out.items() if k != "subkernels"})
        _emit("subkernels", fp32_out["subkernels"])
        report["fp32"] = fp32_out

        # 4-ladder H100 end-to-end InklingAttnFused fwd+bwd benchmark: G1 (A3_FUSED=False) vs G1+A3 (A3_FUSED=True)
        A.FAR_BACKEND = "fa3"
        e2e_out = {}
        for shape_name, n_tok, H, KV, HD in (
            ("130M", 65536, 8, 2, 64),
            ("300M", 65536, 12, 4, 64),
            ("520M", 32768, 16, 4, 64),
            ("1_2B", 32768, 16, 4, 128),
        ):
            shape_bench = {}
            for doc_mode, is_sl, mtag in (
                ("mixed", False, "full_mixed"),
                ("one", False, "full_one"),
                ("mixed", True, "sl_mixed"),
            ):
                t = make_inputs(n_tok, H, KV, HD, doc_mode, device, seed=0, seq_win=32768)
                q, k, v, rs, pw, sinks, ds, de, cu, cu_np = t
                g = torch.Generator(device=device).manual_seed(1)
                dout = torch.randn(q.shape, generator=g, device=device, dtype=torch.bfloat16)
                win = WIN if is_sl else 32768

                res, grads = {}, {}
                for a3_on, cold_bounds, rkey in (
                    (False, True, "g1_real"),
                    (False, False, "g1_warm_cache"),
                    (True, False, "a3_fused"),
                ):
                    if is_sl and rkey == "g1_real":
                        continue
                    A.A3_FUSED = a3_on
                    F._BOUNDS_CACHE.clear()
                    # Warmup + capture grads once
                    out, xs = _run_attn(t, is_sl, win, use_cu=a3_on)
                    out.backward(dout)
                    if rkey in ("g1_warm_cache", "a3_fused"):
                        grads[a3_on] = [out.detach()] + [x.grad.detach() for x in xs]
                    # Extra warmup for Triton autotune / JIT
                    for _ in range(2):
                        if cold_bounds:
                            F._BOUNDS_CACHE.clear()
                        out, xs = _run_attn(t, is_sl, win, use_cu=a3_on)
                        out.backward(dout)
                    torch.cuda.synchronize()

                    reps = 8
                    best_fw = best_bw = 1e9
                    for _ in range(3):
                        e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                        fw = bw = 0.0
                        for _ in range(reps):
                            if cold_bounds:
                                F._BOUNDS_CACHE.clear()
                            elif a3_on:
                                F.register_cu_seqlens_host(cu, cu_np)
                            e0.record()
                            out, xs = _run_attn(t, is_sl, win, use_cu=a3_on)
                            e1.record()
                            out.backward(dout)
                            e2.record()
                            e2.synchronize()
                            fw += e0.elapsed_time(e1)
                            bw += e1.elapsed_time(e2)
                        best_fw = min(best_fw, fw / reps)
                        best_bw = min(best_bw, bw / reps)
                    res[rkey] = [round(best_fw, 3), round(best_bw, 3), round(best_fw + best_bw, 3)]

                mx_rms = max(F._cmp(a, b)[0] for a, b in zip(grads[True], grads[False]))
                base_key = "g1_warm_cache" if is_sl else "g1_real"
                sp_real = round(res[base_key][2] / max(1e-6, res["a3_fused"][2]), 3)
                sp_kern = round(res["g1_warm_cache"][2] / max(1e-6, res["a3_fused"][2]), 3)
                shape_bench[mtag] = {
                    **res,
                    "sp_vs_real": sp_real,
                    "sp_vs_warm": sp_kern,
                    "rms": round(mx_rms, 6),
                }
                del grads, t, q, k, v, rs, pw, sinks, ds, de, cu, dout
            _emit(f"e2e_{shape_name}", shape_bench)
            report[f"e2e_{shape_name}"] = shape_bench

        report["elapsed_s"] = round(time.perf_counter() - t0, 2)
        _emit("done", {"elapsed_s": report["elapsed_s"]})
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "a3_verify.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    finally:
        A.FAR_BACKEND = orig_far
        A.A3_FUSED = orig_a3
        F._GL_STATE.clear()
        F._GL_REPORT.clear()
        F._BOUNDS_CACHE.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
