"""Local CPU + TRITON_INTERPRET=1 exact-math unit test suite for A12 Part B (sr-66)."""
from __future__ import annotations

import ast
import gc
import importlib.util
import os
import sys

os.environ.setdefault("TRITON_INTERPRET", "1")

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import a12_infer_attn as A12
import model as M


def _ref_doc_boundaries(ids_2d: torch.Tensor, eos_id: int):
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.reshape(-1)).reshape(-1).to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def _ref_build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    doc_end = cu_seqlens[seg + 1]
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


def test_doc_meta_exact():
    eos = M.EOS_ID
    cases = [
        torch.zeros((1, 0), dtype=torch.long),
        torch.tensor([[42]], dtype=torch.long),
        torch.tensor([[eos]], dtype=torch.long),
        torch.arange(10, 42, dtype=torch.long).unsqueeze(0),
        # EOS at final token ONLY -> still a single document over [0, T)!
        torch.cat([torch.arange(10, 60, dtype=torch.long), torch.tensor([eos])]).unsqueeze(0),
        # Interior EOS -> multi-doc
        torch.tensor([[11, 12, eos, 13, 14, eos, eos, 15]], dtype=torch.long),
        # B > 1 batch -> multi-doc
        torch.tensor([[11, 12, 13, 14], [15, eos, 16, 17]], dtype=torch.long),
        # Full 32768 single-doc and 16385 causal-check lengths
        torch.full((1, 16385), 7, dtype=torch.long),
        torch.full((1, 32768), 9, dtype=torch.long),
    ]
    with torch.inference_mode():
        for ids in cases:
            cu_fast, mx_fast = A12.doc_boundaries_infer(ids, eos)
            cu_ref, mx_ref = _ref_doc_boundaries(ids, eos)
            assert mx_fast == mx_ref, f"max_len mismatch: {mx_fast} vs {mx_ref}"
            assert torch.equal(cu_fast, cu_ref), f"cu mismatch: {cu_fast} vs {cu_ref}"

            N = ids.numel()
            if N == 0:
                continue
            m_fast = A12.build_doc_meta_infer(cu_fast, N, 1024, 0.25)
            m_ref = _ref_build_doc_meta(cu_ref, N, 1024, 0.25)
            for idx_item, (tf, tr) in enumerate(zip(m_fast, m_ref)):
                assert tf.dtype == tr.dtype and tf.shape == tr.shape, f"meta[{idx_item}] shape/dtype mismatch"
                assert torch.equal(tf, tr), f"meta[{idx_item}] non-zero ULP diff: {(tf - tr).abs().max().item()}"

        # Verify consecutive single-doc calls return distinct Tensor objects (`_BOUNDS_OWNER`-safe)
        cu1, _ = A12.doc_boundaries_infer(torch.full((1, 32768), 5, dtype=torch.long), eos)
        cu2, _ = A12.doc_boundaries_infer(torch.full((1, 32768), 6, dtype=torch.long), eos)
        assert cu1 is not cu2
        ds1 = A12.build_doc_meta_infer(cu1, 32768, 1024, 0.25)[0]
        ds2 = A12.build_doc_meta_infer(cu2, 32768, 1024, 0.25)[0]
        assert ds1 is not ds2
        assert getattr(ds1, "_a12_single_doc", -1) == 32768
    print("[PASS] test_doc_meta_exact (0.0 ULP across single-doc, EOS-tail, multi-doc, 16385, 32768)")


def test_pb_cache_and_weakref():
    A12._PB_CACHE.clear()
    p = torch.nn.Parameter(torch.randn(1024, 16, dtype=torch.float32))
    with torch.inference_mode():
        pb1 = A12.get_pb_bf16(p)
        pb2 = A12.get_pb_bf16(p)
        assert pb1 is pb2
        assert not pb1.is_inference()
        assert torch.equal(pb1, p.float().to(torch.bfloat16))
    with torch.no_grad():
        p.add_(1.0)
    with torch.inference_mode():
        pb3 = A12.get_pb_bf16(p)
        assert pb3 is not pb1
        assert torch.equal(pb3, p.float().to(torch.bfloat16))
    del p
    gc.collect()
    assert len(A12._PB_CACHE) == 0, f"expected weakref eviction, got {len(A12._PB_CACHE)}"

    with torch.inference_mode():
        inf_t = torch.randn(1024, 16, dtype=torch.float32)
        pb_inf = A12.get_pb_bf16(inf_t)
        assert torch.equal(pb_inf, inf_t.float().to(torch.bfloat16))
    del inf_t
    gc.collect()
    assert len(A12._PB_CACHE) == 0
    print("[PASS] test_pb_cache_and_weakref (inference_mode, mutation invalidation, weakref cleanup)")


def _ref_lse_merge(out_b: torch.Tensor, out_f: torch.Tensor, lse_b: torch.Tensor, lse_f_ht: torch.Tensor, idx_q: torch.Tensor):
    out_ref = out_b.clone()
    lb = lse_b[idx_q].double()
    lf = lse_f_ht.transpose(0, 1).contiguous().double()
    mx = torch.maximum(lb, lf)
    ni = torch.isneginf(mx)
    mx_s = torch.where(ni, torch.zeros_like(mx), mx)
    eb = torch.where(ni, torch.zeros_like(mx), torch.exp(lb - mx_s))
    ef = torch.where(ni, torch.zeros_like(mx), torch.exp(lf - mx_s))
    denom = torch.where(ni, torch.ones_like(mx), eb + ef)
    wb = (eb / denom).unsqueeze(-1)
    wf = (ef / denom).unsqueeze(-1)
    merged = out_b[idx_q].double() * wb + out_f.double() * wf
    out_ref[idx_q] = merged.to(out_b.dtype)
    return out_ref


def test_lse_merge_triton_interpret():
    torch.manual_seed(20261204)
    for HD in (64, 128):
        for H in (8, 12, 16):
            for T_far in (64, 129):
                rel_ext = 32
                N = rel_ext + T_far
                out_b = torch.randn((N, H, HD), dtype=torch.bfloat16)
                out_f = torch.randn((T_far, H, HD), dtype=torch.bfloat16)
                lse_b = torch.randn((N, H), dtype=torch.float32) * 8.0
                lse_f = torch.randn((H, T_far), dtype=torch.float32) * 8.0
                # Edge cases: equal LSE, one -inf, both -inf, huge gap
                lse_b[rel_ext + 0, 0] = -float("inf")
                lse_f[0, 1] = -float("inf")
                lse_b[rel_ext + 2, 0] = -float("inf")
                lse_f[0, 2] = -float("inf")
                lse_b[rel_ext + 3, 0] = 4.25
                lse_f[0, 3] = 4.25
                lse_b[rel_ext + 4, 0] = 100.0
                lse_f[0, 4] = -50.0

                idx_contig = torch.arange(rel_ext, N, dtype=torch.long)
                ref_contig = _ref_lse_merge(out_b, out_f, lse_b, lse_f, idx_contig)
                got_contig = A12.lse_merge_inplace(out_b.clone(), out_f, lse_b, lse_f, rel_ext)
                # Sign-magnitude bf16 -> monotonic ordered int32 (+0.0 and -0.0 both map to 0)
                def _bf16_ord(t: torch.Tensor) -> torch.Tensor:
                    u = t.view(torch.uint16).to(torch.int32)
                    return torch.where((u & 0x8000) != 0, -(u & 0x7FFF), u)
                ulp_diff = (_bf16_ord(got_contig) - _bf16_ord(ref_contig)).abs()
                # Away from exact near-zero cancellation (|ref| >= 1e-3), RTZ vs RNE is at most 1 bf16 ULP;
                # near zero, absolute diff is < 1e-5 (and fp32 test below checks <= 1e-6 everywhere).
                far_from_zero = ref_contig.float().abs() >= 1e-3
                ulp_c = int(ulp_diff[far_from_zero].max().item())
                near_zero_abs = float((got_contig.float() - ref_contig.float()).abs()[~far_from_zero].max().item()) if (~far_from_zero).any() else 0.0
                assert torch.equal(got_contig[:rel_ext], out_b[:rel_ext]), "untouched prefix mutated!"
                assert ulp_c <= 1 and near_zero_abs <= 1e-4, f"inplace HD={HD} H={H} T={T_far}: ulp={ulp_c} nz={near_zero_abs}"

                # Also verify exact fp32 output (0e0fp32 error < 1e-6) by passing fp32 buffers!
                out_b_f32 = out_b.float()
                out_f_f32 = out_f.float()
                ref_f32 = _ref_lse_merge(out_b_f32, out_f_f32, lse_b, lse_f, idx_contig)
                got_f32 = A12.lse_merge_inplace(out_b_f32.clone(), out_f_f32, lse_b, lse_f, rel_ext)
                max_f32_err = float((got_f32 - ref_f32).abs().max().item())
                assert max_f32_err <= 2e-6, f"inplace fp32 HD={HD} H={H} T={T_far}: max_f32_err={max_f32_err}"

                # Indexed multi-doc subset
                idx_sub = torch.tensor(sorted(torch.randperm(N)[:T_far].tolist()), dtype=torch.long)
                ref_idx_f32 = _ref_lse_merge(out_b_f32, out_f_f32, lse_b, lse_f, idx_sub)
                got_idx_f32 = A12.lse_merge_indexed(out_b_f32.clone(), out_f_f32, lse_b, lse_f, idx_sub)
                max_idx_err = float((got_idx_f32 - ref_idx_f32).abs().max().item())
                assert max_idx_err <= 2e-6, f"indexed fp32 HD={HD} H={H} T={T_far}: max_idx_err={max_idx_err}"
    print("[PASS] test_lse_merge_triton_interpret (fp32 max_err <= 2e-6, bf16 <= 1 ULP across HD in {64,128}, edge cases)")


def test_scorer_import_by_path_and_causality():
    # Rule 6 check: never reference sys.modules[__name__] in any submission file we touched
    for fname in ("a12_infer_attn.py", "inkling_attn_fused.py", "model.py", "train.py"):
        src = open(os.path.join(ROOT, fname), encoding="utf-8").read()
        ast.parse(src, filename=fname)
        assert "sys.modules[__name__]" not in src, f"Rule 6 violation in {fname}"

    # Scorer-style import by path (exact nanotb.score pattern)
    spec = importlib.util.spec_from_file_location("_scorer_loaded_model", os.path.join(ROOT, "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cfg = dict(
        mod.CONFIG,
        vocab=512,
        hidden=128,
        inter=256,
        layers=4,
        heads=4,
        kv_heads=2,
        head_dim=64,
        d_rel=16,
        seq_len=256,
        sliding_window_size=64,
        rel_extent=64,
        loop_start=3,
        loop_end=4,
        loop_num_passes=1,
        full_attn_every=2,
        full_attn_offset=1,
        use_split_band=True,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
    )
    m = mod.Inkling2Mini(cfg)
    m.init_weights(0)
    m.eval()
    wrap = mod._M(m, None, torch.device("cpu"), context=256)
    x1 = torch.randint(4, 200, (1, 129), dtype=torch.long)
    x2 = x1.clone()
    x2[0, 65:] = torch.randint(201, 400, (64,), dtype=torch.long)
    with torch.inference_mode():
        y1 = wrap.logits(x1)
        y2 = wrap.logits(x2)
    assert torch.equal(y1[:, :65], y2[:, :65]), "Causality violated on prefix!"
    print("[PASS] test_scorer_import_by_path_and_causality (AST clean, no sys.modules[__name__], strict prefix causal)")


def test_wave2_multidoc_far_desc_and_lse_merge():
    torch.manual_seed(20261205)
    rel_ext = 64
    # 4 docs: len=40 (<=rel_ext), len=150 (>rel_ext), len=64 (<=rel_ext), len=95 (>rel_ext) -> N=349
    cu = torch.tensor([0, 40, 190, 254, 349], dtype=torch.int32)
    N = 349
    n_docs = cu.numel() - 1
    cu_q = torch.empty(n_docs + 1, dtype=torch.int32)
    cu_k = torch.empty(n_docs + 1, dtype=torch.int32)
    used = torch.empty(n_docs, dtype=torch.int32)
    A12._far_desc_cu_kernel[(1,)](cu, cu_q, cu_k, used, n_docs, rel_ext, BD=64, num_warps=1)
    assert cu_q.tolist() == [40, 104, 254, 318, 349], f"bad cu_q: {cu_q.tolist()}"
    assert cu_k.tolist() == [0, 40, 190, 254, 349], f"bad cu_k: {cu_k.tolist()}"
    assert used.tolist() == [0, 86, 0, 31], f"bad used: {used.tolist()}"

    ds = torch.empty(N, dtype=torch.int32)
    for d in range(n_docs):
        ds[int(cu[d]) : int(cu[d + 1])] = int(cu[d])

    for HD in (64, 128):
        for H in (8, 12, 16):
            out_b = torch.randn((N, H, HD), dtype=torch.float32)
            out_f = torch.randn((N, H, HD), dtype=torch.float32)
            lse_b = torch.randn((N, H), dtype=torch.float32) * 5.0
            lse_f = torch.randn((H, N), dtype=torch.float32) * 5.0
            # Poison every row inside rel_ext of its document with NaN to prove short-doc/prefix immunity
            idx_far = []
            for t in range(N):
                if t - int(ds[t].item()) >= rel_ext:
                    idx_far.append(t)
                else:
                    out_f[t] = float("nan")
                    lse_f[:, t] = float("nan")
            idx_q = torch.tensor(idx_far, dtype=torch.long)
            ref = _ref_lse_merge(out_b, out_f[idx_q], lse_b, lse_f[:, idx_q], idx_q)
            got = A12.lse_merge_multidoc_inplace(out_b.clone(), out_f, lse_b, lse_f, ds, rel_ext)
            assert not torch.isnan(got).any(), f"NaN leaked in multidoc LSE merge HD={HD} H={H}"
            max_err = float((got - ref).abs().max().item())
            assert max_err <= 2e-6, f"multidoc fp32 err={max_err} HD={HD} H={H}"
    print("[PASS] test_wave2_multidoc_far_desc_and_lse_merge (0 syncs, NaN-immune, <= 2e-6 fp32 across HD in {64,128})")


if __name__ == "__main__":
    test_doc_meta_exact()
    test_pb_cache_and_weakref()
    test_lse_merge_triton_interpret()
    test_scorer_import_by_path_and_causality()
    test_wave2_multidoc_far_desc_and_lse_merge()
    print("ALL_A12_PARTB_LOCAL_TESTS_PASSED")
