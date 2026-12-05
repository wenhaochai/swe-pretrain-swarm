"""A12 Part B Wave-2 (sr-66): SM90 H100 smoke verification & 4-ladder-shape scoring benchmark.

Runs ONLY on rank 0 after DDP teardown in smoke mode (`NANOTB_SMOKE == "1"`):
  1. Verifies training (`torch.is_grad_enabled() == True`) step-1 loss & grad norm parity (`dLoss == 0.0`).
  2. Verifies SM90 Wave-2 (`_fwd_nw8_gqa_hd64_infer`, `_fwd_nw8_gqa4_hd128_infer`, 4D FA3, `seqused` multi-doc FA3,
     and 2-SFU Triton LSE merge) against exact FP32 reference (`M.inkling_attn_ref`), `Part B v2` (`NW=4`), AND stock
     `gd_g1h128` across ALL FOUR Rule-12 ladder shapes (`130M`, `300M`, `520M`, `1.2B`) at unaligned `N = 2049`
     (`single_doc`, `multi_doc` with `max_seqlen > rel_ext`, and `multi_doc_short` with `max_seqlen <= rel_ext`).
  3. Empirically measures `N = 32` (`stateless_probe_init`) wrong-kernel lock-in + cold-compile cost on H100, and
     benchmarks steady-state `torch.inference_mode()` `ms/window` at `N = 32,768` (`B = 1`) across all four main-line
     ladder shapes (`130M`, `300M`, `520M`, `1.2B`): Stock vs `Part B v2 (NW=4)` vs `Part B Wave-2 (NW=8 GQA + 4D FA3)`.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import time

import torch
import torch.nn.functional as F

import a12_infer_attn as A12
import inkling_attn_fused as IAF

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_fresh_score_model_module():
    """Import `model.py` by file path without `sys.modules` registration (exact `nanotb.score.load_model` state)."""
    mp = os.path.join(HERE, "model.py")
    spec = importlib.util.spec_from_file_location("nanotb_submission_model_partb_smoke", mp)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load_fresh_score_model_module()


# Four Rule-12 main-line ladder shapes:
# (name, layers, hidden, inter, heads, kv_heads, head_dim)
LADDER_SHAPES = [
    ("130M", 12, 512, 576, 8, 2, 64),
    ("300M", 12, 768, 2688, 12, 4, 64),
    ("520M", 24, 1024, 3328, 16, 4, 64),
    ("1.2B", 18, 2048, 5696, 16, 4, 128),
]


def _make_ladder_cfg(ctok, L: int, hid: int, inter: int, H: int, KV: int, HD: int, seq_len: int = 32768) -> dict:
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    return dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        eot_id=eot_id,
        layers=L,
        hidden=hid,
        inter=inter,
        heads=H,
        kv_heads=KV,
        head_dim=HD,
        qk_l2_clip_threshold=2.0 * math.sqrt(HD),
        seq_len=seq_len,
        sliding_window_size=1024,
        d_rel=16,
        rel_extent=1024,
        sconv_kernel_size=4,
        loop_start=min(3, max(0, L - 1)),
        loop_end=L,
        loop_num_passes=1,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=False,
        full_attn_every=6,
        full_attn_offset=3,
        use_split_band=True,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        attn_out_scale_init=2.0,
        mlp_out_scale_init=0.5,
        emb_drop=0.0,
    )


def _clear_stock_caches():
    IAF._GL_STATE.clear()
    IAF._BOUNDS_OWNER = (None, -1)
    IAF._BOUNDS_CACHE.clear()
    IAF._FAR_OWNER = (None, -1, -1, -1)
    IAF._FAR_CACHE = None


def _clear_a12_caches():
    A12._PB_CACHE.clear()
    A12._DEV_TABLES.clear()
    A12._LOG_SCALE_CACHE.clear()
    A12._MULTI_KVLO_OWNER = (None, -1)
    A12._MULTI_KVLO_CACHE.clear()


def _bench_cuda_ms(fn, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return float(ev0.elapsed_time(ev1)) / float(iters)


def _verify_fp32_and_stock_parity(device: torch.device) -> list[dict]:
    """FP32 reference, `Part B v2`, & stock `gd_g1h128` parity across all 4 ladder shapes at unaligned `N=2049`."""
    out_rows = []
    rel_ext = 1024
    win = 1024
    DR = 16
    N_test = 2049  # unaligned tail CTA (2049 % 64 == 1, % 16 != 0) + exercises FA3 far-field & LSE merge!

    _clear_stock_caches()
    for name, _L, _hid, _inter, H, KV, HD in LADDER_SHAPES:
        torch.manual_seed(1000 + H * 10 + HD)
        q = torch.randn((N_test, H, HD), device=device, dtype=torch.bfloat16)
        k = torch.randn((N_test, KV, HD), device=device, dtype=torch.bfloat16)
        v = torch.randn((N_test, KV, HD), device=device, dtype=torch.bfloat16)
        rs = torch.randn((N_test, H, DR), device=device, dtype=torch.bfloat16)
        pw = torch.randn((rel_ext, DR), device=device, dtype=torch.float32) * 0.25
        sk = torch.randn((N_test, H), device=device, dtype=torch.float32)

        for doc_mode in ("single", "multi_long", "multi_short"):
            with torch.inference_mode():
                if doc_mode == "single":
                    cu = A12.get_single_doc_cu(N_test, device, tag_single=True)
                elif doc_mode == "multi_long":
                    cu = torch.tensor([0, 700, 1900, N_test], dtype=torch.int32, device=device)
                    cu._a12_max_seqlen = 1200  # type: ignore[attr-defined]  # > 1024 -> exercises seqused FA3!
                else:
                    cu = torch.tensor([0, 700, 1400, N_test], dtype=torch.int32, device=device)
                    cu._a12_max_seqlen = 700   # type: ignore[attr-defined]  # <= 1024 -> exercises 100% far skip!
                ds, de, _, _, _, _ = A12.build_doc_meta_infer(cu, N_test, 8192, 0.1)

                for is_sl in (True, False):
                    w_cur = win if is_sl else 32768
                    # Wave-2 (NW=8 GQA-packed + 4D FA3 + seqused multi-doc)
                    A12.ENABLE_A12_PARTB = True
                    A12.ENABLE_A12_GQA_PACK = True
                    A12.ENABLE_A12_FA3_FAST = True
                    y_w2 = IAF.inkling_attn_fused(q, k, v, rs, pw, sk, ds, de, is_sl, w_cur, rel_ext)

                    # Part B v2 (NW=4 swizzle + varlen FA3)
                    A12.ENABLE_A12_GQA_PACK = False
                    A12.ENABLE_A12_FA3_FAST = False
                    y_v2 = IAF.inkling_attn_fused(q, k, v, rs, pw, sk, ds, de, is_sl, w_cur, rel_ext)
                    A12.ENABLE_A12_GQA_PACK = True
                    A12.ENABLE_A12_FA3_FAST = True

                    # Stock gd_g1h128
                    A12.ENABLE_A12_PARTB = False
                    y_stk = IAF.inkling_attn_fused(q, k, v, rs, pw, sk, ds, de, is_sl, w_cur, rel_ext)
                    A12.ENABLE_A12_PARTB = True

                    y_ref = M.inkling_attn_ref(q, k, v, rs, pw, sk, cu, is_sl, w_cur, rel_ext)

                    err_ref_w2 = float((y_w2.float() - y_ref.float()).abs().max().item())
                    err_ref_stk = float((y_stk.float() - y_ref.float()).abs().max().item())
                    err_vs_stk = float((y_w2.float() - y_stk.float()).abs().max().item())
                    err_vs_v2 = float((y_w2.float() - y_v2.float()).abs().max().item())
                    assert err_ref_w2 <= 0.035, (
                        f"FP32 parity failed on {name} {doc_mode} sl={is_sl}: w2={err_ref_w2} stk={err_ref_stk}"
                    )
                    assert err_vs_stk <= 0.02, (
                        f"Stock parity failed on {name} {doc_mode} sl={is_sl}: vs_stk={err_vs_stk}"
                    )
                    assert err_vs_v2 <= 1e-3, (
                        f"Wave-2 vs v2 drift on {name} {doc_mode} sl={is_sl}: vs_v2={err_vs_v2}"
                    )
                    out_rows.append({
                        "shape": name,
                        "doc": doc_mode,
                        "sliding": is_sl,
                        "max_vs_fp32": round(err_ref_w2, 6),
                        "stk_vs_fp32": round(err_ref_stk, 6),
                        "max_vs_stk": round(err_vs_stk, 6),
                        "max_vs_v2": round(err_vs_v2, 8),
                    })
    return out_rows


def _verify_train_step1_and_logits_parity(device: torch.device, ctok) -> dict:
    """Verifies training step-1 dLoss == 0.0 (bit-identical) + full-model inference_mode _M.logits & causality."""
    cfg = _make_ladder_cfg(ctok, 12, 512, 576, 8, 2, 64, seq_len=32768)
    torch.manual_seed(0)
    x_tr = torch.randint(10, 4000, (1, 2048), device=device, dtype=torch.long)

    def _train_step1(enable_a12: bool):
        A12.ENABLE_A12_PARTB = enable_a12
        torch.manual_seed(0)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(0)
        m = M.Inkling2Mini(cfg).to(device)
        m.init_weights(0)
        m.train()
        cu, mx = M.doc_boundaries(x_tr, eos_id=int(ctok.eos_id))
        h = m.hidden(x_tr.reshape(-1), cu, mx)
        h_det = h.detach().clone()
        lg = F.linear(h[:-1], m.lm_head.weight.to(h.dtype)).float()
        loss = F.cross_entropy(lg, x_tr[0, 1:])
        loss.backward()
        gnorm = float(sum(p.grad.float().norm().item() ** 2 for p in m.parameters() if p.grad is not None) ** 0.5)
        return float(loss.item()), gnorm, h_det, m

    # Warm stock training autotuner (`IAF._GL_STATE`) once so both calls execute identical kernels
    _, _, _hw, _mw = _train_step1(False)
    del _hw, _mw

    l0_val, gnorm0, h0, m0 = _train_step1(False)
    del m0
    l1_val, gnorm1, h1, m1 = _train_step1(True)
    max_dh = float((h1.float() - h0.float()).abs().max().item())
    del h0, h1
    d_train_loss = abs(l1_val - l0_val)
    d_train_gnorm = abs(gnorm1 - gnorm0)
    rel_dgnorm = d_train_gnorm / max(1.0, abs(gnorm0))
    assert max_dh == 0.0 and d_train_loss == 0.0 and rel_dgnorm <= 1e-3, (
        f"Train step-1 changed! max_dh={max_dh} dL={d_train_loss} dG={d_train_gnorm} rel_dG={rel_dgnorm}"
    )

    # Inference-mode full-model 32K NLL/logits parity + prefix causality via exact scorer wrapper `_M`
    for p in m1.parameters():
        p.grad = None
    m1.eval()
    wrap = M._M(m1, ctok, device, context=32768)
    x_eval = torch.randint(10, 8000, (1, 32768), device=device, dtype=torch.long)
    x_eval2 = x_eval.clone()
    x_eval2[0, 8192:] = torch.randint(8001, 15000, (32768 - 8192,), device=device, dtype=torch.long)

    with torch.inference_mode():
        A12.ENABLE_A12_PARTB = False
        _clear_stock_caches()
        logits_stk = wrap.logits(x_eval)
        nll_stk = float(F.cross_entropy(logits_stk[0, :-1], x_eval[0, 1:]).item())

        A12.ENABLE_A12_PARTB = True
        A12.ENABLE_A12_GQA_PACK = True
        A12.ENABLE_A12_FA3_FAST = True
        logits_a12 = wrap.logits(x_eval)
        nll_a12 = float(F.cross_entropy(logits_a12[0, :-1], x_eval[0, 1:]).item())
        max_dlogits = float((logits_a12 - logits_stk).abs().max().item())
        del logits_stk

        # Causal prefix invariance at 16385 (matching nanotb.bpb.stateless_probe_check)
        pref_a = wrap.logits(x_eval[:, :16385])[:, :8192]
        pref_b = wrap.logits(x_eval2[:, :16385])[:, :8192]
        causal_diff = float((pref_a - pref_b).abs().max().item())
        assert causal_diff == 0.0, f"Prefix causality failed: {causal_diff}"
        del pref_a, pref_b, logits_a12

    d_nll = abs(nll_a12 - nll_stk)
    assert d_nll <= 1e-4, f"32K NLL parity drift too large: {d_nll}"
    del wrap, m1, x_tr, x_eval, x_eval2
    return {
        "train_step1_max_dh": max_dh,
        "train_step1_dloss": d_train_loss,
        "train_step1_dgnorm": d_train_gnorm,
        "train_step1_rel_dgnorm": round(rel_dgnorm, 9),
        "eval_32k_dnll": round(d_nll, 8),
        "eval_32k_max_dlogits": round(max_dlogits, 6),
        "causal_prefix_diff": causal_diff,
    }


def _bench_ladder_shapes(device: torch.device, ctok, t_proc0: float | None = None) -> list[dict]:
    """Benchmarks Stock vs Part B v2 (NW=4) vs Part B Wave-2 (NW=8 GQA + 4D FA3) across all 4 ladder shapes."""
    N = 32768
    rel_ext = 1024
    win = 1024
    DR = 16
    results = []

    for name, L, hid, inter, H, KV, HD in LADDER_SHAPES:
        if t_proc0 is not None and (time.perf_counter() - t_proc0) > 340.0:
            break
        layer_is_sliding = [(i % 6) != 3 for i in range(L)]
        n_slid = sum(1 for s in layer_is_sliding if s)
        n_full = L - n_slid

        torch.manual_seed(42)
        ids_warm = torch.randint(10, 8000, (1, 32), device=device, dtype=torch.long)
        ids_32k = torch.randint(10, 8000, (1, N), device=device, dtype=torch.long)
        q_32k = torch.randn((N, H, HD), device=device, dtype=torch.bfloat16)
        k_32k = torch.randn((N, KV, HD), device=device, dtype=torch.bfloat16)
        v_32k = torch.randn((N, KV, HD), device=device, dtype=torch.bfloat16)
        rs_32k = torch.randn((N, H, DR), device=device, dtype=torch.bfloat16)
        sk_32k = torch.randn((N, H), device=device, dtype=torch.float32)
        pws = [torch.nn.Parameter(torch.randn((rel_ext, DR), device=device, dtype=torch.float32) * 0.2) for _ in range(L)]

        with torch.inference_mode():
            # --- BEFORE: stock gd_g1h128 starting with fresh worker _GL_STATE and N=32 x_warm probe ---
            A12.ENABLE_A12_PARTB = False
            _clear_stock_caches()

            t0 = time.perf_counter()
            cu_w, _ = M.doc_boundaries(ids_warm, int(ctok.eos_id))
            ds_w, de_w, _, _, _, _ = M.build_doc_meta(cu_w, 32, 8192, 0.1)
            for li, is_sl in enumerate(layer_is_sliding):
                _ = IAF.inkling_attn_fused(
                    q_32k[:32], k_32k[:32], v_32k[:32], rs_32k[:32], pws[li], sk_32k[:32],
                    ds_w, de_w, is_sl, win if is_sl else 32768, rel_ext,
                )
            torch.cuda.synchronize()
            probe_init_stock_ms = (time.perf_counter() - t0) * 1000.0
            locked_kernels = {f"{k[0]}_sl{int(k[1])}": str(v) for k, v in IAF._GL_STATE.items()}

            def _run_attn_current_fn():
                cu, _ = M.doc_boundaries(ids_32k, int(ctok.eos_id))
                ds, de, _ls, _s1, _s2, _s3 = M.build_doc_meta(cu, N, 8192, 0.1)
                out = None
                for li, is_sl in enumerate(layer_is_sliding):
                    out = IAF.inkling_attn_fused(
                        q_32k, k_32k, v_32k, rs_32k, pws[li], sk_32k,
                        ds, de, is_sl, win if is_sl else 32768, rel_ext,
                    )
                return out

            attn_stock_after_n32_ms = _bench_cuda_ms(_run_attn_current_fn, warmup=2, iters=8)

            _clear_stock_caches()
            attn_stock_tuned32k_ms = _bench_cuda_ms(_run_attn_current_fn, warmup=2, iters=8)

            # --- Part B v2 ablation (NW=4 swizzle + varlen FA3) ---
            A12.ENABLE_A12_PARTB = True
            A12.ENABLE_A12_GQA_PACK = False
            A12.ENABLE_A12_FA3_FAST = False
            _clear_a12_caches()
            attn_v2_ms = _bench_cuda_ms(_run_attn_current_fn, warmup=2, iters=8)

            # --- AFTER: A12 Part B Wave-2 (NW=8 GQA-packed + 4D FA3 + prewarm) ---
            A12.ENABLE_A12_GQA_PACK = True
            A12.ENABLE_A12_FA3_FAST = True
            _clear_a12_caches()
            mcfg_shape = _make_ladder_cfg(ctok, L, hid, inter, H, KV, HD, seq_len=N)
            A12.prewarm_scorer_attn_kernels(mcfg_shape, 0, 1, device)

            t0 = time.perf_counter()
            cu_w, _ = M.doc_boundaries(ids_warm, int(ctok.eos_id))
            ds_w, de_w, _, _, _, _ = M.build_doc_meta(cu_w, 32, 8192, 0.1)
            for li, is_sl in enumerate(layer_is_sliding):
                _ = IAF.inkling_attn_fused(
                    q_32k[:32], k_32k[:32], v_32k[:32], rs_32k[:32], pws[li], sk_32k[:32],
                    ds_w, de_w, is_sl, win if is_sl else 32768, rel_ext,
                )
            torch.cuda.synchronize()
            probe_init_a12_ms = (time.perf_counter() - t0) * 1000.0

            attn_a12_ms = _bench_cuda_ms(_run_attn_current_fn, warmup=2, iters=8)

        del q_32k, k_32k, v_32k, rs_32k, sk_32k, pws
        gc.collect()
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # 2. Full End-to-End `_M.logits([1, 32768])` under inference_mode
        # ------------------------------------------------------------------
        cfg_full = _make_ladder_cfg(ctok, L, hid, inter, H, KV, HD, seq_len=N)
        with torch.inference_mode(False), torch.no_grad():
            with torch.device("meta"):
                mdl = M.Inkling2Mini(cfg_full)
            gen = torch.Generator(device=device).manual_seed(1234)
            sd_init = {}
            for k, p in mdl.state_dict().items():
                if p.is_floating_point():
                    if p.ndim == 1 and ("norm" in k or "scale" in k):
                        sd_init[k] = torch.ones(p.shape, dtype=torch.float32, device=device)
                    else:
                        sd_init[k] = torch.randn(p.shape, generator=gen, dtype=torch.float32, device=device) * 0.02
                else:
                    sd_init[k] = torch.zeros(p.shape, dtype=p.dtype, device=device)
            mdl.load_state_dict(sd_init, strict=True, assign=True)
            del sd_init
            mdl.eval()
        wrap = M._M(mdl, ctok, device, context=N)

        with torch.inference_mode():
            # Stock scorer flow: fresh _GL_STATE -> N=32 x_warm -> N=32768 windows
            A12.ENABLE_A12_PARTB = False
            _clear_stock_caches()
            _ = wrap.logits(ids_warm)
            torch.cuda.synchronize()
            e2e_stock_ms = _bench_cuda_ms(lambda: wrap.logits(ids_32k), warmup=1, iters=4)

            # Part B v2 E2E
            A12.ENABLE_A12_PARTB = True
            A12.ENABLE_A12_GQA_PACK = False
            A12.ENABLE_A12_FA3_FAST = False
            _clear_a12_caches()
            _ = wrap.logits(ids_warm)
            torch.cuda.synchronize()
            e2e_v2_ms = _bench_cuda_ms(lambda: wrap.logits(ids_32k), warmup=1, iters=4)

            # Part B Wave-2 E2E
            A12.ENABLE_A12_GQA_PACK = True
            A12.ENABLE_A12_FA3_FAST = True
            _clear_a12_caches()
            _ = wrap.logits(ids_warm)
            torch.cuda.synchronize()
            e2e_a12_ms = _bench_cuda_ms(lambda: wrap.logits(ids_32k), warmup=1, iters=4)

        del wrap, mdl, ids_warm, ids_32k
        gc.collect()
        torch.cuda.empty_cache()

        row = {
            "shape": name,
            "layers": f"{n_slid}S+{n_full}F",
            "locked_at_n32": locked_kernels,
            "probe_n32_before_ms": round(probe_init_stock_ms, 2),
            "probe_n32_after_ms": round(probe_init_a12_ms, 2),
            "attn_meta_before_ms": round(attn_stock_after_n32_ms, 3),
            "attn_meta_tuned32k_ms": round(attn_stock_tuned32k_ms, 3),
            "attn_meta_v2_ms": round(attn_v2_ms, 3),
            "attn_meta_after_ms": round(attn_a12_ms, 3),
            "attn_meta_speedup": round(attn_stock_after_n32_ms / max(1e-6, attn_a12_ms), 3),
            "attn_meta_vs_v2_speedup": round(attn_v2_ms / max(1e-6, attn_a12_ms), 3),
            "e2e_logits_before_ms": round(e2e_stock_ms, 3),
            "e2e_logits_v2_ms": round(e2e_v2_ms, 3),
            "e2e_logits_after_ms": round(e2e_a12_ms, 3),
            "e2e_logits_speedup": round(e2e_stock_ms / max(1e-6, e2e_a12_ms), 3),
        }
        results.append(row)
        print("A12_PARTB_SHAPE", json.dumps(row), flush=True)

    return results


def run_smoke_checks(device: torch.device, ctok, t_proc0: float | None = None) -> None:
    global M
    M = _load_fresh_score_model_module()
    t0 = time.perf_counter()
    parity_rows = _verify_fp32_and_stock_parity(device)
    max_fp32 = max(r["max_vs_fp32"] for r in parity_rows)
    max_stk = max(r["max_vs_stk"] for r in parity_rows)
    max_v2 = max(r["max_vs_v2"] for r in parity_rows)
    print(
        "A12_PARTB_FP32_PARITY",
        json.dumps({"cases": len(parity_rows), "max_vs_fp32": max_fp32, "max_vs_stk": max_stk, "max_vs_v2": max_v2}),
        flush=True,
    )
    e2e_parity = _verify_train_step1_and_logits_parity(device, ctok)
    print("A12_PARTB_E2E_PARITY", json.dumps(e2e_parity), flush=True)
    bench_rows = _bench_ladder_shapes(device, ctok, t_proc0=t_proc0)
    _clear_stock_caches()
    _clear_a12_caches()
    A12.ENABLE_A12_PARTB = True
    A12.ENABLE_A12_GQA_PACK = True
    A12.ENABLE_A12_FA3_FAST = True
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    print(
        "A12_PARTB_SMOKE_DONE",
        json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "shapes": len(bench_rows)}),
        flush=True,
    )
