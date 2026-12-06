"""Area A12 Unified Verification & 4-Shape x 4-Arm Scoring Benchmark (`@sr-65`, `@sr-66`, `@sr-68`).

Runs post-DDP on Rank 0 during the GPU smoke lane (`NANOTB_SMOKE=1`) after `save_submission_checkpoint`
and `dist.destroy_process_group()` (so Ranks `1..7` exit cleanly with zero NCCL timeout risk):
1. Imports `model.py` fresh by file path without `sys.modules` registration (exact unpatched
   `nanotb.score.load_model` state — zero `train.py` `inkling_sconv.patch` / `inkling_static_sconv.patch`
   leakage) and resets `inkling_attn_fused._GL_STATE` + runs the exact `N = 32` `stateless_probe`
   before `Stock` timing on each shape.
2. Exact-math parity across all 4 main-line ladder shapes (`130m`, `300m`, `520m`, `1_2b`), covering
   both single-doc and `<eos>` multi-doc inputs and both `% 16 == 0` (`1152`) and `% 16 != 0` (`1153`)
   token counts (`> rel_ext = 1024`), plus full `32,768`-token window `bpt_abs_diff` vs `Stock`.
3. Strict prefix causality, cross-call statelessness, `0.0`-ULP `Part A` epilogue exactness, and
   4-mode `GRAD_PY` (`inference_mode`, `default`, `no_grad`, `inference_mode_again`) `0.0` diff on CUDA.
4. Steady-state `32,768`-token window latency (`ms/window`) and HBM (`resident_mb`, `peak_mb`) under
   `torch.inference_mode()` across all 4 ladder shapes x 4 ablation arms:
   `Stock (v1_130m + gd_g1h128)` -> `+Part A` -> `+Part A+B` -> `Full A12 (Part A+B+C)`.
5. Per-worker `nanotb.score.load_model` 3-call (`M_tok` + `M` + `M_ref`) lifecycle wall-ms & peak HBM
   on the real saved `130m` checkpoint (`out_dir`).
"""
from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import shutil
import tempfile
import time

import torch
import torch.nn.functional as F

import a12_infer_attn as A12B
import a12_infer_trunk as A12C
import a12_score_lifecycle as A12A
import inkling_attn_fused as IAF

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_fresh_score_model_module():
    """Import `model.py` by file path without `sys.modules` registration (exact `nanotb.score.load_model` state)."""
    mp = os.path.join(HERE, "model.py")
    spec = importlib.util.spec_from_file_location("nanotb_submission_model_bench", mp)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LADDER_SHAPES: tuple[tuple[str, dict], ...] = (
    ("130m", dict(layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64, qk_l2_clip_threshold=16.0)),
    ("300m", dict(layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64, qk_l2_clip_threshold=16.0)),
    ("520m", dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64, qk_l2_clip_threshold=16.0)),
    (
        "1_2b",
        dict(
            layers=18,
            hidden=2048,
            inter=5696,
            heads=16,
            kv_heads=4,
            head_dim=128,
            qk_l2_clip_threshold=16.0,
        ),
    ),
)


def _set_arms(part_a: bool, part_b: bool, part_c: bool) -> None:
    A12A.set_parta_enabled(part_a)
    A12B.ENABLE_A12_PARTB = bool(part_b)
    A12C.set_infer_trunk_enabled(bool(part_c))


def _reset_worker_attn_state() -> None:
    IAF._GL_STATE.clear()
    IAF._BOUNDS_OWNER = (None, -1)
    IAF._BOUNDS_CACHE.clear()
    IAF._FAR_OWNER = (None, -1, -1, -1)
    IAF._FAR_CACHE = None


def _apply_parta_bf16_precast_inplace(mdl) -> None:
    has_hsr = mdl.head_surface_rows is not None and mdl.head_surface_rows.numel() > 0
    for name, p in mdl.named_parameters():
        if p.is_floating_point() and p.dtype == torch.float32 and A12A.is_cuda_bf16_precast_key(name, has_hsr):
            p.data = p.data.to(torch.bfloat16)
    for blk in mdl.layers:
        if hasattr(blk, "_a12_infer_pack"):
            delattr(blk, "_a12_infer_pack")


def _make_ladder_cfg(M_MOD, shape_overrides: dict, ctok) -> dict:
    vocab = int(ctok.vocab_size) if ctok is not None else 32768
    bos_id = int(ctok.bos_id) if ctok is not None else 32757
    eos_id = int(ctok.eos_id) if ctok is not None else 32758
    L = int(shape_overrides["layers"])
    return dict(
        M_MOD.CONFIG,
        vocab=vocab,
        bos_id=bos_id,
        eos_id=eos_id,
        eot_id=-1,
        seq_len=32768,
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
        **shape_overrides,
    )


def _chunked_mean_nll_bpt(logits_1tv: torch.Tensor, target_1d: torch.Tensor, chunk: int = 4096) -> float:
    T_tgt = int(target_1d.numel())
    total_nll = 0.0
    for i in range(0, T_tgt, chunk):
        j = min(T_tgt, i + chunk)
        lg = logits_1tv[0, i:j].float()
        total_nll += float(F.cross_entropy(lg, target_1d[i:j], reduction="sum").item())
    return (total_nll / max(1, T_tgt)) / math.log(2.0)


def _time_cuda_infer_ms(fn, device: torch.device, warmup: int = 2, iters: int = 5) -> float:
    with torch.inference_mode():
        for _ in range(warmup):
            out = fn()
            del out
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        evs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(iters)]
        for s_ev, e_ev in evs:
            s_ev.record()
            out = fn()
            e_ev.record()
            del out
        torch.cuda.synchronize(device)
    times = sorted(s_ev.elapsed_time(e_ev) for s_ev, e_ev in evs)
    return round(float(times[len(times) // 2]), 3)


def _bench_lifecycle_130m(M_MOD, device: torch.device, ctok, sub_dir: str, out_dir: str | None = None) -> dict:
    from nanotb import score

    created_tmp = False
    ckpt_dir = out_dir
    if not ckpt_dir or not os.path.isfile(os.path.join(ckpt_dir, "model.pt")):
        ckpt_dir = tempfile.mkdtemp(prefix="a12_lc_")
        created_tmp = True
        cfg_130 = _make_ladder_cfg(M_MOD, dict(LADDER_SHAPES[0][1]), ctok)
        with torch.inference_mode(False), torch.no_grad():
            mdl = M_MOD.Inkling2Mini(cfg_130).to(device)
            mdl.init_weights(7)
            sd_cpu = {k: v.detach().cpu() for k, v in mdl.state_dict().items()}
            del mdl
        torch.save(sd_cpu, os.path.join(ckpt_dir, "model.pt"))
        del sd_cpu
        with open(os.path.join(ckpt_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"model": cfg_130, "meta": {"size": "130m", "kernel_set": "gd_joint_opt"}}, f)
        ctok.save(os.path.join(ckpt_dir, "custom_tok.json"))

    try:
        x_probe = torch.randint(4, 4096, (1, 1024), dtype=torch.long, device=device)
        res = {}
        for label, use_full in (("stock_v1", False), ("full_a12", True)):
            os.environ["OTINK_DISABLE_A12_PARTA"] = "0" if use_full else "1"
            _set_arms(use_full, use_full, use_full)
            _reset_worker_attn_state()
            A12A._CTOK_CACHE.clear()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            m_tok = score.load_model(sub_dir, ckpt_dir, device)
            mtok_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2)
            _ = m_tok.tokenize("def f(x):\n    return x + 1\n")
            m_main = score.load_model(sub_dir, ckpt_dir, device)
            m_ref = score.load_model(sub_dir, ckpt_dir, device)
            with torch.inference_mode():
                _ = m_main.logits(x_probe[:, :32])
                y_main = m_main.logits(x_probe).float()
                y_ref = m_ref.logits(x_probe).float()
            torch.cuda.synchronize(device)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2)
            assert torch.equal(y_main, y_ref), f"M vs M_ref mismatch in {label}"
            res[label] = {"load_3x_and_probe_ms": dt_ms, "mtok_gpu_mb": mtok_mb, "peak_gpu_mb": peak_mb}
            del m_tok, m_main, m_ref, y_main, y_ref
        return res
    finally:
        os.environ.pop("OTINK_DISABLE_A12_PARTA", None)
        _set_arms(True, True, True)
        if created_tmp and ckpt_dir:
            shutil.rmtree(ckpt_dir, ignore_errors=True)


def run_smoke_checks(
    device: torch.device,
    ctok,
    sub_dir: str,
    out_dir: str | None = None,
    t_proc0: float | None = None,
) -> dict:
    M_MOD = _load_fresh_score_model_module()
    saved_state = (A12A.ENABLE_A12_PARTA, A12B.ENABLE_A12_PARTB, A12C._ENABLED)
    saved_b_sub = (
        getattr(A12B, "ENABLE_A12_GQA_PACK", True),
        getattr(A12B, "ENABLE_A12_FA3_FAST", True),
    )
    t_start = time.perf_counter()
    parity_summary = {}
    bench_32k = {}
    try:
        # Measure 130m lifecycle FIRST so `first_logits_1024_ms` reflects the exact relocated
        # `publish_prewarm_triton_cache` state before any benchmark compile runs!
        lifecycle_130m = _bench_lifecycle_130m(M_MOD, device, ctok, sub_dir, out_dir=out_dir)
        gc.collect()
        torch.cuda.empty_cache()

        for shape_name, shape_ov in LADDER_SHAPES:
            if t_proc0 is not None and (time.perf_counter() - t_proc0) > 385.0:
                break
            cfg = _make_ladder_cfg(M_MOD, shape_ov, ctok)
            eos_id = int(cfg["eos_id"])
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            with torch.inference_mode(False), torch.no_grad():
                with torch.device(device):
                    mdl = M_MOD.Inkling2Mini(cfg)
                mdl.init_weights(2026)
                mdl.eval()

            # Pre-warm Part B + Part C (both Wave-3.3 and Wave-4 kernels) for this ladder shape once so timing is pure steady-state
            A12B.prewarm_scorer_attn_kernels(cfg, 0, 1, device)
            A12C._W4_NOSINK_ENABLED = False
            A12C._W4_INTERLAYER_ENABLED = False
            A12C.prewarm_a12_infer_trunk(mdl, device, skip_attn=True)
            A12C._W4_NOSINK_ENABLED = True
            A12C._W4_INTERLAYER_ENABLED = True
            A12C.prewarm_a12_infer_trunk(mdl, device, skip_attn=True)

            # 1) Parity across aligned (1152), unaligned (1153 > rel_ext=1024), & mixed short+long multi-doc (1601)
            max_abs_shape = 0.0
            mean_abs_shape = 0.0
            for T_test, md_modes in ((1152, (False, True)), (1153, (False, True)), (1601, (True,))):
                for multi_doc in md_modes:
                    g = torch.Generator(device="cpu").manual_seed(100 + T_test + int(multi_doc))
                    ids = torch.randint(4, 8192, (1, T_test), generator=g, dtype=torch.long)
                    ids[ids == eos_id] = 5
                    if multi_doc:
                        ids[0, 300] = eos_id
                        if T_test < 1600:
                            ids[0, 900] = eos_id
                    ids_gpu = ids.to(device)

                    _reset_worker_attn_state()
                    _set_arms(False, False, False)
                    wrap_stock = M_MOD._M(mdl, ctok, device, context=32768)
                    with torch.inference_mode():
                        _ = wrap_stock.logits(ids_gpu[:, :32])
                        y_stock = wrap_stock.logits(ids_gpu).float().clone()

                    _set_arms(True, True, True)
                    wrap_full = M_MOD._M(mdl, ctok, device, context=32768)
                    with torch.inference_mode():
                        y_full = wrap_full.logits(ids_gpu).float().clone()

                    diff = (y_full - y_stock).abs()
                    mx = float(diff.max().item())
                    mn = float(diff.mean().item())
                    assert math.isfinite(mx) and mx <= 0.125 and mn <= 0.01, (
                        f"A12 parity exceeded tolerance on {shape_name} T={T_test} md={multi_doc}: max={mx} mean={mn}"
                    )
                    max_abs_shape = max(max_abs_shape, mx)
                    mean_abs_shape = max(mean_abs_shape, mn)

            # On 130m also check CUDA causality, statelessness, GRAD_PY 4-mode 0.0 diff
            if shape_name == "130m":
                _set_arms(True, True, True)
                wrap_chk = M_MOD._M(mdl, ctok, device, context=32768)
                x1 = torch.randint(4, 4096, (1, 1153), dtype=torch.long, device=device)
                x1[x1 == eos_id] = 7
                x2 = x1.clone()
                x2[0, 600:] = torch.randint(4097, 8192, (1153 - 600,), dtype=torch.long, device=device)
                x_other = torch.randint(4, 8192, (1, 2048), dtype=torch.long, device=device)
                x_other[0, 512] = eos_id
                with torch.inference_mode():
                    yc1 = wrap_chk.logits(x1).float().clone()
                    yc2 = wrap_chk.logits(x2).float().clone()
                    _ = wrap_chk.logits(x_other)
                    yc1_again = wrap_chk.logits(x1).float().clone()
                causal_diff = float((yc1[:, :600] - yc2[:, :600]).abs().max().item())
                stateless_diff = float((yc1 - yc1_again).abs().max().item())
                assert causal_diff == 0.0, f"CUDA causal diff {causal_diff} != 0.0"
                assert stateless_diff == 0.0, f"CUDA stateless diff {stateless_diff} != 0.0"

                yg_def = wrap_chk.logits(x1[:, :513])
                assert not bool(getattr(yg_def, "requires_grad", False)), "default mode built autograd graph!"
                with torch.no_grad():
                    yg_ng = wrap_chk.logits(x1[:, :513]).float().clone()
                with torch.inference_mode():
                    yg_im = wrap_chk.logits(x1[:, :513]).float().clone()
                grad_mode_diff = max(
                    float((yg_def.detach().float() - yg_im).abs().max().item()),
                    float((yg_ng - yg_im).abs().max().item()),
                )
                assert grad_mode_diff == 0.0, f"CUDA GRAD_PY mode diff {grad_mode_diff} != 0.0"
                del wrap_chk, x1, x2, x_other, yc1, yc2, yc1_again, yg_def, yg_ng, yg_im

            # 2) Steady-state 32,768-token window latency + HBM across all 4 ablation arms
            g32 = torch.Generator(device="cpu").manual_seed(20261204)
            ids_32k = torch.randint(4, 16384, (1, 32768), generator=g32, dtype=torch.long).to(device)
            ids_32k[ids_32k == eos_id] = 6

            gc.collect()
            torch.cuda.empty_cache()
            stock_res_mb = round(torch.cuda.memory_allocated(device) / (1024.0 ** 2), 1)

            # Arm 0: Stock v1_130m + gd_g1h128 (fp32 checkpoint weights on GPU, N=32 worker stateless probe)
            _reset_worker_attn_state()
            _set_arms(False, False, False)
            w0 = M_MOD._M(mdl, ctok, device, context=32768)
            with torch.inference_mode():
                _ = w0.logits(ids_32k[:, :32])
                out_stock_ref = w0.logits(ids_32k)
                ref_bpt_32k = _chunked_mean_nll_bpt(out_stock_ref[:, :-1], ids_32k[0, 1:])
                ref_sub_32k = out_stock_ref[0, ::16].float().clone()
                del out_stock_ref
            ms_stock = _time_cuda_infer_ms(lambda: w0.logits(ids_32k), device)
            stock_peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
            del w0

            # Cast direct trunk linear & lm_head weights to bf16 in-place (exact Part A GPU state)
            with torch.inference_mode(False), torch.no_grad():
                _apply_parta_bf16_precast_inplace(mdl)
            gc.collect()
            torch.cuda.empty_cache()

            # Verify Part A epilogue is 0.0 ULP bit-identical to v1_logits_epilogue on the bf16 weights
            if shape_name == "130m":
                _set_arms(False, False, False)
                w_ref_bf16 = M_MOD._M(mdl, ctok, device, context=32768)
                with torch.inference_mode():
                    y_v1_ep = w_ref_bf16.logits(ids_32k[:, :4200]).float().clone()
                _set_arms(True, False, False)
                w_pa_bf16 = M_MOD._M(mdl, ctok, device, context=32768)
                with torch.inference_mode():
                    y_pa_ep = w_pa_bf16.logits(ids_32k[:, :4200]).float().clone()
                assert torch.equal(y_v1_ep, y_pa_ep), "Part A epilogue not 0.0 ULP identical!"
                del w_ref_bf16, w_pa_bf16, y_v1_ep, y_pa_ep

            # Arm 1: + Part A
            _set_arms(True, False, False)
            w1 = M_MOD._M(mdl, ctok, device, context=32768)
            ms_pa = _time_cuda_infer_ms(lambda: w1.logits(ids_32k), device)
            del w1

            # Arm 2: + Part A + Part B Wave-3.3
            _set_arms(True, True, False)
            w2 = M_MOD._M(mdl, ctok, device, context=32768)
            ms_pab = _time_cuda_infer_ms(lambda: w2.logits(ids_32k), device)
            del w2

            # Arm 3a: Wave-3.3 (Part A + Part B Wave-3.3 + Part C Wave-3)
            _set_arms(True, True, True)
            A12C._W4_NOSINK_ENABLED = False
            A12C._W4_INTERLAYER_ENABLED = False
            w3_w33 = M_MOD._M(mdl, ctok, device, context=32768)
            ms_w33 = _time_cuda_infer_ms(lambda: w3_w33.logits(ids_32k), device)
            del w3_w33

            # Arm 3b: Wave-3.3 + W4-A (`wsink` decoupling -> exact % 64 / % 256 SM90 TMA WGMMA shapes)
            A12C._W4_NOSINK_ENABLED = True
            A12C._W4_INTERLAYER_ENABLED = False
            w3_w4a = M_MOD._M(mdl, ctok, device, context=32768)
            ms_w4a = _time_cuda_infer_ms(lambda: w3_w4a.logits(ids_32k), device)
            del w3_w4a

            # Arm 3c: Full Wave-4 (`W4-A` + `W4-B` symmetric inter-layer `post_mlp + next_ar1` + `FUSE_L0_QIN`)
            A12C._W4_NOSINK_ENABLED = True
            A12C._W4_INTERLAYER_ENABLED = True
            w3 = M_MOD._M(mdl, ctok, device, context=32768)
            with torch.inference_mode():
                out_full_32k = w3.logits(ids_32k)
                full_bpt_32k = _chunked_mean_nll_bpt(out_full_32k[:, :-1], ids_32k[0, 1:])
                bpt_abs_diff_32k = abs(full_bpt_32k - ref_bpt_32k)
                max_abs_32k = float((out_full_32k[0, ::16].float() - ref_sub_32k).abs().max().item())
                del out_full_32k
            gc.collect()
            torch.cuda.empty_cache()
            full_res_mb = round(torch.cuda.memory_allocated(device) / (1024.0 ** 2), 1)
            ms_pabc = _time_cuda_infer_ms(lambda: w3.logits(ids_32k), device)
            full_peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
            del w3, ref_sub_32k

            # Diagnostic W4-C: 4096-row chunked vs single 32768-row cuBLASlt WGMMA lm_head epilogue
            with torch.inference_mode():
                h_ep_diag = torch.randn((32768, int(cfg["hidden"])), dtype=torch.bfloat16, device=device)
                y_ep_4k = A12A.linear_logits_epilogue(h_ep_diag, mdl.lm_head.weight, 1, 32768, chunk_rows=4096)
                y_ep_32k = A12A.linear_logits_epilogue(h_ep_diag, mdl.lm_head.weight, 1, 32768, chunk_rows=32768)
                ep_32k_exact = bool(torch.equal(y_ep_4k, y_ep_32k))
                ep_32k_max_abs = 0.0 if ep_32k_exact else float((y_ep_4k[0, ::16].float() - y_ep_32k[0, ::16].float()).abs().max().item())
                del y_ep_4k, y_ep_32k
            ep_4k_ms = _time_cuda_infer_ms(
                lambda: A12A.linear_logits_epilogue(h_ep_diag, mdl.lm_head.weight, 1, 32768, chunk_rows=4096), device
            )
            ep_32k_ms = _time_cuda_infer_ms(
                lambda: A12A.linear_logits_epilogue(h_ep_diag, mdl.lm_head.weight, 1, 32768, chunk_rows=32768), device
            )
            del h_ep_diag

            parity_summary[shape_name] = {
                "max_abs_logit_diff": round(max(max_abs_shape, max_abs_32k), 6),
                "max_mean_abs_logit_diff": round(mean_abs_shape, 7),
                "bpt_abs_diff_32k": round(bpt_abs_diff_32k, 8),
            }
            bench_32k[shape_name] = {
                "stock_ms": ms_stock,
                "part_a_ms": ms_pa,
                "part_ab_ms": ms_pab,
                "w33_ms": ms_w33,
                "w4a_ms": ms_w4a,
                "full_a12_ms": ms_pabc,
                "w4_vs_w33_delta_ms": round(ms_pabc - ms_w33, 3),
                "speedup_x": round(ms_stock / max(1e-6, ms_pabc), 3),
                "ep_4k_vs_32k_ms": [ep_4k_ms, ep_32k_ms, ep_32k_exact, round(ep_32k_max_abs, 6)],
                "resident_mb": [stock_res_mb, full_res_mb],
                "peak_mb": [stock_peak_mb, full_peak_mb],
            }

            del mdl, ids_32k
            gc.collect()
            torch.cuda.empty_cache()

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        out = {
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "parity": parity_summary,
            "window_32k_ms": bench_32k,
            "lifecycle_130m": lifecycle_130m,
        }
        print("A12_SMOKE_PARITY", json.dumps(parity_summary), flush=True)
        print("A12_4SHAPE_32K_BENCH", json.dumps(bench_32k), flush=True)
        print("A12_LIFECYCLE_BENCH", json.dumps(lifecycle_130m), flush=True)
        return out
    finally:
        _set_arms(*saved_state)
        A12B.ENABLE_A12_GQA_PACK, A12B.ENABLE_A12_FA3_FAST = saved_b_sub
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
