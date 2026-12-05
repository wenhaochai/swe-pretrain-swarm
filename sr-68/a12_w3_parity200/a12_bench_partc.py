"""A12 Part C (`sr-68`, `#e365436`): 4-Shape SM90 Scoring Benchmark & Exact-Math Parity Suite.

Runs post-DDP on Rank 0 after `train.py` finishes its 200 clocked steps and saves `args.out`:
  1. Executes `test_a12_parity.run_kernel_and_block_parity(device)` on SM90 CUDA across all 4 ladder shapes
     (`130M`, `300M`, `520M`, `1.2B`), verifying FP32/BF16 parity, `causal == 0.0`, `eos_isolation == 0.0`,
     4-mode `GRAD_PY == 0.0`, and training invariance (`|dLoss| == 0.0`, `|dGrad| == 0.0`).
  2. Imports `model.py` by file path without registering in `sys.modules` (mirroring `nanotb.score.load_model`
     and Rule 6) so `M.static_sconv`, `M.dynamic_sconv`, and `_SLIDE_PRE/_FULL_PRE/...` are in their exact
     uncompiled `nanotb.score` state.
  3. Runs interleaved ABBA timing (`OFF, ON, ON, OFF`) at `T = 32,768` on:
     - Saved `130M` checkpoint (`M.load(out_dir, device)` -> `M.logits(ids)` under `torch.inference_mode()`),
     - All 4 main-line ladder shapes (`130m`, `300m`, `520m`, `1.2b`), reporting both standalone `Part C`
       speedup over `v1_130m + G1` (`trunk_hidden_32k_ms` and `window_32k_ms`) and marginal `Part C` speedup
       stacked on top of `Part A`-style `bf16` weight pre-cast + `bf16` epilogue, along with exact logit and
       bits-per-token NLL parity across all 32,767 scored positions.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import a12_infer_trunk as _A12T
import test_a12_parity

HERE = os.path.dirname(os.path.abspath(__file__))

LADDER_SHAPES = {
    "130m": dict(layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64),
    "300m": dict(layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64),
    "520m": dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64),
    "1.2b": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128),
}

_BF16_PRECAST_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".k_sconv_proj.weight",
    ".v_sconv_proj.weight",
    ".o_gate_proj.weight",
    ".o_proj.weight",
    ".sink_proj.weight",
    ".rel_linear.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
)


def _is_bf16_precast_key(k: str) -> bool:
    # Matches Part A v2 (`smear_proj` kept in fp32 for exact `0.0` checkpoint parity)
    if k == "lm_head.weight":
        return True
    if k.startswith("layers.") and k.count(".") == 3 and k.endswith(_BF16_PRECAST_SUFFIXES):
        return True
    return False


def _load_fresh_score_model_module():
    """Import `model.py` by path without `sys.modules` registration, matching `nanotb.score.load_model`."""
    mp = os.path.join(HERE, "model.py")
    spec = importlib.util.spec_from_file_location("nanotb_submission_model_bench", mp)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sync(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _build_window_ids(seq_len: int, vocab: int, eos_id: int, dev: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(20261204)
    ids = torch.randint(0, vocab - 16, (1, seq_len), generator=g, dtype=torch.long)
    for pos in (6144, 15360, 25600):
        if pos < seq_len - 1:
            ids[0, pos] = int(eos_id)
    return ids.to(dev)


def _chunked_mean_nll_bpt(logits_1tv: torch.Tensor, target_1d: torch.Tensor, chunk: int = 4096) -> float:
    """Compute exact FP32 mean next-token cross-entropy in bits/token without allocating full `[T, V]` FP32."""
    T_tgt = int(target_1d.numel())
    total_nll = 0.0
    for i in range(0, T_tgt, chunk):
        j = min(T_tgt, i + chunk)
        lg = logits_1tv[0, i:j].float()
        total_nll += float(F.cross_entropy(lg, target_1d[i:j], reduction="sum").item())
    return (total_nll / max(1, T_tgt)) / math.log(2.0)


def _v1_epilogue_fp32(h: torch.Tensor, W: torch.Tensor, B: int, T: int) -> torch.Tensor:
    W_b = W if (W.dtype == h.dtype and W.is_contiguous()) else W.to(h.dtype).contiguous()
    V = int(W_b.shape[0])
    out = torch.empty((B * T, V), dtype=torch.float32, device=h.device)
    for i in range(0, B * T, 4096):
        out[i : i + 4096] = F.linear(h[i : i + 4096], W_b).float()
    return out.view(B, T, V)


def _bf16_epilogue(h: torch.Tensor, W_bf16: torch.Tensor, B: int, T: int) -> torch.Tensor:
    N = B * T
    W_m = W_bf16 if (W_bf16.dtype == h.dtype and W_bf16.is_contiguous()) else W_bf16.to(h.dtype).contiguous()
    V = int(W_m.shape[0])
    out = torch.empty((N, V), dtype=h.dtype, device=h.device)
    Wt = W_m.t()
    for i in range(0, N, 4096):
        j = min(N, i + 4096)
        torch.mm(h[i:j], Wt, out=out[i:j])
    return out.view(B, T, V)


def _clear_infer_packs(mdl: nn.Module):
    for blk in getattr(mdl, "layers", ()):
        if hasattr(blk, "_a12_infer_pack"):
            delattr(blk, "_a12_infer_pack")


def _abba_time(fn_off, fn_on, dev: torch.device, warmup: int = 2, pairs: int = 2) -> tuple[float, float]:
    for _ in range(warmup):
        fn_off()
        fn_on()
    _sync(dev)
    t_off, t_on = [], []
    for _ in range(pairs):
        for is_on in (False, True, True, False):
            _sync(dev)
            t0 = time.perf_counter()
            if is_on:
                fn_on()
            else:
                fn_off()
            _sync(dev)
            dt = (time.perf_counter() - t0) * 1000.0
            if is_on:
                t_on.append(dt)
            else:
                t_off.append(dt)
    return statistics.median(t_off), statistics.median(t_on)


def bench_saved_ckpt_ab(M_MOD, out_dir: str, dev: torch.device, seq_len: int = 32768, warmup: int = 2, pairs: int = 2) -> dict:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    M_wrap = M_MOD.load(out_dir, dev)
    M_wrap.eval()
    mdl = M_wrap.model
    if hasattr(M_MOD, "inkling_attn_fused") and hasattr(M_MOD.inkling_attn_fused, "_GL_STATE"):
        M_MOD.inkling_attn_fused._GL_STATE.clear()
    vocab = int(mdl.c["vocab"])
    eos_id = int(mdl.c.get("eos_id", 32758))
    ids = _build_window_ids(seq_len, vocab, eos_id, dev)
    targets = ids[0, 1:].contiguous()

    # Exactness & NLL parity under `torch.inference_mode()` (exact `judge.py` / `score.py` contract)
    with torch.inference_mode():
        _A12T.set_infer_trunk_enabled(False)
        lg_off = M_wrap.logits(ids)
        sub_off = lg_off[0, ::16].float().clone()
        bpt_off = _chunked_mean_nll_bpt(lg_off, targets)
        del lg_off

        _A12T.set_infer_trunk_enabled(True)
        lg_on = M_wrap.logits(ids)
        sub_on = lg_on[0, ::16].float().clone()
        bpt_on = _chunked_mean_nll_bpt(lg_on, targets)
        del lg_on

        diff = (sub_on - sub_off).abs()
        max_abs_diff = float(diff.max().item())
        max_rel_diff = float((diff / (sub_off.abs() + 1.0)).max().item())
        d_bpt = abs(bpt_on - bpt_off)
        del sub_off, sub_on, diff

        cu, mx = M_MOD.doc_boundaries(ids, eos_id=eos_id)
        flat_ids = ids.reshape(-1)

        def _trunk_off():
            _A12T.set_infer_trunk_enabled(False)
            h = mdl.hidden(flat_ids, cu, mx, num_passes=None)
            del h

        def _trunk_on():
            _A12T.set_infer_trunk_enabled(True)
            h = mdl.hidden(flat_ids, cu, mx, num_passes=None)
            del h

        trunk_off_ms, trunk_on_ms = _abba_time(_trunk_off, _trunk_on, dev, warmup=warmup, pairs=pairs)

        def _win_off():
            _A12T.set_infer_trunk_enabled(False)
            y = M_wrap.logits(ids)
            del y

        def _win_on():
            _A12T.set_infer_trunk_enabled(True)
            y = M_wrap.logits(ids)
            del y

        win_off_ms, win_on_ms = _abba_time(_win_off, _win_on, dev, warmup=warmup, pairs=pairs)

    _A12T.set_infer_trunk_enabled(True)
    del M_wrap, mdl, ids, targets
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "shape": "ckpt_130m",
        "seq_len": seq_len,
        "trunk_32k_ms": [round(trunk_off_ms, 2), round(trunk_on_ms, 2)],
        "trunk_speedup_x": round(trunk_off_ms / max(1e-6, trunk_on_ms), 4),
        "window_32k_ms": [round(win_off_ms, 2), round(win_on_ms, 2)],
        "window_speedup_x": round(win_off_ms / max(1e-6, win_on_ms), 4),
        "max_logits_abs_diff": round(max_abs_diff, 6),
        "max_logits_rel_diff": round(max_rel_diff, 6),
        "mean_nll_bpt_off": round(bpt_off, 7),
        "mean_nll_bpt_on": round(bpt_on, 7),
        "abs_dnll_bpt": float(f"{d_bpt:.3e}"),
    }


def bench_ladder_shape_ab(M_MOD, shape_name: str, dev: torch.device, seq_len: int = 32768, warmup: int = 2, pairs: int = 2) -> dict:
    spec = LADDER_SHAPES[shape_name]
    L = int(spec["layers"])
    hd = int(spec["head_dim"])
    cfg = dict(M_MOD.CONFIG)
    cfg.update(
        layers=L,
        hidden=int(spec["hidden"]),
        inter=int(spec["inter"]),
        heads=int(spec["heads"]),
        kv_heads=int(spec["kv_heads"]),
        head_dim=hd,
        qk_l2_clip_threshold=16.0 if shape_name == "1.2b" else 2.0 * math.sqrt(float(hd)),
        seq_len=seq_len,
        sliding_window_size=min(1024, seq_len),
        d_rel=16,
        rel_extent=min(1024, seq_len),
        sconv_kernel_size=4,
        loop_start=L,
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
        surface_vocab=0,
    )
    vocab = int(cfg["vocab"])
    eos_id = int(cfg["eos_id"])
    ids = _build_window_ids(seq_len, vocab, eos_id, dev)
    targets = ids[0, 1:].contiguous()

    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    with torch.inference_mode(False), torch.no_grad():
        if dev.type == "cuda":
            with torch.device("meta"):
                mdl = M_MOD.Inkling2Mini(cfg)
            gen = torch.Generator(device=dev).manual_seed(1234 + L + hd)
            sd_init = {}
            for k, p in mdl.state_dict().items():
                if p.is_floating_point():
                    if p.ndim == 1 and ("norm" in k or "scale" in k):
                        sd_init[k] = torch.ones(p.shape, dtype=torch.float32, device=dev)
                    elif p.ndim == 1 and ("bias" in k or "query" in k):
                        sd_init[k] = torch.zeros(p.shape, dtype=torch.float32, device=dev)
                    else:
                        sd_init[k] = torch.randn(p.shape, generator=gen, dtype=torch.float32, device=dev) * 0.02
                else:
                    sd_init[k] = torch.zeros(p.shape, dtype=p.dtype, device=dev)
            mdl.load_state_dict(sd_init, strict=True, assign=True)
            del sd_init
        else:
            mdl = M_MOD.Inkling2Mini(cfg).to(dev)
            mdl.init_weights(seed=1234 + L + hd)
        mdl.surface_rows = None
        mdl.head_surface_rows = None
        mdl.eval()

    if dev.type == "cuda":
        _A12T.prewarm_a12_infer_trunk(mdl, dev)
        if hasattr(M_MOD, "inkling_attn_fused") and hasattr(M_MOD.inkling_attn_fused, "_GL_STATE"):
            M_MOD.inkling_attn_fused._GL_STATE.clear()

    with torch.inference_mode():
        cu, mx = M_MOD.doc_boundaries(ids, eos_id=eos_id)
        flat_ids = ids.reshape(-1)

        # Parity check on standard fp32-loaded checkpoint weights (`v1+G1` vs `Part C`)
        _A12T.set_infer_trunk_enabled(False)
        h_off = mdl.hidden(flat_ids, cu, mx, num_passes=None)
        lg_off = _v1_epilogue_fp32(h_off, mdl.lm_head.weight, 1, seq_len)
        sub_off = lg_off[0, ::16].clone()
        bpt_off = _chunked_mean_nll_bpt(lg_off, targets)
        del lg_off

        _A12T.set_infer_trunk_enabled(True)
        h_on = mdl.hidden(flat_ids, cu, mx, num_passes=None)
        max_h_diff = float((h_on.float() - h_off.float()).abs().max().item())
        del h_off
        lg_on = _v1_epilogue_fp32(h_on, mdl.lm_head.weight, 1, seq_len)
        del h_on
        sub_on = lg_on[0, ::16].clone()
        bpt_on = _chunked_mean_nll_bpt(lg_on, targets)
        del lg_on

        diff = (sub_on - sub_off).abs()
        max_lg_abs = float(diff.max().item())
        max_lg_rel = float((diff / (sub_off.abs() + 1.0)).max().item())
        d_bpt = abs(bpt_on - bpt_off)
        del sub_off, sub_on, diff

        # 1. Standalone Part C vs v1+G1 (fp32 checkpoint weights, cached lm_head bf16 as in `_M._get_head_weight`)
        W_head_cached = mdl.lm_head.weight.to(torch.bfloat16).contiguous()

        def _trunk_fp32_off():
            _A12T.set_infer_trunk_enabled(False)
            h = mdl.hidden(flat_ids, cu, mx, num_passes=None)
            del h

        def _trunk_fp32_on():
            _A12T.set_infer_trunk_enabled(True)
            h = mdl.hidden(flat_ids, cu, mx, num_passes=None)
            del h

        trunk_v1_ms, trunk_pc_ms = _abba_time(_trunk_fp32_off, _trunk_fp32_on, dev, warmup=warmup, pairs=pairs)

        def _win_fp32_off():
            _A12T.set_infer_trunk_enabled(False)
            cu_w, mx_w = M_MOD.doc_boundaries(ids, eos_id=eos_id)
            h = mdl.hidden(flat_ids, cu_w, mx_w, num_passes=None)
            y = _v1_epilogue_fp32(h, W_head_cached, 1, seq_len)
            del h, y

        def _win_fp32_on():
            _A12T.set_infer_trunk_enabled(True)
            cu_w, mx_w = M_MOD.doc_boundaries(ids, eos_id=eos_id)
            h = mdl.hidden(flat_ids, cu_w, mx_w, num_passes=None)
            y = _v1_epilogue_fp32(h, W_head_cached, 1, seq_len)
            del h, y

        win_v1_ms, win_pc_ms = _abba_time(_win_fp32_off, _win_fp32_on, dev, warmup=warmup, pairs=pairs)
        del W_head_cached

    # 2. Marginal Part C speedup stacked on top of Part A (`bf16` pre-cast trunk + `bf16` chunked epilogue)
    _clear_infer_packs(mdl)
    if dev.type == "cuda":
        with torch.inference_mode(False), torch.no_grad():
            sd = mdl.state_dict()
            for k, v in list(sd.items()):
                if v.is_floating_point() and v.dtype == torch.float32 and _is_bf16_precast_key(k):
                    sd[k] = v.to(torch.bfloat16).contiguous()
            mdl.load_state_dict(sd, strict=True, assign=True)
            del sd
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    with torch.inference_mode():
        cu, mx = M_MOD.doc_boundaries(ids, eos_id=eos_id)
        flat_ids = ids.reshape(-1)
        W_head_bf16 = mdl.lm_head.weight

        def _trunk_pa_off():
            _A12T.set_infer_trunk_enabled(False)
            h = mdl.hidden(flat_ids, cu, mx, num_passes=None)
            del h

        def _trunk_pa_on():
            _A12T.set_infer_trunk_enabled(True)
            _A12T.set_partc_w2_enabled(True)
            _A12T.set_partc_w3_enabled(True)
            h = mdl.hidden(flat_ids, cu, mx, num_passes=None)
            del h

        trunk_pa_ms, trunk_papc_ms = _abba_time(_trunk_pa_off, _trunk_pa_on, dev, warmup=warmup, pairs=pairs)

        # Direct Part C v2 (`set_partc_w2_enabled(False)`) vs Wave-2 (`w2=True, w3=False`) vs Wave-3 (`w2=True, w3=True`) + 0.0-ULP check
        _A12T.set_infer_trunk_enabled(True)
        _A12T.set_partc_w2_enabled(False)
        _A12T.set_partc_w3_enabled(False)
        h_v2_chk = mdl.hidden(flat_ids, cu, mx, num_passes=None)
        _A12T.set_partc_w2_enabled(True)
        _A12T.set_partc_w3_enabled(False)
        h_w2_chk = mdl.hidden(flat_ids, cu, mx, num_passes=None)
        _A12T.set_partc_w3_enabled(True)
        h_w3_chk = mdl.hidden(flat_ids, cu, mx, num_passes=None)
        w2_vs_v2_diff = float((h_w2_chk.float() - h_v2_chk.float()).abs().max().item())
        w3_vs_w2_diff = float((h_w3_chk.float() - h_w2_chk.float()).abs().max().item())
        assert w3_vs_w2_diff == 0.0, f"{shape_name} Wave-3 vs Wave-2 hidden diff={w3_vs_w2_diff} != 0.0"
        del h_v2_chk, h_w2_chk, h_w3_chk

        def _trunk_v2():
            _A12T.set_partc_w2_enabled(False)
            _A12T.set_partc_w3_enabled(False)
            h = mdl.hidden(flat_ids, cu, mx, num_passes=None)
            del h

        def _trunk_w2():
            _A12T.set_partc_w2_enabled(True)
            _A12T.set_partc_w3_enabled(False)
            h = mdl.hidden(flat_ids, cu, mx, num_passes=None)
            del h

        def _trunk_w3():
            _A12T.set_partc_w2_enabled(True)
            _A12T.set_partc_w3_enabled(True)
            h = mdl.hidden(flat_ids, cu, mx, num_passes=None)
            del h

        trunk_pc_v2_ms, trunk_pc_w2_ms = _abba_time(_trunk_v2, _trunk_w2, dev, warmup=warmup, pairs=pairs)
        trunk_pc_w2b_ms, trunk_pc_w3_ms = _abba_time(_trunk_w2, _trunk_w3, dev, warmup=warmup, pairs=pairs)
        _A12T.set_partc_w2_enabled(True)
        _A12T.set_partc_w3_enabled(True)

        def _win_pa_off():
            _A12T.set_infer_trunk_enabled(False)
            cu_w, mx_w = M_MOD.doc_boundaries(ids, eos_id=eos_id)
            h = mdl.hidden(flat_ids, cu_w, mx_w, num_passes=None)
            y = _bf16_epilogue(h, W_head_bf16, 1, seq_len)
            del h, y

        def _win_pa_on():
            _A12T.set_infer_trunk_enabled(True)
            cu_w, mx_w = M_MOD.doc_boundaries(ids, eos_id=eos_id)
            h = mdl.hidden(flat_ids, cu_w, mx_w, num_passes=None)
            y = _bf16_epilogue(h, W_head_bf16, 1, seq_len)
            del h, y

        win_pa_ms, win_papc_ms = _abba_time(_win_pa_off, _win_pa_on, dev, warmup=warmup, pairs=pairs)

    _A12T.set_infer_trunk_enabled(True)
    _A12T.set_partc_w2_enabled(True)
    _A12T.set_partc_w3_enabled(True)
    _clear_infer_packs(mdl)
    del mdl, ids, targets
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "shape": shape_name,
        "seq_len": seq_len,
        "trunk_v1_vs_partc_ms": [round(trunk_v1_ms, 2), round(trunk_pc_ms, 2)],
        "trunk_speedup_vs_v1_x": round(trunk_v1_ms / max(1e-6, trunk_pc_ms), 4),
        "win_v1_vs_partc_ms": [round(win_v1_ms, 2), round(win_pc_ms, 2)],
        "win_speedup_vs_v1_x": round(win_v1_ms / max(1e-6, win_pc_ms), 4),
        "trunk_parta_vs_partac_ms": [round(trunk_pa_ms, 2), round(trunk_papc_ms, 2)],
        "trunk_speedup_over_parta_x": round(trunk_pa_ms / max(1e-6, trunk_papc_ms), 4),
        "trunk_partc_v2_vs_w2_ms": [round(trunk_pc_v2_ms, 2), round(trunk_pc_w2_ms, 2)],
        "trunk_w2_vs_v2_speedup_x": round(trunk_pc_v2_ms / max(1e-6, trunk_pc_w2_ms), 4),
        "trunk_partc_w2_vs_w3_ms": [round(trunk_pc_w2b_ms, 2), round(trunk_pc_w3_ms, 2)],
        "trunk_w3_vs_w2_speedup_x": round(trunk_pc_w2b_ms / max(1e-6, trunk_pc_w3_ms), 4),
        "trunk_w3_vs_v2_speedup_x": round(trunk_pc_v2_ms / max(1e-6, trunk_pc_w3_ms), 4),
        "w2_vs_v2_max_hidden_abs_diff": round(w2_vs_v2_diff, 6),
        "w3_vs_w2_max_hidden_abs_diff": round(w3_vs_w2_diff, 6),
        "win_parta_vs_partac_ms": [round(win_pa_ms, 2), round(win_papc_ms, 2)],
        "win_speedup_over_parta_x": round(win_pa_ms / max(1e-6, win_papc_ms), 4),
        "win_speedup_partac_vs_v1_x": round(win_v1_ms / max(1e-6, win_papc_ms), 4),
        "max_hidden_abs_diff": round(max_h_diff, 6),
        "max_logits_abs_diff": round(max_lg_abs, 6),
        "max_logits_rel_diff": round(max_lg_rel, 6),
        "abs_dnll_bpt": float(f"{d_bpt:.3e}"),
    }


def run_post_ddp_suite(out_dir: str | None, device: str = "cuda:0", seq_len: int = 32768, shapes: tuple[str, ...] = ("130m", "300m", "520m", "1.2b"), warmup: int = 2, pairs: int = 2) -> dict:
    dev = torch.device(device)
    t0 = time.perf_counter()

    # 1. SM90 CUDA unit & 4-shape parity suite (`test_a12_parity.py`)
    parity_err: Exception | None = None
    try:
        parity_stats = test_a12_parity.run_kernel_and_block_parity(dev)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        parity_err = exc
        parity_stats = {"error": repr(exc)}
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Import `model.py` fresh without `sys.modules` registration (exact `nanotb.score.load_model` state)
    M_BENCH = _load_fresh_score_model_module()

    results = []
    if out_dir is not None and os.path.isfile(os.path.join(out_dir, "model.pt")):
        r_ckpt = bench_saved_ckpt_ab(M_BENCH, out_dir, dev, seq_len=seq_len, warmup=warmup, pairs=pairs)
        print("A12_PARTC_CKPT " + json.dumps(r_ckpt), flush=True)
        results.append(r_ckpt)

    for shp in shapes:
        r_shp = bench_ladder_shape_ab(M_BENCH, shp, dev, seq_len=seq_len, warmup=warmup, pairs=pairs)
        print("A12_PARTC_SHAPE " + json.dumps(r_shp), flush=True)
        results.append(r_shp)

    summary = {
        "suite_wall_s": round(time.perf_counter() - t0, 2),
        "parity_sm90": parity_stats,
        "results": results,
    }
    print("A12_PARTC_SUMMARY " + json.dumps(summary), flush=True)
    if parity_err is not None:
        raise parity_err
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seq-len", type=int, default=32768)
    ap.add_argument("--shapes", default="130m,300m,520m,1.2b")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--pairs", type=int, default=2)
    args = ap.parse_args()
    shps = tuple(x.strip() for x in args.shapes.split(",") if x.strip())
    run_post_ddp_suite(args.ckpt_dir, device=args.device, seq_len=args.seq_len, shapes=shps, warmup=args.warmup, pairs=args.pairs)


if __name__ == "__main__":
    main()
