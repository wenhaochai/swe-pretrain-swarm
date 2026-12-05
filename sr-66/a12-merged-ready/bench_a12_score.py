"""Area A12 Shared 4-Shape Scoring Benchmark & Exactness Verifier (`#e365436 [KERNEL][A12] plan`).

Benchmarks `v1_130m + G1` baseline scoring vs Area A12 scoring under the exact `nanotb.score` /
`nanotb.bpb` call contract across all four main-line ladder shapes (`130m`, `300m`, `520m`, `1.2b`)
at a `32,768`-token window, verifying `0.0` difference on `M.logits(ids).float()`.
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

import a12_score_lifecycle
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


M_MOD = _load_fresh_score_model_module()

try:
    import a12_infer_attn as A12_ATTN
except ImportError:
    A12_ATTN = None

try:
    import a12_infer_trunk as A12_TRUNK
except ImportError:
    A12_TRUNK = None


def _set_a12_bc_enabled(enabled: bool):
    if A12_ATTN is not None:
        A12_ATTN.ENABLE_A12_PARTB = bool(enabled)
    if A12_TRUNK is not None:
        A12_TRUNK.set_infer_trunk_enabled(bool(enabled))


def _reset_worker_attn_state():
    IAF._GL_STATE.clear()
    IAF._BOUNDS_OWNER = (None, -1)
    IAF._BOUNDS_CACHE.clear()
    IAF._FAR_OWNER = (None, -1, -1, -1)
    IAF._FAR_CACHE = None

LADDER_SHAPES = {
    "130m": dict(layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64, seq_len=32768),
    "300m": dict(layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64, seq_len=32768),
    "520m": dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64, seq_len=32768),
    "1.2b": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, seq_len=32768),
}


def _sync(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _ensure_eager_model_fns():
    """Reload `M_MOD` by path without `sys.modules` registration so `model.py` matches `nanotb.score.load_model`."""
    global M_MOD
    M_MOD = _load_fresh_score_model_module()


def _chunked_mean_nll_bpt(logits_1tv: torch.Tensor, target_1d: torch.Tensor, chunk: int = 4096) -> float:
    T_tgt = int(target_1d.numel())
    total_nll = 0.0
    for i in range(0, T_tgt, chunk):
        j = min(T_tgt, i + chunk)
        lg = logits_1tv[0, i:j].float()
        total_nll += float(F.cross_entropy(lg, target_1d[i:j], reduction="sum").item())
    return (total_nll / max(1, T_tgt)) / math.log(2.0)


def _v1_epilogue(h: torch.Tensor, W_f32_or_bf16: torch.Tensor, B: int, T: int) -> torch.Tensor:
    W = W_f32_or_bf16.to(h.dtype).contiguous()
    V = int(W.shape[0])
    out = torch.empty((B * T, V), dtype=torch.float32, device=h.device)
    for i in range(0, B * T, 4096):
        out[i : i + 4096] = F.linear(h[i : i + 4096], W).float()
    return out.view(B, T, V)


@torch.no_grad()
def _v1_logits_one(mdl: nn.Module, ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    _set_a12_bc_enabled(False)
    try:
        B, T = ids.shape
        cu, mx = M_MOD.doc_boundaries(ids, eos_id=eos_id)
        h = mdl.hidden(ids.reshape(-1), cu, mx, num_passes=None)
        W = mdl.lm_head.weight.to(h.dtype).contiguous()
        return _v1_epilogue(h, W, B, T)
    finally:
        _set_a12_bc_enabled(True)


def _a12_logits_one(mdl: nn.Module, ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    _set_a12_bc_enabled(True)
    with torch.inference_mode():
        B, T = ids.shape
        cu, mx = M_MOD.doc_boundaries(ids, eos_id=eos_id)
        h = mdl.hidden(ids.reshape(-1), cu, mx, num_passes=None)
        W = mdl.lm_head.weight
        if W.dtype != h.dtype or not W.is_contiguous():
            W = W.to(h.dtype).contiguous()
        return a12_score_lifecycle.linear_logits_epilogue(h, W, B, T)


def _build_window_ids(seq_len: int, vocab: int, eos_id: int, dev: torch.device, single_doc: bool = True) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(20261204)
    ids = torch.randint(0, vocab - 16, (1, seq_len), generator=g, dtype=torch.long)
    ids[ids == int(eos_id)] = 0
    if not single_doc:
        for pos in (6144, 15360, 25600):
            if pos < seq_len:
                ids[0, pos] = int(eos_id)
    return ids.to(dev)


def bench_checkpoint_ab(out_dir: str, device: str = "cuda:0", warmup: int = 2, reps: int = 4) -> dict:
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    m_cfg = cfg["model"]
    seq_len = int(m_cfg.get("seq_len", 32768))
    vocab = int(m_cfg.get("vocab", 32768))
    eos_id = int(m_cfg.get("eos_id", M_MOD.EOS_ID))
    ctok_path = os.path.join(out_dir, "custom_tok.json")
    model_pt = os.path.join(out_dir, "model.pt")
    ids = _build_window_ids(seq_len, vocab, eos_id, dev)

    # 1. Baseline v1+G1 lifecycle & window benchmark
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    t0 = time.perf_counter()
    if os.path.isfile(ctok_path):
        _ = M_MOD.CopyTikTok._load_uncached(ctok_path)
    with torch.device("meta"):
        m_tok_v1 = M_MOD.Inkling2Mini(m_cfg)
    sd_tok = torch.load(model_pt, map_location=dev, weights_only=True)
    m_tok_v1.load_state_dict(sd_tok, strict=True, assign=True)
    m_tok_v1.eval()
    _sync(dev)
    v1_mtok_ms = (time.perf_counter() - t0) * 1000.0
    del m_tok_v1, sd_tok
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    _sync(dev)
    t0 = time.perf_counter()
    if os.path.isfile(ctok_path):
        _ = M_MOD.CopyTikTok._load_uncached(ctok_path)
    with torch.device("meta"):
        m_v1 = M_MOD.Inkling2Mini(m_cfg)
    sd_v1 = torch.load(model_pt, map_location=dev, weights_only=True)
    m_v1.load_state_dict(sd_v1, strict=True, assign=True)
    m_v1.eval()
    _sync(dev)
    v1_mload_ms = (time.perf_counter() - t0) * 1000.0
    del sd_v1
    v1_res_mb = (torch.cuda.memory_allocated(dev) / (2 ** 20)) if dev.type == "cuda" else 0.0

    _reset_worker_attn_state()
    if dev.type == "cuda":
        _ = _v1_logits_one(m_v1, ids[:, :32], eos_id)
    for _ in range(warmup):
        out_w = _v1_logits_one(m_v1, ids, eos_id)
        del out_w
    _sync(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    v1_times = []
    for _ in range(reps):
        _sync(dev)
        t_w = time.perf_counter()
        out_w = _v1_logits_one(m_v1, ids, eos_id)
        _sync(dev)
        v1_times.append((time.perf_counter() - t_w) * 1000.0)
        del out_w
    v1_peak_mb = (torch.cuda.max_memory_allocated(dev) / (2 ** 20)) if dev.type == "cuda" else 0.0

    # Measure isolated epilogue on v1 vs A12 and retain reference slice for exactness check
    _set_a12_bc_enabled(False)
    try:
        with torch.no_grad():
            cu, mx = M_MOD.doc_boundaries(ids, eos_id=eos_id)
            h_ref = m_v1.hidden(ids.reshape(-1), cu, mx, num_passes=None)
            _sync(dev)
            t_ep = time.perf_counter()
            full_ref = _v1_epilogue(h_ref, m_v1.lm_head.weight, 1, seq_len)
            _sync(dev)
            v1_epi_ms = (time.perf_counter() - t_ep) * 1000.0
            ref_bpt = _chunked_mean_nll_bpt(full_ref[:, :-1], ids[0, 1:])
            ref_sub = full_ref[0, ::8].clone()
            del full_ref, h_ref
    finally:
        _set_a12_bc_enabled(True)
    del m_v1
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 2. A12 Part A lifecycle & window benchmark
    a12_score_lifecycle._CTOK_CACHE.clear()
    _sync(dev)
    t0 = time.perf_counter()
    M_tok_a12 = M_MOD.load(out_dir, dev)
    M_tok_a12.eval()
    _sync(dev)
    a12_mtok_ms = (time.perf_counter() - t0) * 1000.0
    a12_mtok_hbm_mb = (torch.cuda.memory_allocated(dev) / (2 ** 20)) if dev.type == "cuda" else 0.0
    del M_tok_a12

    _sync(dev)
    t0 = time.perf_counter()
    M_a12 = M_MOD.load(out_dir, dev)
    M_a12.eval()
    M_a12._ensure_models()
    _sync(dev)
    a12_mload_ms = (time.perf_counter() - t0) * 1000.0
    a12_res_mb = (torch.cuda.memory_allocated(dev) / (2 ** 20)) if dev.type == "cuda" else 0.0

    with torch.no_grad():
        for _ in range(warmup):
            out_w = M_a12.logits(ids)
            del out_w
        _sync(dev)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        a12_times = []
        for _ in range(reps):
            _sync(dev)
            t_w = time.perf_counter()
            out_w = M_a12.logits(ids)
            _sync(dev)
            a12_times.append((time.perf_counter() - t_w) * 1000.0)
            del out_w
        a12_peak_mb = (torch.cuda.max_memory_allocated(dev) / (2 ** 20)) if dev.type == "cuda" else 0.0

        with torch.inference_mode():
            cu, mx = M_MOD.doc_boundaries(ids, eos_id=eos_id)
            h_a12 = M_a12._models[0].hidden(ids.reshape(-1), cu, mx, num_passes=None)
            W_a12 = M_a12._get_head_weight(0, h_a12.dtype)
            _sync(dev)
            t_ep = time.perf_counter()
            full_a12 = a12_score_lifecycle.linear_logits_epilogue(h_a12, W_a12, 1, seq_len)
            _sync(dev)
            a12_epi_ms = (time.perf_counter() - t_ep) * 1000.0
            a12_bpt = _chunked_mean_nll_bpt(full_a12[:, :-1], ids[0, 1:])
            bpt_abs_diff = abs(a12_bpt - ref_bpt)
            max_abs_diff = float((full_a12[0, ::8].float() - ref_sub).abs().max().item())
            del full_a12, h_a12

    del M_a12, ref_sub, ids
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    v1_win_ms = statistics.median(v1_times)
    a12_win_ms = statistics.median(a12_times)
    # 3 load_model calls per worker (`M_tok`, `M`, `M_ref`) + ~80 32K windows per worker on Dev
    v1_est_s = (v1_mtok_ms + 2.0 * v1_mload_ms + 80.0 * v1_win_ms) / 1000.0
    a12_est_s = (a12_mtok_ms + 2.0 * a12_mload_ms + 80.0 * a12_win_ms) / 1000.0
    return {
        "shape": "ckpt_130m",
        "max_abs_diff": max_abs_diff,
        "bpt_abs_diff": bpt_abs_diff,
        "mtok_load_ms": [round(v1_mtok_ms, 2), round(a12_mtok_ms, 2)],
        "mtok_hbm_mb": round(a12_mtok_hbm_mb, 2),
        "mload_ms": [round(v1_mload_ms, 2), round(a12_mload_ms, 2)],
        "resident_hbm_mb": [round(v1_res_mb, 1), round(a12_res_mb, 1)],
        "peak_hbm_mb": [round(v1_peak_mb, 1), round(a12_peak_mb, 1)],
        "epilogue_ms": [round(v1_epi_ms, 2), round(a12_epi_ms, 2)],
        "window_32k_ms": [round(v1_win_ms, 2), round(a12_win_ms, 2)],
        "est_80win_worker_s": [round(v1_est_s, 3), round(a12_est_s, 3)],
        "speedup_80win": round(v1_est_s / max(1e-6, a12_est_s), 4),
    }


def bench_synthetic_shape_ab(shape_name: str, device: str = "cuda:0", warmup: int = 2, reps: int = 3) -> dict:
    dev = torch.device(device)
    cfg = dict(M_MOD.CONFIG)
    cfg.update(LADDER_SHAPES[shape_name])
    seq_len = int(cfg["seq_len"])
    vocab = int(cfg["vocab"])
    eos_id = int(cfg["eos_id"])
    ids = _build_window_ids(seq_len, vocab, eos_id, dev)

    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    with torch.inference_mode(False), torch.no_grad():
        with torch.device("meta"):
            mdl = M_MOD.Inkling2Mini(cfg)
        gen = torch.Generator(device=dev).manual_seed(1234)
        sd_init = {}
        for k, p in mdl.state_dict().items():
            if p.is_floating_point():
                if p.ndim == 1 and ("norm" in k or "scale" in k):
                    sd_init[k] = torch.ones(p.shape, dtype=torch.float32, device=dev)
                else:
                    sd_init[k] = torch.randn(p.shape, generator=gen, dtype=torch.float32, device=dev) * 0.02
            else:
                sd_init[k] = torch.zeros(p.shape, dtype=p.dtype, device=dev)
        mdl.load_state_dict(sd_init, strict=True, assign=True)
        del sd_init
        mdl.eval()

    v1_res_mb = (torch.cuda.memory_allocated(dev) / (2 ** 20)) if dev.type == "cuda" else 0.0
    _reset_worker_attn_state()
    if dev.type == "cuda":
        _ = _v1_logits_one(mdl, ids[:, :32], eos_id)
    for _ in range(warmup):
        out_w = _v1_logits_one(mdl, ids, eos_id)
        del out_w
    _sync(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    v1_times = []
    ref_sub = None
    ref_bpt = 0.0
    for idx in range(reps):
        _sync(dev)
        t_w = time.perf_counter()
        out_w = _v1_logits_one(mdl, ids, eos_id)
        _sync(dev)
        v1_times.append((time.perf_counter() - t_w) * 1000.0)
        if idx == 0:
            ref_bpt = _chunked_mean_nll_bpt(out_w[:, :-1], ids[0, 1:])
            ref_sub = out_w[0, ::16].clone()
        del out_w
    v1_peak_mb = (torch.cuda.max_memory_allocated(dev) / (2 ** 20)) if dev.type == "cuda" else 0.0

    # Convert exclusively-bf16-consumed trunk weights in-place on GPU (exact Part A load transform)
    if dev.type == "cuda":
        with torch.inference_mode(False), torch.no_grad():
            sd = mdl.state_dict()
            for k, v in list(sd.items()):
                if v.is_floating_point() and v.dtype == torch.float32 and a12_score_lifecycle.is_cuda_bf16_precast_key(k, False):
                    sd[k] = v.to(torch.bfloat16)
            mdl.load_state_dict(sd, strict=True, assign=True)
            del sd
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    a12_res_mb = (torch.cuda.memory_allocated(dev) / (2 ** 20)) if dev.type == "cuda" else 0.0

    with torch.no_grad():
        for _ in range(warmup):
            out_w = _a12_logits_one(mdl, ids, eos_id)
            del out_w
        _sync(dev)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        a12_times = []
        max_abs_diff = 0.0
        bpt_abs_diff = 0.0
        for idx in range(reps):
            _sync(dev)
            t_w = time.perf_counter()
            out_w = _a12_logits_one(mdl, ids, eos_id)
            _sync(dev)
            a12_times.append((time.perf_counter() - t_w) * 1000.0)
            if idx == 0 and ref_sub is not None:
                bpt_abs_diff = abs(_chunked_mean_nll_bpt(out_w[:, :-1], ids[0, 1:]) - ref_bpt)
                max_abs_diff = float((out_w[0, ::16].float() - ref_sub).abs().max().item())
            del out_w
        a12_peak_mb = (torch.cuda.max_memory_allocated(dev) / (2 ** 20)) if dev.type == "cuda" else 0.0

    del mdl, ref_sub, ids
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    v1_win_ms = statistics.median(v1_times)
    a12_win_ms = statistics.median(a12_times)
    return {
        "shape": shape_name,
        "max_abs_diff": max_abs_diff,
        "bpt_abs_diff": bpt_abs_diff,
        "resident_hbm_mb": [round(v1_res_mb, 1), round(a12_res_mb, 1)],
        "peak_hbm_mb": [round(v1_peak_mb, 1), round(a12_peak_mb, 1)],
        "window_32k_ms": [round(v1_win_ms, 2), round(a12_win_ms, 2)],
        "win_speedup": round(v1_win_ms / max(1e-6, a12_win_ms), 4),
    }


def run_smoke_ab_bench(out_dir: str, device: str = "cuda:0", t_proc0: float | None = None) -> dict:
    """Run compact post-DDP Rank-0 A/B benchmark across saved 130m ckpt + 300m/520m/1.2b shapes."""
    _ensure_eager_model_fns()
    t0 = time.perf_counter()
    results = [bench_checkpoint_ab(out_dir, device=device, warmup=1, reps=3)]
    for shp in ("300m", "520m", "1.2b"):
        if t_proc0 is not None and (time.perf_counter() - t_proc0) > 385.0:
            break
        results.append(bench_synthetic_shape_ab(shp, device=device, warmup=1, reps=2))
    summary = {
        "bench_wall_s": round(time.perf_counter() - t0, 2),
        "results": results,
    }
    print("A12_SMOKE_BENCH " + json.dumps(summary), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=None, help="Optional saved checkpoint dir to benchmark")
    ap.add_argument("--shapes", default="130m,300m,520m,1.2b", help="Comma-separated ladder shapes")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--reps", type=int, default=4)
    args = ap.parse_args()

    out = []
    if args.ckpt_dir:
        out.append(bench_checkpoint_ab(args.ckpt_dir, device=args.device, warmup=args.warmup, reps=args.reps))
    for s in [x.strip() for x in args.shapes.split(",") if x.strip()]:
        out.append(bench_synthetic_shape_ab(s, device=args.device, warmup=args.warmup, reps=args.reps))
    print(json.dumps({"results": out}, indent=2), flush=True)


if __name__ == "__main__":
    main()
