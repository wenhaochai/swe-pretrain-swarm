"""Step 3 audit for #8d35d18 on /data/train + /data/train/extra ONLY:
1. Exact v2 `inkling_attn_fused` (`_block_bounds` + `_far_index`) tile-pair and FA3 far-token audit on real padded extra windows (`stock_eos` vs `sparse_2048`).
2. 8-rank concurrent ABBA `StageLoader` + Python-GIL barrier step benchmark (`world=8, B=8, T=32768, n_workers=2, p_extra=0.30, max_queue=40`):
   - Primary clean transport test: `stock` threads vs `subproc` (`pad_mode='stock_eos'`, strict `allow_thread_fallback=False`).
   - Registered combined check: `stock` threads vs `subproc` (`pad_mode='sparse_2048'`, strict `allow_thread_fallback=False`).
"""
import glob
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

V2_DIR = Path("/opt/start/data_ref")
HERE = Path(__file__).resolve().parent
CAND_ES_PATH = HERE / "extra_stream.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read_loadavg() -> str:
    try:
        return Path("/proc/loadavg").read_text(encoding="utf-8").strip()
    except Exception:
        return "unknown"


def pop_blocking(stream, T: int, timeout_s: float = 45.0):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        w = stream.try_pop_window(T)
        if w is not None:
            return w
        time.sleep(0.005)
    raise TimeoutError(f"Timed out waiting for window T={T}: {stream.stats_str()}")


def build_fixture():
    if str(V2_DIR) not in sys.path:
        sys.path.insert(0, str(V2_DIR))
    tr = _load_module("v2_train_ref", V2_DIR / "train.py")
    mdl = _load_module("v2_model_ref", V2_DIR / "model.py")
    iaf = _load_module("v2_iaf_ref", V2_DIR / "inkling_attn_fused.py")
    es_stock = _load_module("es_stock", V2_DIR / "extra_stream.py")
    es_cand = _load_module("es_cand", CAND_ES_PATH)

    src_offs = np.load("/data/train/offsets.npy", allow_pickle=False)
    total_src_toks = int(src_offs[-1, 1])
    src_toks = np.memmap("/data/train/tokens.bin", dtype=np.uint32, mode="r", shape=(total_src_toks,))
    tok_json = mdl.resolve_tokenizer_path("/data/train")
    src_dec = tr.SourceDecoder(tok_json)

    disc = es_cand.auto_discover_subsets("/data/train")
    ctok = tr.fit_copy_tokenizer(
        src_toks,
        src_offs,
        src_dec,
        target_vocab=8192,
        fit_docs=96,
        seed=42,
        max_mb=6.0,
        tc_frac=0.10,
        extra_gz_paths=list(disc.get("paths", {}).values()),
    )
    tagger = tr.ToolArgsTokenTagger(ctok)
    return tr, mdl, iaf, es_stock, es_cand, ctok, tagger, disc


def _kernel_cost_for_ids(mdl, iaf, ids_1d: np.ndarray, eos_id: int, rel_ext: int = 1024):
    import torch

    T = int(len(ids_1d))
    cu_np, _, _, _ = mdl.doc_boundaries_and_pos_np(ids_1d[None, :], eos_id=eos_id)
    cu_t = torch.from_numpy(cu_np)
    doc_start, doc_end, _, _, _, _ = mdl.build_doc_meta(cu_t, T, 64, 0.0)

    # Band in v2 uses b_sliding=True, b_window=rel_ext=1024 on all 12 layers (FWD BM=64 BN=64; BWD BM=32 BN=64)
    kv_lo_fwd, _ = iaf._block_bounds(doc_start, doc_end, T, True, rel_ext, 64, 64)
    m0_fwd = torch.arange(0, T, 64, dtype=torch.int32)
    hi_fwd = torch.clamp(m0_fwd + 64, max=T)
    fwd_band_tiles = int(((hi_fwd - kv_lo_fwd + 63) // 64).clamp(min=0).sum().item())

    kv_lo_bwd, q_hi_bwd = iaf._block_bounds(doc_start, doc_end, T, True, rel_ext, 32, 64)
    m0_bwd = torch.arange(0, T, 32, dtype=torch.int32)
    hi_bwd = torch.clamp(m0_bwd + 32, max=T)
    bwd_dq_tiles = int(((hi_bwd - kv_lo_bwd + 63) // 64).clamp(min=0).sum().item())

    n0_bwd = torch.arange(0, T, 64, dtype=torch.int32)
    bwd_dkv_tiles = int(((q_hi_bwd - n0_bwd + 31) // 32).clamp(min=0).sum().item())

    far = iaf._far_index(doc_start, doc_end, rel_ext)
    if far is None:
        far_tot, far_cu_segs = 0, int(len(cu_np) - 1)
    else:
        idx_q, _, cu_f, _ = far
        far_tot = int(idx_q.numel())
        far_cu_segs = int(cu_f.numel() - 1)

    return {
        "cu_segs": int(len(cu_np) - 1),
        "fwd_band_tile_pairs": fwd_band_tiles,
        "bwd_dq_tile_pairs": bwd_dq_tiles,
        "bwd_dkv_tile_pairs": bwd_dkv_tiles,
        "far_fa3_tokens_per_full_layer": far_tot,
        "far_cu_f_segs": far_cu_segs,
    }


def run_kernel_tile_audit(mdl, iaf, es_stock, es_cand, ctok, tagger, disc):
    T = 32768
    s_stock = es_stock.ExtraWindowStream(
        train_dir="/data/train",
        ctok=ctok,
        tagger=tagger,
        rank=0,
        world=8,
        seed=12345,
        subsets="auto",
        discovered_info=disc,
        max_queue=40,
        target_T=T,
        n_workers=1,
    )
    s_sparse = es_cand.ExtraWindowStream(
        train_dir="/data/train",
        ctok=ctok,
        tagger=tagger,
        rank=0,
        world=8,
        seed=12345,
        subsets="auto",
        discovered_info=disc,
        max_queue=40,
        target_T=T,
        n_workers=1,
        backend="subproc",
        pad_mode="sparse_2048",
        allow_thread_fallback=False,
    )
    assert s_stock.start() and s_sparse.start()
    rows = []
    try:
        for wi in range(28):
            ids_s, _, elig_s = pop_blocking(s_stock, T)
            ids_sp, _, _ = pop_blocking(s_sparse, T)
            nz = np.flatnonzero(elig_s)
            real_end = int(nz[-1]) + 1 if len(nz) > 0 else 0
            if real_end < T:
                ks = _kernel_cost_for_ids(mdl, iaf, ids_s, ctok.eos_id, rel_ext=1024)
                ksp = _kernel_cost_for_ids(mdl, iaf, ids_sp, ctok.eos_id, rel_ext=1024)
                rows.append({
                    "win_idx": wi,
                    "real_end": real_end,
                    "pad_tokens": int(T - real_end),
                    "stock_eos": ks,
                    "sparse_2048": ksp,
                    "sparse_minus_stock_fwd_band_tiles": ksp["fwd_band_tile_pairs"] - ks["fwd_band_tile_pairs"],
                    "sparse_minus_stock_far_tokens": (
                        ksp["far_fa3_tokens_per_full_layer"] - ks["far_fa3_tokens_per_full_layer"]
                    ),
                })
    finally:
        s_stock.stop()
        s_sparse.stop()

    return {
        "n_padded_windows": len(rows),
        "mean_extra_fwd_band_tiles_per_layer_sparse2048": float(
            np.mean([r["sparse_minus_stock_fwd_band_tiles"] for r in rows])
        ),
        "mean_extra_fa3_tokens_per_full_layer_sparse2048": float(
            np.mean([r["sparse_minus_stock_far_tokens"] for r in rows])
        ),
        "windows": rows,
    }


def _rank_bench_worker(
    rank: int,
    world: int,
    mode: str,
    tok_state: dict,
    disc: dict,
    barrier,
    out_q,
    n_steps: int,
    seed: int,
):
    if str(V2_DIR) not in sys.path:
        sys.path.insert(0, str(V2_DIR))
    tr = _load_module("v2_train_w", V2_DIR / "train.py")
    mdl = _load_module("v2_model_w", V2_DIR / "model.py")
    es_mod = _load_module("es_w", (V2_DIR / "extra_stream.py") if mode == "stock" else CAND_ES_PATH)

    ctok = mdl.CopyTikTok(
        pat_str=tok_state["pat_str"],
        mergeable_ranks=tok_state["mergeable_ranks"],
        special_tokens=tok_state["special_tokens"],
        system_bodies=tok_state["system_bodies"],
        vocab_size=tok_state["vocab_size"],
        bos_id=tok_state["bos_id"],
        eos_id=tok_state["eos_id"],
    )
    tagger = tr.ToolArgsTokenTagger(ctok)

    T = 32768
    B = 8  # bl = B // world = 1 per rank (matches v2 production)
    rng_p = np.random.default_rng(900 + rank)
    n_prim_toks = T * 32
    toks = rng_p.integers(256, 4096, size=n_prim_toks, dtype=np.uint16)
    toks[4095::4096] = ctok.eos_id
    cats_mmap = rng_p.integers(0, 8, size=n_prim_toks, dtype=np.uint8)
    bins = [[(0, b * T, (b + 1) * T, 0)] for b in range(32)]
    shard_bounds = np.linspace(0, 32, 17, dtype=np.int64).tolist()
    bin_costs = np.ones(32, dtype=np.float64)
    epoch_cache = {(T, 0): (bins, shard_bounds, bin_costs)}

    def pack_fn(T_s, ep):
        return bins, shard_bounds, bin_costs

    kw = dict(
        train_dir="/data/train",
        ctok=ctok,
        tagger=tagger,
        rank=rank,
        world=world,
        seed=seed + 31337,
        subsets="auto",
        discovered_info=disc,
        max_queue=40,
        target_T=T,
        n_workers=2,
    )
    if mode == "subproc_stockpad":
        kw["backend"] = "subproc"
        kw["pad_mode"] = "stock_eos"
        kw["allow_thread_fallback"] = False
    elif mode == "subproc_sparse2048":
        kw["backend"] = "subproc"
        kw["pad_mode"] = "sparse_2048"
        kw["allow_thread_fallback"] = False
    elif mode != "stock":
        raise ValueError(f"Unknown mode: {mode}")

    es = es_mod.ExtraWindowStream(**kw)
    assert es.start()
    if mode != "stock":
        assert len(es._rings) == 2 and len(es._threads) == 0
        for r in es._rings:
            assert r["proc"].poll() is None and int(r["hdr"][8]) == 1 and int(r["hdr"][9]) > 0

    # In v2 production, ExtraWindowStream starts at step 0 with p_extra=0 during t_frac<0.25 and pre-fills its queue,
    # then runs at p_extra=0.30 in steady state where each popped window wakes a worker to refill.
    # Wait until at least 6 windows are ready on each rank (capped at 6s) so both arms enter p_extra=0.30 without artificial cold-start misses,
    # while keeping workers actively refilling throughout the benchmark.
    t_pre = time.perf_counter()
    while time.perf_counter() - t_pre < 6.0:
        if mode == "stock":
            ready_cnt = len(es._win_q)
        else:
            ready_cnt = sum(int(r["hdr"][0] - r["hdr"][1]) for r in es._rings)
        if ready_cnt >= 6:
            break
        time.sleep(0.01)

    es.set_prob(0.30)
    loader = tr.StageLoader(
        toks,
        cats_mmap,
        T,
        B,
        rank,
        world,
        seed + 1000,
        ctok.bos_id,
        ctok.eos_id,
        8,
        epoch_cache,
        pack_fn,
        start_ep=0,
        start_frac=0.0,
        extra_stream=es,
    )
    _ = loader.next(mdl.torch.device("cpu"))
    barrier.wait()

    t0 = time.perf_counter()
    py_disp_s = 0.0
    next_wait_s = 0.0
    cu_max = 0

    dispatch_tbl = {i: (i * 3 + 1, i & 7) for i in range(512)}
    acc = 0
    for _ in range(n_steps):
        tp0 = time.perf_counter()
        for _ in range(180):
            for _, (u, v) in dispatch_tbl.items():
                acc = (acc + u ^ v) & 0xFFFFFFFF
        tp1 = time.perf_counter()
        py_disp_s += tp1 - tp0

        tn0 = time.perf_counter()
        batch = loader.next(mdl.torch.device("cpu"))
        tn1 = time.perf_counter()
        next_wait_s += tn1 - tn0
        cu_max = max(cu_max, int(len(batch[1]) - 1))
        barrier.wait()

    wall_s = time.perf_counter() - t0
    if mode != "stock":
        es._sync_subproc_telemetry()
        live_children = sum(1 for r in es._rings if r["proc"].poll() is None and int(r["hdr"][9]) > 0)
    else:
        live_children = 0
    loader.stop()
    es.stop()
    out_q.put({
        "rank": rank,
        "wall_s": wall_s,
        "step_ms": (wall_s * 1000.0) / n_steps,
        "py_disp_ms": (py_disp_s * 1000.0) / n_steps,
        "loader_next_ms": (next_wait_s * 1000.0) / n_steps,
        "wins_popped": int(es.wins_popped),
        "wins_missed": int(es.wins_missed),
        "wins_produced": int(es.wins_produced),
        "live_children": int(live_children),
        "cu_max": int(cu_max),
        "acc": int(acc),
    })


def run_one_8rank_trial(mode: str, tok_state: dict, disc: dict, n_steps: int, seed: int):
    ctx = mp.get_context("spawn")
    world = 8
    barrier = ctx.Barrier(world)
    out_q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_rank_bench_worker,
            args=(r, world, mode, tok_state, disc, barrier, out_q, n_steps, seed),
        )
        for r in range(world)
    ]
    for p in procs:
        p.start()
    rows = []
    t_wait = time.perf_counter()
    while len(rows) < world:
        try:
            rows.append(out_q.get(timeout=0.25))
        except Exception:
            bad = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
            if bad:
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                raise RuntimeError(f"Rank worker failed early: {bad}")
            if time.perf_counter() - t_wait > 240.0:
                raise TimeoutError("Timed out waiting for rank benchmark workers")
    for p in procs:
        p.join(timeout=15.0)
        assert p.exitcode == 0, f"Rank process failed with {p.exitcode}"
    rows.sort(key=lambda d: d["rank"])
    if mode != "stock":
        assert all(r["live_children"] == 2 and r["wins_produced"] > 0 for r in rows), f"Subproc liveness check failed: {rows}"
    return {
        "mode": mode,
        "seed": seed,
        "barrier_step_ms": float(max(r["step_ms"] for r in rows)),
        "mean_py_disp_ms": float(np.mean([r["py_disp_ms"] for r in rows])),
        "max_py_disp_ms": float(max(r["py_disp_ms"] for r in rows)),
        "max_loader_next_ms": float(max(r["loader_next_ms"] for r in rows)),
        "total_popped": int(sum(r["wins_popped"] for r in rows)),
        "total_missed": int(sum(r["wins_missed"] for r in rows)),
        "total_produced": int(sum(r["wins_produced"] for r in rows)),
        "global_cu_max": int(max(r["cu_max"] for r in rows)),
    }


def run_abba_suite(cand_mode: str, seeds: tuple, tok_state: dict, disc: dict, n_steps: int):
    pairs = []
    for pair_idx, seed in enumerate(seeds):
        load_before = _read_loadavg()
        order = ("stock", cand_mode) if (pair_idx % 2 == 0) else (cand_mode, "stock")
        res = {}
        for m in order:
            res[m] = run_one_8rank_trial(m, tok_state, disc, n_steps=n_steps, seed=seed)
            print(f"[{cand_mode}] PAIR {pair_idx} {m}:", json.dumps(res[m]), flush=True)
        load_after = _read_loadavg()
        pairs.append({
            "pair": pair_idx,
            "seed": seed,
            "order": list(order),
            "loadavg_before": load_before,
            "loadavg_after": load_after,
            "stock": res["stock"],
            "cand": res[cand_mode],
            "cand_over_stock_step_ratio": res[cand_mode]["barrier_step_ms"] / max(1e-9, res["stock"]["barrier_step_ms"]),
            "step_ms_saved": res["stock"]["barrier_step_ms"] - res[cand_mode]["barrier_step_ms"],
            "py_disp_ms_saved": res["stock"]["mean_py_disp_ms"] - res[cand_mode]["mean_py_disp_ms"],
            "miss_delta": res[cand_mode]["total_missed"] - res["stock"]["total_missed"],
        })
    return {
        "cand_mode": cand_mode,
        "n_pairs": len(pairs),
        "n_steps": n_steps,
        "p_extra": 0.30,
        "n_workers": 2,
        "T": 32768,
        "won_all_pairs": all(p["cand"]["barrier_step_ms"] < p["stock"]["barrier_step_ms"] for p in pairs),
        "no_extra_misses_all_pairs": all(p["cand"]["total_missed"] <= p["stock"]["total_missed"] for p in pairs),
        "median_cand_over_stock_ratio": float(np.median([p["cand_over_stock_step_ratio"] for p in pairs])),
        "median_step_ms_saved": float(np.median([p["step_ms_saved"] for p in pairs])),
        "median_py_disp_ms_saved": float(np.median([p["py_disp_ms_saved"] for p in pairs])),
        "pairs": pairs,
    }


def main():
    tr, mdl, iaf, es_stock, es_cand, ctok, tagger, disc = build_fixture()
    kernel_audit = run_kernel_tile_audit(mdl, iaf, es_stock, es_cand, ctok, tagger, disc)
    print("KERNEL_TILE_AUDIT:", json.dumps({k: v for k, v in kernel_audit.items() if k != "windows"}), flush=True)

    tok_state = {
        "pat_str": ctok.pat_str,
        "mergeable_ranks": ctok.mergeable_ranks,
        "special_tokens": ctok.special_tokens,
        "system_bodies": ctok.system_bodies,
        "vocab_size": ctok.vocab_size,
        "bos_id": ctok.bos_id,
        "eos_id": ctok.eos_id,
    }

    transport_abba = run_abba_suite("subproc_stockpad", (101, 202, 303, 404), tok_state, disc, n_steps=56)
    sparse_abba = run_abba_suite("subproc_sparse2048", (505, 606), tok_state, disc, n_steps=56)
    shm_leftover = glob.glob("/dev/shm/nanotb_ex*_*")

    out = {
        "claim": "8d35d18",
        "phase": "kernel_tile_and_8rank_abba",
        "official": False,
        "cpu_only_note": "Local CPU/StageLoader/GIL benchmark on shared host; does not measure H100 training throughput.",
        "kernel_tile_audit": kernel_audit,
        "transport_only_abba_4pairs": transport_abba,
        "sparse2048_abba_2pairs": sparse_abba,
        "shm_leftover_count": len(shm_leftover),
    }
    out_path = HERE / "abba_attempt.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("DONE_SUMMARY:", json.dumps({
        "transport_won_all": transport_abba["won_all_pairs"],
        "transport_no_extra_misses": transport_abba["no_extra_misses_all_pairs"],
        "transport_median_ratio": transport_abba["median_cand_over_stock_ratio"],
        "transport_median_py_disp_saved_ms": transport_abba["median_py_disp_ms_saved"],
        "sparse_won_all": sparse_abba["won_all_pairs"],
        "sparse_no_extra_misses": sparse_abba["no_extra_misses_all_pairs"],
        "sparse_median_ratio": sparse_abba["median_cand_over_stock_ratio"],
    }), flush=True)


if __name__ == "__main__":
    main()
