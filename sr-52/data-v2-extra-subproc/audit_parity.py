"""Step 1-2 deterministic audit for #8d35d18 on /data/train + /data/train/extra ONLY.

Separates:
1. Subprocess SPSC ring transport parity (`pad_mode='stock_eos'` vs stock threads, `n_workers=1`).
2. Sparse tail padding (`pad_mode='sparse_2048'` vs stock EOS-fill): active target/mask parity vs raw masked target IDs + `cu_seqlens` segment counts.
3. Live `set_target_T(16384 -> 32768)` transition, child process liveness, and `/dev/shm` zero-leak verification.
"""
import glob
import importlib.util
import json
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
    return tr, mdl, es_stock, es_cand, ctok, tagger, disc


def main():
    tr, mdl, es_stock, es_cand, ctok, tagger, disc = build_fixture()
    T = 32768
    n_wins = 32
    pid = os.getpid()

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
    s_sub_stockpad = es_cand.ExtraWindowStream(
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
        pad_mode="stock_eos",
        allow_thread_fallback=False,
    )
    s_sub_sparsepad = es_cand.ExtraWindowStream(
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

    assert s_stock.start()
    assert s_sub_stockpad.start()
    assert s_sub_sparsepad.start()

    for name, s in (("sub_stockpad", s_sub_stockpad), ("sub_sparsepad", s_sub_sparsepad)):
        assert len(s._rings) == 1 and len(s._threads) == 0, f"{name} did not use subproc ring"
        r0 = s._rings[0]
        assert r0["proc"].poll() is None, f"{name} child exited early"
        assert int(r0["hdr"][8]) == 1 and int(r0["hdr"][9]) > 0, f"{name} child readiness/pid invalid"

    # Unlinked-while-open check: no /dev/shm paths should remain visible even while running
    shm_visible_running = glob.glob(f"/dev/shm/nanotb_ex*_{pid}_*")

    transport_eq = {
        "ids_all": 0,
        "cats_all": 0,
        "elig_all": 0,
        "valid_all": 0,
        "cat_tgt_all": 0,
        "active_tgt_valid": 0,
        "raw_tgt_all": 0,
    }
    sparse_eq = {
        "ids_nonpad_prefix": 0,
        "ids_all": 0,
        "cats_all": 0,
        "elig_all": 0,
        "valid_all": 0,
        "cat_tgt_all": 0,
        "active_tgt_valid": 0,
        "raw_tgt_all": 0,
    }
    padded_details = []
    stock_cu_all = []
    sparse_cu_all = []

    try:
        for wi in range(n_wins):
            ids_s, cats_s, elig_s = pop_blocking(s_stock, T)
            ids_tr, cats_tr, elig_tr = pop_blocking(s_sub_stockpad, T)
            ids_sp, cats_sp, elig_sp = pop_blocking(s_sub_sparsepad, T)

            tgt_s, ct_s, val_s = tr.build_dense_targets(
                ids_s[None, :], cats_s[None, :], elig_s[None, :], ctok.eos_id
            )
            tgt_tr, ct_tr, val_tr = tr.build_dense_targets(
                ids_tr[None, :], cats_tr[None, :], elig_tr[None, :], ctok.eos_id
            )
            tgt_sp, ct_sp, val_sp = tr.build_dense_targets(
                ids_sp[None, :], cats_sp[None, :], elig_sp[None, :], ctok.eos_id
            )

            # 1. Transport-only checks (subproc + stock_eos vs stock threads)
            transport_eq["ids_all"] += int(np.array_equal(ids_s, ids_tr))
            transport_eq["cats_all"] += int(np.array_equal(cats_s, cats_tr))
            transport_eq["elig_all"] += int(np.array_equal(elig_s, elig_tr))
            transport_eq["valid_all"] += int(np.array_equal(val_s, val_tr))
            transport_eq["cat_tgt_all"] += int(np.array_equal(ct_s, ct_tr))
            transport_eq["active_tgt_valid"] += int(np.array_equal(tgt_s[val_s], tgt_tr[val_tr]))
            transport_eq["raw_tgt_all"] += int(np.array_equal(tgt_s, tgt_tr))

            # 2. Sparse-padding checks (subproc + sparse_2048 vs stock threads)
            nz = np.flatnonzero(elig_s)
            real_end = int(nz[-1]) + 1 if len(nz) > 0 else 0
            sparse_eq["ids_nonpad_prefix"] += int(np.array_equal(ids_s[:real_end], ids_sp[:real_end]))
            sparse_eq["ids_all"] += int(np.array_equal(ids_s, ids_sp))
            sparse_eq["cats_all"] += int(np.array_equal(cats_s, cats_sp))
            sparse_eq["elig_all"] += int(np.array_equal(elig_s, elig_sp))
            sparse_eq["valid_all"] += int(np.array_equal(val_s, val_sp))
            sparse_eq["cat_tgt_all"] += int(np.array_equal(ct_s, ct_sp))
            sparse_eq["active_tgt_valid"] += int(np.array_equal(tgt_s[val_s], tgt_sp[val_sp]))
            sparse_eq["raw_tgt_all"] += int(np.array_equal(tgt_s, tgt_sp))

            cu_s, _, _, _ = mdl.doc_boundaries_and_pos_np(ids_s[None, :], eos_id=ctok.eos_id)
            cu_sp, _, _, _ = mdl.doc_boundaries_and_pos_np(ids_sp[None, :], eos_id=ctok.eos_id)
            ns = int(len(cu_s) - 1)
            nsp = int(len(cu_sp) - 1)
            stock_cu_all.append(ns)
            sparse_cu_all.append(nsp)
            if real_end < T:
                padded_details.append({
                    "win_idx": wi,
                    "real_end": real_end,
                    "pad_tokens": int(T - real_end),
                    "stock_cu_segs": ns,
                    "sparse_cu_segs": nsp,
                    "raw_tgt_equal": bool(np.array_equal(tgt_s, tgt_sp)),
                    "masked_tgt_diff_count": int(np.sum(tgt_s[~val_s] != tgt_sp[~val_sp])),
                })

        child_pids = [int(s_sub_stockpad._rings[0]["hdr"][9]), int(s_sub_sparsepad._rings[0]["hdr"][9])]
        sub_stats = {
            "stock": s_stock.stats_str(),
            "sub_stockpad": s_sub_stockpad.stats_str(),
            "sub_sparsepad": s_sub_sparsepad.stats_str(),
            "child_pids": child_pids,
        }
    finally:
        s_stock.stop()
        s_sub_stockpad.stop()
        s_sub_sparsepad.stop()

    # 3. Live set_target_T(16384 -> 32768) transition with n_workers=2 and strict no-fallback
    s_trans = es_cand.ExtraWindowStream(
        train_dir="/data/train",
        ctok=ctok,
        tagger=tagger,
        rank=1,
        world=8,
        seed=54321,
        subsets="auto",
        discovered_info=disc,
        max_queue=24,
        target_T=16384,
        n_workers=2,
        backend="subproc",
        pad_mode="sparse_2048",
        allow_thread_fallback=False,
    )
    assert s_trans.start()
    assert len(s_trans._rings) == 2 and len(s_trans._threads) == 0
    trans_pids = [int(r["hdr"][9]) for r in s_trans._rings]
    w16 = pop_blocking(s_trans, 16384)
    assert len(w16[0]) == 16384
    s_trans.set_target_T(32768)
    w32_shapes = []
    for _ in range(4):
        w32 = pop_blocking(s_trans, 32768)
        w32_shapes.append(int(len(w32[0])))
        assert len(w32[0]) == 32768
    trans_procs = [r["proc"] for r in s_trans._rings]
    s_trans.stop()
    all_reaped = all(p.poll() is not None for p in trans_procs)
    shm_leaked_after = glob.glob(f"/dev/shm/nanotb_ex*_{pid}_*")

    n_pad = len(padded_details)
    stock_pad_max = max((d["stock_cu_segs"] for d in padded_details), default=0)
    sparse_pad_max = max((d["sparse_cu_segs"] for d in padded_details), default=0)
    stock_pad_mean = float(np.mean([d["stock_cu_segs"] for d in padded_details])) if n_pad else 0.0
    sparse_pad_mean = float(np.mean([d["sparse_cu_segs"] for d in padded_details])) if n_pad else 0.0

    report = {
        "claim": "8d35d18",
        "phase": "deterministic_parity_and_cu_seqlens",
        "official": False,
        "n_windows": n_wins,
        "T": T,
        "transport_stockpad_vs_stock_equal_windows": transport_eq,
        "transport_literal_100pct_all_arrays": all(v == n_wins for v in transport_eq.values()),
        "sparsepad_vs_stock_equal_windows": sparse_eq,
        "sparsepad_active_target_mask_cat_100pct": (
            sparse_eq["valid_all"] == n_wins
            and sparse_eq["cat_tgt_all"] == n_wins
            and sparse_eq["active_tgt_valid"] == n_wins
            and sparse_eq["ids_nonpad_prefix"] == n_wins
        ),
        "sparsepad_literal_raw_tgt_all_positions_100pct": sparse_eq["raw_tgt_all"] == n_wins,
        "n_padded_windows": n_pad,
        "stock_padded_cu_segs_max": int(stock_pad_max),
        "sparse_padded_cu_segs_max": int(sparse_pad_max),
        "padded_max_cu_reduction_ratio": (
            float(stock_pad_max) / max(1.0, float(sparse_pad_max)) if n_pad else None
        ),
        "stock_padded_cu_segs_mean": stock_pad_mean,
        "sparse_padded_cu_segs_mean": sparse_pad_mean,
        "stock_all_cu_segs_max": int(max(stock_cu_all)),
        "sparse_all_cu_segs_max": int(max(sparse_cu_all)),
        "padded_windows": padded_details,
        "transition_test": {
            "n_rings": 2,
            "child_pids": trans_pids,
            "w16_len": int(len(w16[0])),
            "post_transition_w32_lens": w32_shapes,
            "all_children_reaped": bool(all_reaped),
        },
        "shm_visible_while_running": len(shm_visible_running),
        "shm_leaked_after_stop": len(shm_leaked_after),
        "stream_stats": sub_stats,
    }
    out_path = HERE / "parity_attempt.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
