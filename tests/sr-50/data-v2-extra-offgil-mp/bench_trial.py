"""Single-process trial for ExtraWindowStream (inproc) vs OffGILExtraWindowStream (offgil)."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np

HERE = Path(__file__).resolve().parent
RUNTIME = Path("/opt/start/data_ref")

PINS = {
    "train.py": "468cad8f85f04e5fd7aa5982c8df2695d2ca933d5b627c564c69afe6383a7b95",
    "model.py": "45ddb48bb88df1936218d9837157cab838a7b3ec556167609c84c1a614cb10fd",
    "extra_stream.py": "afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0",
}


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _child_cpu_s() -> float:
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(ru.ru_utime + ru.ru_stime)


def _host_dispatch_probe(seed_val: int) -> int:
    # Deterministic pure-Python host-dispatch work (~2000 ops, ~50-80 us uncontended)
    # sensitive to GIL acquisition latency when background Python threads contend.
    acc = seed_val & 0xFFFFFFFF
    for j in range(2000):
        acc = ((acc * 1664525) + 1013904223 + j) & 0xFFFFFFFF
    return acc


def main():
    mode, rank_s, tok_path_s, out_path_s = sys.argv[1:5]
    assert mode in ("inproc", "offgil"), f"unexpected mode: {mode}"
    rank = int(rank_s)
    tok_path = Path(tok_path_s)
    out_path = Path(out_path_s)

    for fn, expected in PINS.items():
        actual = _sha256_bytes((RUNTIME / fn).read_bytes())
        assert actual == expected, f"pin mismatch for {fn}: {actual}"
    assert _sha256_bytes(tok_path.read_bytes()) == "2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937"

    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(RUNTIME))
    import extra_stream as es
    import offgil_stream as ogs
    import train as tr

    tok = tr.M.CopyTikTok.load(str(tok_path))
    tag = tr.ToolArgsTokenTagger(tok)
    assert tag.enabled
    info = es.auto_discover_subsets("/data/train")

    T = 32768
    n_target_wins = 64
    n_target_probes = 120
    probe_interval_s = 0.025

    # Warm up probe function once before timing
    _ = _host_dispatch_probe(1)

    if mode == "inproc":
        s = es.ExtraWindowStream(
            "/data/train",
            tok,
            tag,
            rank=rank,
            world=8,
            seed=31337,
            discovered_info=info,
            target_T=T,
            n_workers=2,
            max_queue=40,
        )
    else:
        s = ogs.OffGILExtraWindowStream(
            es,
            "/data/train",
            tok,
            tag,
            rank=rank,
            world=8,
            seed=31337,
            discovered_info=info,
            target_T=T,
            n_workers=2,
            max_queue=40,
        )

    windows = []
    dispatch_us = []
    wakeup_lag_ms = []
    probe_sink = 0

    child_cpu_0 = _child_cpu_s()
    parent_cpu_0 = time.process_time()
    w0 = time.monotonic()

    assert s.start()
    w_probe0 = time.monotonic()
    start_wall_s = w_probe0 - w0
    if mode == "inproc":
        workers = s._threads[:]
        assert len(workers) == 2
    else:
        procs = s._procs[:]
        assert len(procs) == 2

    wall_to_64_s = None
    parent_cpu_to_64_s = None
    next_pop_t = w_probe0
    probe_idx = 0

    try:
        while len(windows) < n_target_wins or probe_idx < n_target_probes:
            now = time.monotonic()
            assert now - w0 < 180.0, "trial timed out"
            if mode == "inproc":
                assert all(t.is_alive() for t in workers), "inproc worker died"
            else:
                assert all(p.poll() is None for p in procs), "offgil worker died"

            if probe_idx < n_target_probes:
                sched_t = w_probe0 + (probe_idx + 1) * probe_interval_s
                if now >= sched_t:
                    t_p0 = time.monotonic()
                    probe_sink ^= _host_dispatch_probe(probe_idx)
                    t_p1 = time.monotonic()
                    wakeup_lag_ms.append((t_p0 - sched_t) * 1e3)
                    dispatch_us.append((t_p1 - t_p0) * 1e6)
                    probe_idx += 1
                    continue

            if len(windows) < n_target_wins and now >= next_pop_t:
                win = s.try_pop_window(T)
                if win is not None:
                    windows.append(win)
                    if len(windows) == n_target_wins:
                        wall_to_64_s = time.monotonic() - w0
                        parent_cpu_to_64_s = time.process_time() - parent_cpu_0
                    continue
                next_pop_t = time.monotonic() + 0.002

            # Sleep until next event (either next pop check or next scheduled probe)
            wake_targets = []
            if probe_idx < n_target_probes:
                wake_targets.append(w_probe0 + (probe_idx + 1) * probe_interval_s)
            if len(windows) < n_target_wins:
                wake_targets.append(next_pop_t)
            if wake_targets:
                dt = min(wake_targets) - time.monotonic()
                if dt > 0.0:
                    time.sleep(min(dt, 0.002))
        wall_total_s = time.monotonic() - w0
        parent_cpu_active_s = time.process_time() - parent_cpu_0
    finally:
        s.stop()

    parent_cpu_thru_stop_s = time.process_time() - parent_cpu_0
    children_cpu_s = _child_cpu_s() - child_cpu_0

    if mode == "inproc":
        assert not any(t.is_alive() for t in workers)
        hygiene = None
    else:
        assert all(p.poll() is not None for p in procs)
        hygiene = s.worker_hygiene_flags()
        assert hygiene == [5, 5], f"unexpected hygiene flags: {hygiene}"

    assert s.wins_popped == n_target_wins
    assert len(dispatch_us) == n_target_probes

    hashes = []
    counts = np.zeros(9, dtype=np.int64)
    for win in windows:
        ids, cats, elig = win
        assert (ids.shape, cats.shape, elig.shape) == ((T,), (T,), (T,))
        assert (ids.dtype, cats.dtype, elig.dtype) == (np.int64, np.uint8, np.bool_)
        hashes.append(_sha256_bytes(b"".join(hashlib.sha256(a).digest() for a in win)))
        counts += np.bincount(cats[elig], minlength=9)

    disp_arr = np.asarray(dispatch_us, dtype=np.float64)
    lag_arr = np.asarray(wakeup_lag_ms, dtype=np.float64)

    payload = {
        "mode": mode,
        "rank": rank,
        "pins": PINS,
        "start_wall_s": start_wall_s,
        "wall_to_64_s": wall_to_64_s,
        "wall_total_s": wall_total_s,
        "parent_cpu_to_64_s": parent_cpu_to_64_s,
        "parent_cpu_active_s": parent_cpu_active_s,
        "parent_cpu_thru_stop_s": parent_cpu_thru_stop_s,
        "children_cpu_s": children_cpu_s,
        "aggregate_host_cpu_thru_stop_s": parent_cpu_thru_stop_s + children_cpu_s,
        "dispatch_us": {
            "p50": float(np.percentile(disp_arr, 50)),
            "p95": float(np.percentile(disp_arr, 95)),
            "max": float(np.max(disp_arr)),
            "mean": float(np.mean(disp_arr)),
        },
        "wakeup_lag_ms": {
            "p50": float(np.percentile(lag_arr, 50)),
            "p95": float(np.percentile(lag_arr, 95)),
            "max": float(np.max(lag_arr)),
            "mean": float(np.mean(lag_arr)),
        },
        "telemetry": {
            "docs_read": int(s.docs_read),
            "docs_kept": int(s.docs_kept),
            "wins_produced": int(s.wins_produced),
            "wins_popped": int(s.wins_popped),
            "wins_missed": int(s.wins_missed),
        },
        "hygiene_flags": hygiene,
        "probe_sink": int(probe_sink),
        "eligible_categories": counts.tolist(),
        "ordered_windows": hashes,
    }
    with out_path.open("x") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
