"""Run fresh-process ABBA (inproc, offgil, offgil, inproc) for ranks 1 and 6 and summarize."""
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TRIAL_SCRIPT = HERE / "bench_trial.py"


def _mean(xs):
    return sum(xs) / len(xs)


def main():
    tok_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=False)

    order = ["inproc", "offgil", "offgil", "inproc"]
    ranks = [1, 6]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false")

    summary = {"order": order, "ranks": {}}
    for rank in ranks:
        trials = []
        for idx, mode in enumerate(order, start=1):
            trial_out = out_dir / f"r{rank}_t{idx}_{mode}.json"
            subprocess.run(
                [sys.executable, "-IB", str(TRIAL_SCRIPT), mode, str(rank), str(tok_path), str(trial_out)],
                cwd="/tmp",
                env=env,
                check=True,
            )
            trials.append(json.loads(trial_out.read_text()))

        by_mode = {"inproc": [], "offgil": []}
        for t in trials:
            by_mode[t["mode"]].append(t)

        rank_sum = {}
        for mode, rows in by_mode.items():
            rank_sum[mode] = {
                "n": len(rows),
                "start_wall_ms_mean": 1e3 * _mean([r["start_wall_s"] for r in rows]),
                "start_wall_ms_runs": [1e3 * r["start_wall_s"] for r in rows],
                "wall_to_64_s_mean": _mean([r["wall_to_64_s"] for r in rows]),
                "wall_to_64_s_runs": [r["wall_to_64_s"] for r in rows],
                "parent_cpu_to_64_s_mean": _mean([r["parent_cpu_to_64_s"] for r in rows]),
                "parent_cpu_to_64_s_runs": [r["parent_cpu_to_64_s"] for r in rows],
                "parent_cpu_thru_stop_s_mean": _mean([r["parent_cpu_thru_stop_s"] for r in rows]),
                "children_cpu_s_mean": _mean([r["children_cpu_s"] for r in rows]),
                "aggregate_host_cpu_thru_stop_s_mean": _mean([r["aggregate_host_cpu_thru_stop_s"] for r in rows]),
                "dispatch_us_p50_mean": _mean([r["dispatch_us"]["p50"] for r in rows]),
                "dispatch_us_p95_mean": _mean([r["dispatch_us"]["p95"] for r in rows]),
                "dispatch_us_max_runs": [r["dispatch_us"]["max"] for r in rows],
                "wakeup_lag_ms_p50_mean": _mean([r["wakeup_lag_ms"]["p50"] for r in rows]),
                "wakeup_lag_ms_p95_mean": _mean([r["wakeup_lag_ms"]["p95"] for r in rows]),
                "wakeup_lag_ms_max_runs": [r["wakeup_lag_ms"]["max"] for r in rows],
                "eligible_categories_runs": [r["eligible_categories"] for r in rows],
            }
        in_p = rank_sum["inproc"]
        of_p = rank_sum["offgil"]
        rank_sum["deltas_offgil_vs_inproc"] = {
            "parent_cpu_to_64_pct": 100.0 * (of_p["parent_cpu_to_64_s_mean"] - in_p["parent_cpu_to_64_s_mean"]) / in_p["parent_cpu_to_64_s_mean"],
            "wall_to_64_pct": 100.0 * (of_p["wall_to_64_s_mean"] - in_p["wall_to_64_s_mean"]) / in_p["wall_to_64_s_mean"],
            "aggregate_host_cpu_thru_stop_pct": 100.0 * (of_p["aggregate_host_cpu_thru_stop_s_mean"] - in_p["aggregate_host_cpu_thru_stop_s_mean"]) / in_p["aggregate_host_cpu_thru_stop_s_mean"],
            "dispatch_us_p95_pct": 100.0 * (of_p["dispatch_us_p95_mean"] - in_p["dispatch_us_p95_mean"]) / in_p["dispatch_us_p95_mean"],
            "wakeup_lag_ms_p95_pct": 100.0 * (of_p["wakeup_lag_ms_p95_mean"] - in_p["wakeup_lag_ms_p95_mean"]) / in_p["wakeup_lag_ms_p95_mean"],
        }
        summary["ranks"][str(rank)] = rank_sum

    summary_path = out_dir / "summary.json"
    with summary_path.open("x") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
