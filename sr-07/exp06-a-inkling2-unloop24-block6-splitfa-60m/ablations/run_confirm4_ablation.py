"""Group A (`sr-07`): 2-Seed x 4-Arm Confirmation Ladder Locking In `Unloop24 + Block6 + LexSym + BigramLexMix8`.

Zero `/data/dev` reads (`0` dev access). Reuses `/tmp/sr07_2x2_data_256.pt` and `run_unloop_lexmix_ablation.py`
with strictly `<= 4` single-thread workers (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`).
"""
import argparse
import json
import os
import subprocess
import sys
import time
import numpy as np

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.path.insert(0, "/workspace/exp06_inkling2/ablations")
import run_unloop_lexmix_ablation as U

CONFIRM_ARMS = [
    ("C1_unloop24_b6_lexsym", dict(layers=24, loop_num_passes=1, n_layers_per_attn_res_block=6, indep_head=False)),
    ("C2_unloop24_b6_lexsym_lex8", dict(layers=24, loop_num_passes=1, n_layers_per_attn_res_block=6, indep_head=False, lexmix_mode="boundary8", lexmix_bias_init=-1.5)),
    ("C3_unloop24_b6_lexsym_bglex8", dict(layers=24, loop_num_passes=1, n_layers_per_attn_res_block=6, indep_head=False, lexmix_mode="boundary8", lexmix_bias_init=-1.5, use_smear=True)),
    ("C4_unloop24_b3_lexsym_bglex8", dict(layers=24, loop_num_passes=1, n_layers_per_attn_res_block=3, indep_head=False, lexmix_mode="boundary8", lexmix_bias_init=-1.5, use_smear=True)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-idx", type=int, default=-1)
    ap.add_argument("--worker-seed", type=int, default=101)
    ap.add_argument("--worker-out", type=str, default="")
    args = ap.parse_args()

    if args.worker_idx >= 0:
        U._init_worker()
        arm_name, extra_cfg = CONFIRM_ARMS[args.worker_idx]
        res = U.run_single_arm((arm_name, extra_cfg, args.worker_seed))
        with open(args.worker_out, "w", encoding="utf-8") as f:
            json.dump(res, f)
        return

    t0 = time.perf_counter()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    results = []
    for seed in [101, 202]:
        procs, outs = [], []
        for idx, (arm_name, _) in enumerate(CONFIRM_ARMS):
            out_f = f"/tmp/sr07_conf_{arm_name}_{seed}.json"
            outs.append(out_f)
            cmd = [sys.executable, os.path.abspath(__file__), "--worker-idx", str(idx), "--worker-seed", str(seed), "--worker-out", out_f]
            procs.append((arm_name, subprocess.Popen(cmd, env=env)))
        for arm_name, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"{arm_name} seed={seed} rc={rc}")
        for out_f in outs:
            with open(out_f, "r", encoding="utf-8") as f:
                results.append(json.load(f))

    prev = json.load(open("/workspace/exp06_inkling2/ablations/ablation_unloop_lexmix_results.json"))
    u0_runs = {r["seed"]: r for r in prev["by_arm"]["U0_loop3_clone"]["runs"]}
    print("\n=== CONFIRMATION SUMMARY (vs U0_loop3_clone = 3.74653) ===", flush=True)
    summary = []
    for arm_name, _ in CONFIRM_ARMS:
        runs = sorted([r for r in results if r["arm"] == arm_name], key=lambda x: x["seed"])
        d_u0 = [r["bpb_swa"] - u0_runs[r["seed"]]["bpb_swa"] for r in runs]
        w1 = sum(1 for a, c in zip(runs[0]["sess_swa"], u0_runs[101]["sess_swa"]) if a < c)
        w2 = sum(1 for a, c in zip(runs[1]["sess_swa"], u0_runs[202]["sess_swa"]) if a < c)
        row = dict(
            arm=arm_name, params=runs[0]["params"],
            s101_swa=runs[0]["bpb_swa"], s202_swa=runs[1]["bpb_swa"],
            mean_swa=round(float(np.mean([r["bpb_swa"] for r in runs])), 5),
            mean_raw=round(float(np.mean([r["bpb_raw"] for r in runs])), 5),
            d101_vs_u0=round(d_u0[0], 5), d202_vs_u0=round(d_u0[1], 5),
            mean_d_vs_u0=round(float(np.mean(d_u0)), 5),
            sess_wins_vs_u0=[f"{w1}/36", f"{w2}/36"],
            mean_ms=round(float(np.mean([r["ms_per_step"] for r in runs])), 2),
        )
        summary.append(row)
        print(
            f"{arm_name:30s} | SWA={row['mean_swa']:.5f} (s101={row['s101_swa']:.5f}, s202={row['s202_swa']:.5f}, "
            f"mean_d_vs_U0={row['mean_d_vs_u0']:+.5f}) | wins=({w1}/36, {w2}/36) | {row['mean_ms']:.1f}ms/st",
            flush=True,
        )
    out_p = "/workspace/exp06_inkling2/ablations/ablation_confirm4_results.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "runs": results, "wall_s": round(time.perf_counter() - t0, 2)}, f, indent=2)
    print(f"Saved -> {out_p} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
