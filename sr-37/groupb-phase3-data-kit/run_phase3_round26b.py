"""Round-26b Exact-CRN Full Stacked Verification (`PropExact(alpha=0.05)` + `Args-Only-Grad` + `ls_nonargs in {0.25, 0.30}`)."""

import multiprocessing as mp
import pickle
import sys
import numpy as np

sys.path.insert(0, "/workspace/group_b_phase3")
import run_phase3_round4 as R4
from run_phase3_round26 import _run_arm_seed


def main():
    arms = [
        ("S0_prop_args_05",        {"win_mode": "args", "floor_alpha": 0.05, "ls_nonargs": 0.25, "prior_mode": "logodds",   "prior_scale": 0.50, "args_only_grad": False}),
        ("S5_stack_aog0_ls25",     {"win_mode": "args", "floor_alpha": 0.05, "ls_nonargs": 0.25, "prior_mode": "zero",      "prior_scale": 0.00, "args_only_grad": True}),
        ("S6_stack_aog_ao50_ls30", {"win_mode": "args", "floor_alpha": 0.05, "ls_nonargs": 0.30, "prior_mode": "args_only", "prior_scale": 0.50, "args_only_grad": True}),
        ("S7_stack_aog0_ls30",     {"win_mode": "args", "floor_alpha": 0.05, "ls_nonargs": 0.30, "prior_mode": "zero",      "prior_scale": 0.00, "args_only_grad": True}),
    ]
    seeds = [101, 202, 303]
    tasks = [(name, cfg, s) for name, cfg in arms for s in seeds]
    print(f"Running Round-26b ({len(arms)} arms x 3 seeds = {len(tasks)} exact-CRN runs)...", flush=True)
    rows = []
    with mp.Pool(7, initializer=R4._init_worker) as pool:
        for r in pool.imap_unordered(_run_arm_seed, tasks):
            rows.append(r)
            print(
                f"  [{len(rows):2d}/{len(tasks)}] {r['arm']:22s} s={r['seed']} "
                f"raw={r['raw']['args']:.5f} tau={r['cal_tau']['args']:.5f} "
                f"map={r['cal_map']['args']:.5f} mg={r['mem_gap']:+.3f} a%={100*r['args_frac']:.1f} ({r['wall']:.1f}s)",
                flush=True,
            )

    by_arm = {name: [] for name, _ in arms}
    for r in rows:
        by_arm[r["arm"]].append(r)
    for name in by_arm:
        by_arm[name].sort(key=lambda x: x["seed"])

    s0_raw = [x["raw"]["args"] for x in by_arm["S0_prop_args_05"]]
    s0_tau = [x["cal_tau"]["args"] for x in by_arm["S0_prop_args_05"]]
    s0_map = [x["cal_map"]["args"] for x in by_arm["S0_prop_args_05"]]

    print("\n=== ROUND-26b 3-SEED STACKED SUMMARY (vs S0_prop_args_05) ===", flush=True)
    for name, _ in arms:
        rs = by_arm[name]
        v_raw = [x["raw"]["args"] for x in rs]
        v_tau = [x["cal_tau"]["args"] for x in rs]
        v_map = [x["cal_map"]["args"] for x in rs]
        v_syn = [x["cal_map"]["syn"] for x in rs]
        v_cpy = [x["cal_map"]["cpy"] for x in rs]
        v_all = [x["cal_map"]["all"] for x in rs]
        v_mg = [x["mem_gap"] for x in rs]
        v_af = [100.0 * x["args_frac"] for x in rs]
        dr = [v_raw[i] - s0_raw[i] for i in range(3)]
        dt = [v_tau[i] - s0_tau[i] for i in range(3)]
        dm = [v_map[i] - s0_map[i] for i in range(3)]
        print(
            f"  {name:22s} raw={np.mean(v_raw):.5f}({np.mean(dr):+.5f} {sum(x<0 for x in dr)}/3) "
            f"| tau={np.mean(v_tau):.5f}({np.mean(dt):+.5f} {sum(x<0 for x in dt)}/3) "
            f"| map={np.mean(v_map):.5f}({np.mean(dm):+.5f} {sum(x<0 for x in dm)}/3) "
            f"| syn={np.mean(v_syn):.4f} cpy={np.mean(v_cpy):.4f} all={np.mean(v_all):.4f} "
            f"mg={np.mean(v_mg):+.3f} a%={np.mean(v_af):.1f}",
            flush=True,
        )

    with open("/workspace/group_b_phase3/ablation_round26b_results.pkl", "wb") as f:
        pickle.dump(rows, f)


if __name__ == "__main__":
    main()
