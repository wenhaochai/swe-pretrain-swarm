"""Round-28 Exact-CRN 2D Frontier Sweep of Category-Aware Non-Args Label Smoothing `(ls_ctx, ls_asst)` on top of `T3_split_ls_45_20` (`map=2.70563`).

Tests 6 arms x 3 exact-CRN seeds `[101, 202, 303]` = 18 runs strictly on `/data/train` + `extra/` (ZERO `/data/dev`):
  - U0_T3_45_20:      Exact `T3` champion (`ls_ctx=0.45, ls_asst=0.20`, `map=2.70563`)
  - U1_ls_60_20:      Higher context smoothing (`ls_ctx=0.60, ls_asst=0.20`)
  - U2_ls_75_20:      Strong context smoothing (`ls_ctx=0.75, ls_asst=0.20`)
  - U3_ls_60_30:      Higher context + moderate asst (`ls_ctx=0.60, ls_asst=0.30`)
  - U4_ls_45_10:      Sharper assistant non-args (`ls_ctx=0.45, ls_asst=0.10`)
  - U5_ls_60_20_obs45:`ls_ctx=0.60, ls_asst=0.20` + boosted `obs` representation weight (`w_obs=0.45`)
"""

import multiprocessing as mp
import pickle
import sys
import numpy as np

sys.path.insert(0, "/workspace/group_b_phase3")
import run_phase3_round4 as R4
import run_phase3_round27 as R27


def _run_arm_seed_r28(task):
    arm_name, cfg, seed = task
    if "w2_override" not in cfg:
        return R27._run_arm_seed((arm_name, cfg, seed))
    # Temporarily patch SWEET_W48[2] inside this worker for U5_ls_60_20_obs45
    old_w2 = float(R27.SWEET_W48[2])
    R27.SWEET_W48[2] = float(cfg["w2_override"])
    try:
        return R27._run_arm_seed((arm_name, cfg, seed))
    finally:
        R27.SWEET_W48[2] = old_w2


def main():
    arms = [
        ("U0_T3_45_20",       {"ls_lut": [0.45, 0.45, 0.45, 0.20, 0.20, 0.20, 0.0, 0.0]}),
        ("U1_ls_60_20",       {"ls_lut": [0.60, 0.60, 0.60, 0.20, 0.20, 0.20, 0.0, 0.0]}),
        ("U2_ls_75_20",       {"ls_lut": [0.75, 0.75, 0.75, 0.20, 0.20, 0.20, 0.0, 0.0]}),
        ("U3_ls_60_30",       {"ls_lut": [0.60, 0.60, 0.60, 0.30, 0.30, 0.30, 0.0, 0.0]}),
        ("U4_ls_45_10",       {"ls_lut": [0.45, 0.45, 0.45, 0.10, 0.10, 0.10, 0.0, 0.0]}),
        ("U5_ls_60_20_obs45", {"ls_lut": [0.60, 0.60, 0.60, 0.20, 0.20, 0.20, 0.0, 0.0], "w2_override": 0.45}),
    ]
    seeds = [101, 202, 303]
    tasks = [(name, cfg, s) for name, cfg in arms for s in seeds]
    print(f"Running Round-28 ({len(arms)} arms x 3 seeds = {len(tasks)} exact-CRN runs)...", flush=True)
    rows = []
    with mp.Pool(7, initializer=R4._init_worker) as pool:
        for r in pool.imap_unordered(_run_arm_seed_r28, tasks):
            rows.append(r)
            print(
                f"  [{len(rows):2d}/{len(tasks)}] {r['arm']:20s} s={r['seed']} "
                f"raw={r['raw']['args']:.5f} tau={r['cal_tau']['args']:.5f} "
                f"map={r['cal_map']['args']:.5f} mg={r['mem_gap']:+.3f} a%={100*r['args_frac']:.1f} ({r['wall']:.1f}s)",
                flush=True,
            )

    by_arm = {name: [] for name, _ in arms}
    for r in rows:
        by_arm[r["arm"]].append(r)
    for name in by_arm:
        by_arm[name].sort(key=lambda x: x["seed"])

    u0_raw = [x["raw"]["args"] for x in by_arm["U0_T3_45_20"]]
    u0_tau = [x["cal_tau"]["args"] for x in by_arm["U0_T3_45_20"]]
    u0_map = [x["cal_map"]["args"] for x in by_arm["U0_T3_45_20"]]

    print("\n=== ROUND-28 3-SEED SUMMARY (vs U0_T3_45_20) ===", flush=True)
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
        dr = [v_raw[i] - u0_raw[i] for i in range(3)]
        dt = [v_tau[i] - u0_tau[i] for i in range(3)]
        dm = [v_map[i] - u0_map[i] for i in range(3)]
        print(
            f"  {name:20s} raw={np.mean(v_raw):.5f}({np.mean(dr):+.5f} {sum(x<0 for x in dr)}/3) "
            f"| tau={np.mean(v_tau):.5f}({np.mean(dt):+.5f} {sum(x<0 for x in dt)}/3) "
            f"| map={np.mean(v_map):.5f}({np.mean(dm):+.5f} {sum(x<0 for x in dm)}/3) "
            f"| syn={np.mean(v_syn):.4f} cpy={np.mean(v_cpy):.4f} all={np.mean(v_all):.4f} "
            f"mg={np.mean(v_mg):+.3f} a%={np.mean(v_af):.1f}",
            flush=True,
        )

    with open("/workspace/group_b_phase3/ablation_round28_results.pkl", "wb") as f:
        pickle.dump(rows, f)


if __name__ == "__main__":
    main()
