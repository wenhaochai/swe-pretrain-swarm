"""Phase-3 Round-3b (1-wave T=512 confirmation): `T3_best3_body_cool` & `T4_best2_body_cool`
on the exact same `[101, 202, 303]` seeds and `bench_data.pkl` as Round-3 `T0/T1/T2`."""

import multiprocessing as mp
import pickle
import sys
import time
import numpy as np

sys.path.insert(0, "/workspace/group_b_phase3")
from run_phase3_round3 import _init_worker, _run_one


def main():
    t0 = time.time()
    with open("/workspace/group_b_phase3/ablation_round3_results.pkl", "rb") as f:
        r3 = pickle.load(f)

    arms = [
        ("T3_T512_gold7_best3_body_cool", "gold7_bal", 1, 512, "base", 3, 3, 1),
        ("T4_T512_gold7_best2_body_cool", "gold7_bal", 1, 512, "base", 2, 2, 1),
    ]
    seeds = [101, 202, 303]
    steps = 180
    tasks = [(name, pkey, seed, steps, B, T, lm, ke, kpb, kpc)
             for seed in seeds for name, pkey, B, T, lm, ke, kpb, kpc in arms]

    print(f"Running Round-3b T=512 confirmation ({len(tasks)} runs in 1 wave on 6 workers)...", flush=True)
    by_arm_seed = {name: {} for name, *_ in arms}
    with mp.Pool(processes=6, initializer=_init_worker) as pool:
        for name, seed, res in pool.imap_unordered(_run_one, tasks):
            by_arm_seed[name][seed] = res
            print(
                f"  [s={seed}] {name:<30} args={res['unseen_args']:.5f} all={res['unseen_all']:.5f} "
                f"(syn={res['unseen_synth']:.4f} cpy={res['unseen_copy']:.4f}) "
                f"arg%={res['arg_pct']:4.1f}% w67={res['w67_share']:4.1f}% gap={res['mem_gap']:+.4f} [{res['wall']:.1f}s]",
                flush=True,
            )

    all_t = {
        "T0_T512_gold7_ctrl": r3["T0_T512_gold7_ctrl"],
        "T1_T512_gold7_iso_w67": r3["T1_T512_gold7_iso_w67"],
        "T2_T512_gold7_best3_ex": r3["T2_T512_gold7_best3_ex"],
        "T3_T512_gold7_best3_body_cool": [by_arm_seed["T3_T512_gold7_best3_body_cool"][s] for s in seeds],
        "T4_T512_gold7_best2_body_cool": [by_arm_seed["T4_T512_gold7_best2_body_cool"][s] for s in seeds],
    }

    print("\n================ FULL T=512 3-SEED TABLE (T0..T4) ================", flush=True)
    print(f"{'Arm':<30} {'args_bpb':>9} {'std':>7} {'all_bpb':>9} {'synth':>8} {'copy':>8} {'arg%':>6} {'w67%':>6} {'gap':>8}")
    for nm, rs in all_t.items():
        arr = np.array([r["unseen_args"] for r in rs])
        print(
            f"{nm:<30} {arr.mean():9.5f} {arr.std():7.5f} "
            f"{np.mean([r['unseen_all'] for r in rs]):9.5f} "
            f"{np.mean([r['unseen_synth'] for r in rs]):8.5f} "
            f"{np.mean([r['unseen_copy'] for r in rs]):8.5f} "
            f"{np.mean([r['arg_pct'] for r in rs]):5.1f}% "
            f"{np.mean([r['w67_share'] for r in rs]):5.1f}% "
            f"{np.mean([r['mem_gap'] for r in rs]):+8.4f}"
        )

    print("\n=== T=512 PAIRED CONTRASTS (3/3 Seed Sign Tests) ===", flush=True)
    pairs = [
        ("T3 Best3-Body+Cool vs T0 Ctrl",    "T3_T512_gold7_best3_body_cool", "T0_T512_gold7_ctrl"),
        ("T3 Best3-Body+Cool vs T1 Iso-w67", "T3_T512_gold7_best3_body_cool", "T1_T512_gold7_iso_w67"),
        ("T3 Best3-Body+Cool vs T2 Best3-Ex","T3_T512_gold7_best3_body_cool", "T2_T512_gold7_best3_ex"),
        ("T4 Best2-Body+Cool vs T0 Ctrl",    "T4_T512_gold7_best2_body_cool", "T0_T512_gold7_ctrl"),
        ("T4 Best2-Body+Cool vs T1 Iso-w67", "T4_T512_gold7_best2_body_cool", "T1_T512_gold7_iso_w67"),
    ]
    for label, tr, ct in pairs:
        vt = np.array([r["unseen_args"] for r in all_t[tr]])
        vc = np.array([r["unseen_args"] for r in all_t[ct]])
        d = vt - vc
        ct_v = np.array([r["unseen_copy"] for r in all_t[tr]]) - np.array([r["unseen_copy"] for r in all_t[ct]])
        all_d = np.mean([r["unseen_all"] for r in all_t[tr]]) - np.mean([r["unseen_all"] for r in all_t[ct]])
        gap_d = np.mean([r["mem_gap"] for r in all_t[tr]]) - np.mean([r["mem_gap"] for r in all_t[ct]])
        print(
            f"  {label:<36}: args={d.mean():+.5f} ({', '.join(f'{x:+.4f}' for x in d)}) wins={int(np.sum(d<0))}/3 "
            f"| copy={ct_v.mean():+.5f} ({int(np.sum(ct_v<0))}/3) | all={all_d:+.5f} gap={gap_d:+.4f}",
            flush=True,
        )

    with open("/workspace/group_b_phase3/ablation_round3b_t512_results.pkl", "wb") as f:
        pickle.dump(all_t, f)
    print(f"\nTotal wall: {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
