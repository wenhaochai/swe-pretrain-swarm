"""Round-15 Exact-CRN Peak-Mapping of Asymmetric `w_args_synth > w_args_copy` + `anneal55` + Prior Scale:
  Round-14 established `E2_c6_syn240_cpy150` = 2.94515 (-0.01834 vs C6 3/3, -0.03005 vs Z2 3/3,
  improving syn -0.0440, cpy -0.0048, all -0.0055, and mem_gap -0.0114 simultaneously!) and
  `E4_c6_syn215_ann55` (+anneal55 won -0.00356 over E1 on 3/3 seeds).
  Round-15 maps the inverted-U peak of (w_syn, w_cpy) at iso-w67 (~50%) and stacks with anneal55 & prior scale:
  - F1_T512_c6_syn270_cpy135      : s=0.50, w_syn=2.70, w_cpy=1.35 (2.00x ratio, const)
  - F2_T512_c6_syn300_cpy120      : s=0.50, w_syn=3.00, w_cpy=1.20 (2.50x ratio, const)
  - F3_T512_c6_syn240_cpy150_ann55: s=0.50, w_syn=2.40, w_cpy=1.50 + WSD-tail anneal 1.0->0.55
  - F4_T512_c6_syn270_cpy135_ann55: s=0.50, w_syn=2.70, w_cpy=1.35 + WSD-tail anneal 1.0->0.55
  - F5_T512_b6_syn240_cpy150      : s=0.25, w_syn=2.40, w_cpy=1.50 (paired vs B6=2.96610 & E2=2.94515)
  - F6_T512_log75_syn240_cpy150   : s=0.75, w_syn=2.40, w_cpy=1.50 (prior upper-bound check)

Strictly `/data/train` + `/data/train/extra/*` only (ZERO `/data/dev` reads; 0-repo-overlap val).
"""

import multiprocessing as mp
import pickle
import sys
import numpy as np

sys.path.insert(0, "/workspace/group_b_phase3")
import run_phase3_round4 as R4
from run_phase3_round14 import _run_e05


def main():
    seeds = [101, 202, 303]
    tasks = (
        [("F1_T512_c6_syn270_cpy135", s, 0.50, "const", 2.70, 1.35) for s in seeds]
        + [("F2_T512_c6_syn300_cpy120", s, 0.50, "const", 3.00, 1.20) for s in seeds]
        + [("F3_T512_c6_syn240_cpy150_ann55", s, 0.50, "anneal55", 2.40, 1.50) for s in seeds]
        + [("F4_T512_c6_syn270_cpy135_ann55", s, 0.50, "anneal55", 2.70, 1.35) for s in seeds]
        + [("F5_T512_b6_syn240_cpy150", s, 0.25, "const", 2.40, 1.50) for s in seeds]
        + [("F6_T512_log75_syn240_cpy150", s, 0.75, "const", 2.40, 1.50) for s in seeds]
    )
    print(f"Running Round-15 Exact-CRN Synth>Copy Peak & Stacking F1..F6 ({len(tasks)} runs, 6 workers)...", flush=True)
    with mp.Pool(6, initializer=R4._init_worker) as pool:
        res = list(pool.map(_run_e05, tasks))
    for r in res:
        print(
            f"  [s={r['seed']}] {r['name']:30s} args={r['unseen_args']:.5f} all={r['unseen_all']:.5f} "
            f"(syn={r['unseen_synth']:.4f} cpy={r['unseen_copy']:.4f}) "
            f"arg%={r['arg_pct']:4.1f}% w67={r['w67_share']:4.1f}% gap={r['mem_gap']:+.4f} [{r['wall']:.1f}s]",
            flush=True,
        )

    p = "/workspace/group_b_phase3/ablation_round4_results.pkl"
    with open(p, "rb") as f:
        d = pickle.load(f)
    names = [
        "F1_T512_c6_syn270_cpy135",
        "F2_T512_c6_syn300_cpy120",
        "F3_T512_c6_syn240_cpy150_ann55",
        "F4_T512_c6_syn270_cpy135_ann55",
        "F5_T512_b6_syn240_cpy150",
        "F6_T512_log75_syn240_cpy150",
    ]
    for nm in names:
        d[nm] = sorted([x for x in res if x["name"] == nm], key=lambda x: x["seed"])
    with open(p, "wb") as f:
        pickle.dump(d, f)

    e2 = d["E2_T512_c6_syn240_cpy150"]
    c6 = d["C6_T512_z2_logodds50_learn"]
    z2 = d["Z2_T512_w3_k3_to_100"]
    print("\n=== ROUND-15 EXACT-CRN CONTRASTS (vs E2=2.94515, C6=2.96349, Z2=2.97520) ===", flush=True)
    for nm in ["Z2_T512_w3_k3_to_100", "C6_T512_z2_logodds50_learn", "E1_T512_c6_syn215_cpy165", "E2_T512_c6_syn240_cpy150"] + names:
        rs = d[nm]
        de2 = [rs[i]["unseen_args"] - e2[i]["unseen_args"] for i in range(3)]
        dc6 = [rs[i]["unseen_args"] - c6[i]["unseen_args"] for i in range(3)]
        dz2 = [rs[i]["unseen_args"] - z2[i]["unseen_args"] for i in range(3)]
        da = [rs[i]["unseen_all"] - c6[i]["unseen_all"] for i in range(3)]
        ds = [rs[i]["unseen_synth"] - c6[i]["unseen_synth"] for i in range(3)]
        dc = [rs[i]["unseen_copy"] - c6[i]["unseen_copy"] for i in range(3)]
        we2 = sum(x < 0 for x in de2)
        wc6 = sum(x < 0 for x in dc6)
        print(
            f"  {nm:30s} args={np.mean([x['unseen_args'] for x in rs]):.5f} "
            f"(vs E2:{np.mean(de2):+.5f} {we2}/3 | vs C6:{np.mean(dc6):+.5f} {wc6}/3 | vs Z2:{np.mean(dz2):+.5f}) "
            f"all={np.mean([x['unseen_all'] for x in rs]):.5f}({np.mean(da):+.4f}) "
            f"syn={np.mean(ds):+.4f} cpy={np.mean(dc):+.4f} gap={np.mean([x['mem_gap'] for x in rs]):+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
