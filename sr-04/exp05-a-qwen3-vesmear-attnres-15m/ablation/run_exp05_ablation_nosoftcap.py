"""Follow-up 2-Seed x 3-Arm Equal-Step `/data/train` Factorial Ablation WITHOUT `logit_softcap` (`logit_softcap=False`).

Reuses exact `/tmp/exp05_abl_cache_v2` corpus, batch streams, and hyperparameters from `/tmp/run_exp05_ablation.py`
to test the (VE+Smear) x (BlockAttnRes) 2x2 factorial on top of `A1_qwen3_kvsconv` (`mean=2.49564`) without the
`+0.06890` BPB `logit_softcap` penalty discovered in `A2_qwen3_kvsconv_softcap`.
"""
import collections
import concurrent.futures
import json
import os
import sys
import time

sys.path.insert(0, "/tmp")
import run_exp05_ablation as R

NOSC_ARMS = [
    ("A5a_kvsconv_vesmear_nosoftcap",      dict(use_kv_sconv=True, logit_softcap=False, num_ve_tables=2, use_smear=True,  use_attn_res=False)),
    ("A5b_kvsconv_attnres_nosoftcap",      dict(use_kv_sconv=True, logit_softcap=False, num_ve_tables=0, use_smear=False, use_attn_res=True)),
    ("A6_full_vesmear_attnres_nosoftcap",  dict(use_kv_sconv=True, logit_softcap=False, num_ve_tables=2, use_smear=True,  use_attn_res=True)),
]


def main():
    t_all = time.perf_counter()
    prev = json.load(open(os.path.join(R.CACHE_DIR, "ablation_results.json")))
    prev_rows = {r["arm"]: r for r in prev["rows"]}
    base_mean = prev_rows["A0_qwen3_plain"]["mean_bpb"]
    a1_mean = prev_rows["A1_qwen3_kvsconv"]["mean_bpb"]

    jobs = [(arm_name, arm_kw, s) for arm_name, arm_kw in NOSC_ARMS for s in R.SEEDS]
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(R.run_one, j): j for j in jobs}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            print(f"[done] {r}", flush=True)

    by_arm = collections.defaultdict(dict)
    for r in results:
        by_arm[r["arm"]][r["seed"]] = r

    print("\n=== Full 9-Arm (2-Seed Equal-Step Unseen-Repo <tool_args> BPB) Comparison ===", flush=True)
    for r in prev["rows"]:
        print(
            f"{r['arm']:36s} | {r['params_M']:6.3f}M | s1337={r['seed1337_bpb']:.5f} | s2027={r['seed2027_bpb']:.5f} "
            f"| mean={r['mean_bpb']:.5f} | d_vs_A0={r['delta_vs_A0']:+.5f}",
            flush=True,
        )
    new_rows = []
    for arm_name, _ in NOSC_ARMS:
        r0 = by_arm[arm_name][1337]
        r1 = by_arm[arm_name][2027]
        mean_bpb = 0.5 * (r0["best_bpb"] + r1["best_bpb"])
        delta_a0 = mean_bpb - base_mean
        delta_a1 = mean_bpb - a1_mean
        row = {
            "arm": arm_name,
            "params_M": r0["params_M"],
            "seed1337_bpb": r0["best_bpb"],
            "seed2027_bpb": r1["best_bpb"],
            "mean_bpb": round(mean_bpb, 5),
            "delta_vs_A0": round(delta_a0, 5),
            "delta_vs_A1": round(delta_a1, 5),
            "val_bytes": r0["val_bytes"],
        }
        new_rows.append(row)
        print(
            f"{arm_name:36s} | {r0['params_M']:6.3f}M | s1337={r0['best_bpb']:.5f} | s2027={r1['best_bpb']:.5f} "
            f"| mean={mean_bpb:.5f} | d_vs_A0={delta_a0:+.5f} (d_vs_A1={delta_a1:+.5f})",
            flush=True,
        )
    with open(os.path.join(R.CACHE_DIR, "ablation_nosoftcap_results.json"), "w", encoding="utf-8") as f:
        json.dump({"prev_rows": prev["rows"], "nosc_rows": new_rows, "raw": results, "wall_s": round(time.perf_counter() - t_all, 1)}, f, indent=2)
    print(f"Follow-up ablation wall={time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
