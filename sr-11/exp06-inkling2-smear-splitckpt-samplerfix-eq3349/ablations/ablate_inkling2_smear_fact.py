#!/usr/bin/env python3
"""Complete the 2x3 factorial ({none, phys4, pass5} x {no_smear, smear}) on seeds (1337, 2027)."""
from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import torch

sys.path.insert(0, "/workspace/scripts")
import ablate_inkling2_lexve as AB

EXTRA_ARMS = [
    ("A8_smear_only",        dict(oproj_scale=1.0, ve_mode="none",  use_smear=True, use_diag_v=False, row_eq_alpha=0.0)),
    ("A9_phys_lexve4_smear", dict(oproj_scale=1.0, ve_mode="phys4", use_smear=True, use_diag_v=False, row_eq_alpha=0.0)),
]

def main():
    t0 = time.perf_counter()
    cache_path = "/tmp/ablate_inkling2_data_v4096.pt"
    d = torch.load(cache_path, weights_only=False)
    V, eos_id = d["V"], d["eos_id"]
    base_cfg = dict(
        vocab=V, seq_len=128, hidden=64, inter=192, layers=6,
        heads=4, kv_heads=2, head_dim=16, d_rel=8, rel_extent=128,
        sliding_window_size=64, sconv_kernel_size=4, sconv_init_std=0.02,
        n_layers_per_attn_res_block=2, loop_start=2, loop_end=4,
        loop_num_passes=3, loop_gate_rank=8, checkpoint_loop=False,
        qk_l2_clip_threshold=8.0, rel_l2_clip_threshold=round(2.0 * math.sqrt(8), 6),
        log_scaling_n_floor=64.0, log_scaling_alpha=0.25,
        mlp_gate_softcap=4.0, mlp_up_softcap=25.0, eps=1e-6, eos_id=eos_id,
    )
    seeds = [1337, 2027]
    jobs = [(name, dict(kw), dict(base_cfg), seed, cache_path, 96, 4) for seed in seeds for (name, kw) in EXTRA_ARMS]
    with open("/workspace/scripts/ablate_inkling2_lexve_results.json") as f:
        res_dict = json.load(f)
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(AB.run_worker, j) for j in jobs]
        for fut in as_completed(futs):
            name, seed, metrics = fut.result()
            res_dict.setdefault(name, {})[str(seed)] = metrics
    with open("/workspace/scripts/ablate_inkling2_lexve_results.json", "w") as f:
        json.dump(res_dict, f, indent=2)

    print(f"\n=== FULL 10-ARM x 2-SEED SUMMARY ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    ctrl_m = 0.5 * (res_dict["A0_inkling2_ctrl"]["1337"]["raw_bpb"] + res_dict["A0_inkling2_ctrl"]["2027"]["raw_bpb"])
    for name in res_dict:
        s1 = res_dict[name]["1337"]
        s2 = res_dict[name]["2027"]
        m_bpb = 0.5 * (s1["raw_bpb"] + s2["raw_bpb"])
        m_nll = 0.5 * (s1["raw_nll"] + s2["raw_nll"])
        w_cnt = int(s1["raw_bpb"] < res_dict["A0_inkling2_ctrl"]["1337"]["raw_bpb"]) + int(s2["raw_bpb"] < res_dict["A0_inkling2_ctrl"]["2027"]["raw_bpb"])
        print(
            f"  {name:<26s} | s1={s1['raw_bpb']:.5f} s2={s2['raw_bpb']:.5f} "
            f"mean={m_bpb:.5f} ({m_bpb - ctrl_m:+.5f}) [{w_cnt}/2] | mean_nll={m_nll:.4f}",
            flush=True,
        )

if __name__ == "__main__":
    main()
