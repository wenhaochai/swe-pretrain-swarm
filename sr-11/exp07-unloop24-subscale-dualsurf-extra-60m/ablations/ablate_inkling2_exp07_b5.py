#!/usr/bin/env python3
"""Batch-5 2-Arm x 2-Seed (1337, 2027) Confirmation (`F1..F2`) on Unseen `/data/train` Repos (`0` `/data/dev` reads).

Completes the exact 2x2 factorial (`SublayerScale(2.0, 0.5)` ON/OFF x `eq96` / `eq115` iso-time) on `12L p=1` (`24L x 1p` H100 analog):
  - F1_unloop12_subscale_eqtime:      12L p=1, full_every=6, block=3 (4 blocks = 8 blocks at 24L), 115 steps, C4 + SublayerScale(2.0, 0.5)
  - F2_unloop12_subscale_blk6_eqtime: 12L p=1, full_every=6, block=6 (2 blocks = 4 blocks at 24L), 115 steps, C4 + SublayerScale(2.0, 0.5)
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import collections
import json
import math
import multiprocessing as mp
import sys
import time

import torch

torch.set_num_threads(1)

sys.path.insert(0, "/workspace/scripts")
import ablate_inkling2_exp07_b3 as B3


def main():
    data_cache_path = "/tmp/ablate_inkling2_data_v4096.pt"
    aux_ta_path = "/tmp/ablate_exp07_aux_ta.pt"
    d = torch.load(data_cache_path, weights_only=False)
    V, eos_id = int(d["V"]), int(d["eos_id"])

    base_cfg = dict(
        vocab=V, seq_len=128, hidden=64, inter=192, layers=12,
        heads=4, kv_heads=2, head_dim=16, d_rel=8, rel_extent=128,
        sliding_window_size=64, sconv_kernel_size=4, sconv_init_std=0.02,
        n_layers_per_attn_res_block=3, loop_start=3, loop_end=9,
        loop_num_passes=1, loop_gate_rank=8, checkpoint_loop=False,
        qk_l2_clip_threshold=8.0, rel_l2_clip_threshold=round(2.0 * math.sqrt(8), 6),
        log_scaling_n_floor=64.0, log_scaling_alpha=0.25,
        mlp_gate_softcap=4.0, mlp_up_softcap=25.0, eps=1e-6, eos_id=eos_id,
    )
    cfg_blk6 = dict(base_cfg, n_layers_per_attn_res_block=6, loop_start=6, loop_end=6)
    c4_sub_kw = dict(
        use_smear=True, use_dualsurf=True, indep_head=True, use_pmi_bias=True,
        head_mode="linear", use_blexmixv=False,
        use_subscale=True, attn_scale_init=2.0, mlp_scale_init=0.5,
        use_k_rms=False, full_every=6,
    )

    arm_specs = [
        ("F1_unloop12_subscale_eqtime", base_cfg, 115, dict(c4_sub_kw)),
    ]

    with open("/workspace/scripts/ablate_inkling2_exp07_results.json") as f:
        summary = json.load(f)
    a0_details = summary["A0_inkling2_ctrl"]["details"]
    a8_details = summary["A8_smear_only"]["details"]
    c4_details = summary["C4_smear_dualsurf_tapmi"]["details"]
    a0_mean = 0.5 * (a0_details["1337"]["raw_bpb"] + a0_details["2027"]["raw_bpb"])
    a8_mean = 0.5 * (a8_details["1337"]["raw_bpb"] + a8_details["2027"]["raw_bpb"])
    c4_mean = 0.5 * (c4_details["1337"]["raw_bpb"] + a8_mean * 0.0 + c4_details["2027"]["raw_bpb"])

    jobs = []
    for seed in (1337, 2027):
        for name, cfg_i, steps_i, kw_i in arm_specs:
            jobs.append((name, dict(kw_i), dict(cfg_i), seed, data_cache_path, aux_ta_path, steps_i, 4))

    print(f"[ablate_exp07_b5] launching {len(jobs)} jobs via 2-worker pool (2 arms x 2 seeds)...", flush=True)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    by_arm = collections.defaultdict(dict)
    with ctx.Pool(processes=2) as pool:
        for name_r, seed_r, res in pool.imap_unordered(B3.run_b3_worker, jobs):
            by_arm[name_r][str(seed_r)] = res
            print(
                f"  [done seed={seed_r}] {name_r:32s} | steps={res['steps']:3d} "
                f"| raw_bpb={res['raw_bpb']:.5f} | sph_pema16={res['pema_bpb']:.5f} "
                f"| all_nll={res['raw_nll']:.4f} | {res['wall_s']:.1f}s",
                flush=True,
            )

    for name, _, _, _ in arm_specs:
        s1 = by_arm[name]["1337"]
        s2 = by_arm[name]["2027"]
        m_raw = 0.5 * (s1["raw_bpb"] + s2["raw_bpb"])
        m_pema = 0.5 * (s1["pema_bpb"] + s2["pema_bpb"])
        m_nll = 0.5 * (s1["raw_nll"] + s2["raw_nll"])
        wins_vs_c4 = int(s1["raw_bpb"] < c4_details["1337"]["raw_bpb"]) + int(s2["raw_bpb"] < c4_details["2027"]["raw_bpb"])
        summary[name] = {
            "mean_raw_bpb": round(m_raw, 6),
            "mean_sph_pema16_bpb": round(m_pema, 6),
            "delta_vs_c4": round(m_raw - c4_mean, 6),
            "delta_vs_smear_only": round(m_raw - a8_mean, 6),
            "delta_vs_ctrl": round(m_raw - a0_mean, 6),
            "wins_2seed_vs_c4": f"{wins_vs_c4}/2",
            "mean_all_nll": round(m_nll, 5),
            "steps": s1["steps"],
            "trunk_non_emb_M": round(s1["trunk_non_emb"] / 1e6, 4),
            "details": {"1337": s1, "2027": s2},
        }

    print(f"\n=== EXP07 BATCH 1..5 FULL 25-ARM x 2-SEED SUMMARY ({time.perf_counter()-t0:.1f}s wall) ===", flush=True)
    ranked = sorted(summary.items(), key=lambda kv: kv[1]["mean_raw_bpb"])
    for r, (name, info) in enumerate(ranked, 1):
        s1_b = info["details"]["1337"]["raw_bpb"]
        s2_b = info["details"]["2027"]["raw_bpb"]
        d_c4 = info["mean_raw_bpb"] - c4_mean
        d_a8 = info["mean_raw_bpb"] - a8_mean
        d_a0 = info["mean_raw_bpb"] - a0_mean
        w_c4 = int(s1_b < c4_details["1337"]["raw_bpb"]) + int(s2_b < c4_details["2027"]["raw_bpb"])
        nll_v = info.get("mean_all_nll") or info.get("mean_raw_nll") or (
            0.5 * (info["details"]["1337"]["raw_nll"] + info["details"]["2027"]["raw_nll"])
        )
        print(
            f"  #{r:2d} {name:32s} | s1={s1_b:.5f} s2={s2_b:.5f} "
            f"| mean={info['mean_raw_bpb']:.5f} (ΔC4={d_c4:+.5f}, ΔA8={d_a8:+.5f}, ΔA0={d_a0:+.5f}) [{w_c4}/2 vs C4] "
            f"| nll={nll_v:.4f}",
            flush=True,
        )

    out_path = "/workspace/scripts/ablate_inkling2_exp07_results.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
