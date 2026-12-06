#!/usr/bin/env python3
"""Deterministic parser & `#aad67c1 #37/#38` + `Rule 12` markdown readout formatter for
`sr-54/a9-w2-rs-opt/live12b_a4_bench` (`Job 12`: `sr54_a9_w2_live12b_bench_v1.tar.gz`).

Accepts either:
  1. `a9_w2_live12b_report.json` (full structured JSON),
  2. `sandboxctl status <job_id>` JSON (extracts `log_tail`), or
  3. Plain `train.log` text containing `A9_UNIT_CKPT`, `A9_PARITY_200`, `A9_MID_SHAPES_GD_G1`,
     `A9_1P2B_ABBA_SUMMARY`, `A9_1P2B_PARITY_40`, `A9_1P2B_ABLATIONS`, and `A9_1P2B_RS_SWEEP`.
"""
from __future__ import annotations

import argparse
import json
import sys


PREFIX_KEYS = (
    "A9_UNIT_CKPT",
    "A9_PARITY_200",
    "A9_MID_SHAPES_GD_G1",
    "A9_1P2B_ABBA_SUMMARY",
    "A9_1P2B_PARITY_40",
    "A9_1P2B_ABLATIONS",
    "A9_1P2B_RS_SWEEP",
    "A9_1P2B_BEST_BUCKET",
    "TRAIN_DONE",
)


def parse_input(raw_text: str) -> dict:
    stripped = raw_text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if "live_1p2b_gda2_host_sac_full_A4" in obj:
                g = obj["live_1p2b_gda2_host_sac_full_A4"]
                return {
                    "A9_UNIT_CKPT": obj.get("unit_ckpt"),
                    "A9_PARITY_200": obj.get("parity_200_130m"),
                    "A9_MID_SHAPES_GD_G1": obj.get("mid_shapes_gd_g1"),
                    "A9_1P2B_ABBA_SUMMARY": g.get("abba_summary"),
                    "A9_1P2B_PARITY_40": g.get("live_ckpt_40step_parity"),
                    "A9_1P2B_ABLATIONS": g.get("ablations_from_snap20"),
                    "A9_1P2B_RS_SWEEP": g.get("rs_bucket_sweep"),
                    "A9_1P2B_BEST_BUCKET": g.get("confirmed_best_bucket"),
                }
            if "log_tail" in obj and isinstance(obj["log_tail"], str):
                raw_text = obj["log_tail"]
        except json.JSONDecodeError:
            pass

    parsed: dict = {}
    for line in raw_text.splitlines():
        s = line.strip()
        for pk in PREFIX_KEYS:
            prefix = pk + " "
            if s.startswith(prefix):
                parsed[pk] = json.loads(s[len(prefix) :])
    return parsed


def format_markdown(d: dict, commit_ref: str) -> str:
    out: list[str] = []
    s12 = d.get("A9_1P2B_ABBA_SUMMARY") or {}
    p40 = d.get("A9_1P2B_PARITY_40") or {}
    mid = d.get("A9_MID_SHAPES_GD_G1") or {}
    p200 = d.get("A9_PARITY_200") or {}
    abl = d.get("A9_1P2B_ABLATIONS") or {}
    swp = d.get("A9_1P2B_RS_SWEEP") or []

    out.append(f"### Area A9 Wave-2 Host-Checkable Readout (`{commit_ref}`)")
    if s12:
        off_ms = s12["off_median_ms_mean"]
        w2_ms = s12["a9_w2_median_ms_mean"]
        w1_ms = s12["a9_w1_v103_median_ms_mean"]
        out.append("")
        out.append(
            f"**Headline (`1.2B` `gd_a2 + host sac_full + A4[scan_r32_u1_w1]` @ `steps 41,980..42,019 / 59,971`)**: "
            f"**`{s12['w2_speedup_x']:.4f}x` faster** (`{off_ms:.3f} -> {w2_ms:.3f} ms/step`, "
            f"`{s12['w2_vs_off_delta_ms']:+.3f} ms/step`; `{s12['w2_vs_w1_delta_ms']:+.3f} ms/step` vs Wave-1 `{w1_ms:.3f} ms/step`), "
            f"Peak reserved `{s12['off_peak_reserved_gb']:.3f} -> {s12['a9_w2_peak_reserved_gb']:.3f} GiB` "
            f"(`{s12['reserved_delta_gb']:+.3f} GiB`, persistent `{s12['persistent_alloc_delta_gb']:+.3f} GiB`, "
            f"`<= 72.0 GiB`: `{s12['reserved_le_72gb_pass']}`)."
        )
        out.append("")
        out.append("| Stack on `1.2B` (`step 41,980..42,019`) | Median `ms/step` | Delta `ms` | Speedup | Peak Reserved `GiB` (`r0..r7`) | Persistent `GiB` |")
        out.append("|---|---:|---:|---:|---|---:|")
        r_off = s12.get("off_per_rank_reserved_gb_arm0", [])
        r_w2 = s12.get("a9_w2_per_rank_reserved_gb_arm0", [])
        out.append(
            f"| `OFF` (`gd_a2 + host sac_full + A4`) | `{off_ms:.3f}` | `0.000` | `1.0000x` | "
            f"`{s12['off_peak_reserved_gb']:.3f}` (`{r_off}`) | `{s12['off_persistent_alloc_gb']:.3f}` |"
        )
        out.append(
            f"| `A9 Wave-1 v10.3` (`6ad47190b`) | `{w1_ms:.3f}` | `{s12['w1_vs_off_delta_ms']:+.3f}` | `{s12['w1_speedup_x']:.4f}x` | "
            f"`{s12['a9_w1_peak_reserved_gb']:.3f}` | — |"
        )
        out.append(
            f"| **`A9 Wave-2`** (`Part A v5 + B v8.1 + C v3.1`) | **`{w2_ms:.3f}`** | **`{s12['w2_vs_off_delta_ms']:+.3f}`** | "
            f"**`{s12['w2_speedup_x']:.4f}x`** | **`{s12['a9_w2_peak_reserved_gb']:.3f}`** (`{r_w2}`) | "
            f"**`{s12['a9_w2_persistent_alloc_gb']:.3f}`** (`{s12['persistent_alloc_delta_gb']:+.3f}`) |"
        )
        if s12.get("reverse_hotswap_step61_abs_dloss") is not None:
            out.append(
                f"- **Reverse `step 42,020` Hot-Swap (`A9 Wave-2 -> Stock`)**: `|dLoss| = {s12['reverse_hotswap_step61_abs_dloss']:.3e}`, "
                f"`b0_ag_stats_w2 = {s12.get('b0_ag_stats_w2')}`, `sac_trace = {s12.get('step2_stripped_sac_trace')}`."
            )

    if p40:
        out.append("")
        out.append("#### `1.2B` 40-Step Live-Checkpoint Rerun & Cross Pairs (`#aad67c1 #37/#38`)")
        out.append("| Pair | Step-1 `|dLoss|` | Max `|dLoss|` (40 steps) | Final `|dLoss|` | RMS `dLoss` |")
        out.append("|---|---:|---:|---:|---:|")
        for label, st in (
            ("`OFF_0` vs `OFF_1` (live rerun spread)", p40["off_rerun"]),
            ("`A9_W2_0` vs `A9_W2_1` (Wave-2 rerun spread)", p40["a9_w2_rerun"]),
            ("`A9_W1_0` vs `A9_W1_1` (Wave-1 rerun spread)", p40["a9_w1_v103_rerun"]),
            *(
                (f"`{k}` (cross pair)", v)
                for k, v in sorted((p40.get("cross_pairs_w2") or {}).items())
            ),
        ):
            out.append(
                f"| {label} | `{st['step1_abs_dloss']:.3e}` | `{st['max_abs_dloss_40']:.6f}` | "
                f"`{st['final_abs_dloss_40']:.6f}` | `{st['rms_dloss_40']:.6f}` |"
            )

    if mid or p200:
        out.append("")
        out.append("#### Multi-Shape `gd_g1` Ladder (`130M`, `300M`, `520M`) & 200-Step `seed=0` Parity (`Rule 12`)")
        out.append("| Shape | Stock `ms/step` | `A9 Wave-2` `ms/step` | Speedup | Step-1 `|dLoss|` | Max `|dLoss|` | Final `|dLoss|` |")
        out.append("|---|---:|---:|---:|---:|---:|---:|")
        w2_200 = (p200.get("wave2_vs_off") or {}) if p200 else {}
        if w2_200:
            r_ms = w2_200["ref_21_200_ms"]["median"]
            c_ms = w2_200["cand_21_200_ms"]["median"]
            out.append(
                f"| `130M` (200-step `seed=0`) | `{r_ms:.3f}` | `{c_ms:.3f}` | `{w2_200['speedup_200_x']:.4f}x` | "
                f"`{w2_200['step1_abs_dloss_glob']:.3e}` | `{w2_200['max_abs_dloss_glob_200']:.6f}` | "
                f"`{w2_200['final_abs_dloss_glob_200']:.6f}` |"
            )
        for s_tag in ("300m", "520m"):
            if s_tag in mid:
                ms_d = mid[s_tag]
                out.append(
                    f"| `{s_tag.upper()}` (`gd_g1` `ABBA`) | `{ms_d['off_median_ms_mean']:.3f}` | "
                    f"`{ms_d['a9_w2_median_ms_mean']:.3f}` | `{ms_d['w2_speedup_x']:.4f}x` | "
                    f"`{ms_d['step1_abs_dloss']:.3e}` | `{ms_d['max_abs_dloss_30']:.6f}` | — |"
                )

    if abl:
        out.append("")
        out.append("#### `1.2B` Component Ablations & Rule 13 RS Bucket Sweep")
        for k in ("a9_w2_unsplit_b0", "part_bc_w2_no_rs", "part_a_v5_only"):
            if k in abl:
                a = abl[k]
                out.append(
                    f"- `{k}`: median `{a['ms_summary']['median']:.3f} ms/step`, "
                    f"peak reserved `{a['reserved_gb']:.3f} GiB`"
                )
        for b in swp:
            out.append(
                f"- RS bucket `lpb={b['lpb']}, tail_l0={b['tail_l0']}` (`{b['bucket_fp32_mb']} MiB`, "
                f"`{b['num_rs_buckets']}` buckets, auto=`{b['is_auto']}`): "
                f"median `{b['ms_summary']['median']:.3f} ms/step`, reserved `{b['reserved_gb']:.3f} GiB`"
            )

    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_path", help="Path to a9_w2_live12b_report.json, sandboxctl status JSON, or train.log")
    ap.add_argument("--commit", default="origin/sr-54/a9-w2-rs-opt", help="Git branch@commit tag for header")
    args = ap.parse_args()
    with open(args.input_path, "r", encoding="utf-8") as f:
        raw = f.read()
    parsed = parse_input(raw)
    if not parsed:
        raise SystemExit(f"No A9 readout records found in {args.input_path}")
    print(format_markdown(parsed, args.commit))


if __name__ == "__main__":
    main()
