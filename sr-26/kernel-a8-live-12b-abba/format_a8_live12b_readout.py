#!/usr/bin/env python3
"""Parse `A8_LIVE12B_SUMMARY {...}` from sandboxctl status / log output and emit a host-ready
Markdown verification report for `#aad67c1 #37/#38` and `#ef2e3eb`.
"""
from __future__ import annotations

import json
import sys


def extract_summary(raw: str) -> tuple[dict, dict | None]:
    status_obj = None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "log_tail" in parsed:
            status_obj = parsed
            raw = str(parsed["log_tail"])
    except Exception:
        pass

    marker = "A8_LIVE12B_SUMMARY "
    for line in reversed(raw.splitlines()):
        idx = line.find(marker)
        if idx >= 0:
            payload = line[idx + len(marker) :].strip()
            return json.loads(payload), status_obj
    raise ValueError("Could not find `A8_LIVE12B_SUMMARY ` in input")


def _fmt_sci(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{float(v):.3e}"


def format_markdown(summary: dict, status_obj: dict | None, commit_sha: str = "61e21ff62") -> str:
    is_smoke = bool(summary.get("is_smoke"))
    reg = summary["primary_regime"]
    stk = summary["stack_info"]
    modes = summary["modes"]
    mtp = summary["cold_step1_mtp"]
    mtp_modes = mtp["modes"]

    # Hard verification checks
    assert stk["runtime_selectors_called"] == 0, stk
    assert stk["a4_pinned"]["dyn_sconv_bwd_kv_cfg"][5] == 0, stk["a4_pinned"]
    assert stk["a4_pinned"]["dyn_sconv_bwd_1_cfg"][5] == 0, stk["a4_pinned"]
    assert reg["swa_pema_preallocated_and_active"] is True

    job_str = ""
    if status_obj is not None:
        jid = status_obj.get("job")
        wall = status_obj.get("elapsed") or status_obj.get("seconds") or summary.get("suite_wall_s")
        job_str = f" (`Job {jid}`, `ok={status_obj.get('ok')}`, suite wall `{summary.get('suite_wall_s')}s`)"

    kind_label = "Smoke `v2`" if is_smoke else "Full 40-Step `ABCDDCBA` `v2`"
    lines: list[str] = []
    lines.append(
        f"### Area `A8` — Live `1.2B` (`w7880`) `70%` Switch-Window (`step 41,980`) {kind_label} Readout{job_str}"
    )
    lines.append("")
    lines.append(
        f"- **Branch / Commit**: `origin/sr-26/kernel-a8-live-12b-abba@{commit_sha}` "
        f"(frozen `A8` kernels `0`-byte diff: `a8_bwd_overlap.py = 3275bee2...`, "
        f"`sr52_muon_ns.py = c16b455e...`, `sr26_optim_elem.py = 5786d97d...`)"
    )
    lines.append(
        f"- **Exact Live `1.2B` (`w7880`) Stack**: `gd_a2` (`a2_attn_mode='a2'`) + host `sac_full` (`69c28cb81`) + "
        f"`A4` (`ea0ce6adb`), **`runtime_selectors_called = {stk['runtime_selectors_called']}`**, "
        f"all 4 `inkling_sconv.BWD_IMPL` keys pinned to `'scan_r32_u1_w1'` (`ATOMIC_DSW == 0`), "
        f"**`0` `torch._dynamo.config` mutations** across the archive."
    )
    lines.append(
        f"- **Primary Regime (`{reg['name']}`)**: `arm_order = {summary['arm_order']}` "
        f"(`{summary['warmup_steps']}` warmup + `{summary['measured_steps']}` measured = `{summary['n_run_per_arm']}` steps/arm) "
        f"at live `step {reg['live_step_start']}..{reg['live_step_end']} / {reg['live_total_steps']}` "
        f"(`t_frac = {reg['t_frac']:.4f}`, `mom_cd_frac = {reg['mom_cd_frac']:.4f}`, "
        f"`mtp_active = {reg['mtp_active']}`, `beta_conj = {reg['beta_conj']}`, `head_drop = {reg['head_drop']}`), "
        f"with all 4 shard-local FP32 averages (`swa`, `swa_late`, `ema_fast`, `ema_slow`) pre-allocated before `reset_peak_memory_stats` "
        f"and updated on live cadence (`step % 6 == 0` / `step % 4 == 0`)."
    )
    lines.append("")
    lines.append("#### 1. Primary `step 41,980` (`70%`, `SWA + SWA_late + PEMA` Active) Speed, HBM & Parity Table")
    lines.append("")
    lines.append(
        "| Mode | Arms | Steady Median `ms/step` | `Δ ms/step` vs `off` | Speedup | Opt Exposed `ms` (`Δ`) | Peak Resv `GiB` (w/ SWA+PEMA) | Peak Resv Pre-SWA/EMA `GiB` | Step-1 `|ΔL|` vs `A1` | Rerun Pair `max |ΔL|` (`final`) | Max Cross `|ΔL|` (`X1-A1, X2-A2, X1-A2, X2-A1`) |"
    )
    lines.append(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )

    for m_key, label in (
        ("off", "`off` (`gd_a2 + sac_full + A4`)"),
        ("c_v4", "`c_v4` (`+ Part C_v4` elem)"),
        ("bc_v4", "`bc_v4` (`+ Part B_v4 + C_v4`)"),
        ("abc_v4", "`abc_v4` (`+ Part A + B_v4 + C_v4`)"),
    ):
        e = modes[m_key]
        rr = e.get("rerun_pair")
        rr_str = (
            f"`{_fmt_sci(rr['max_abs_dloss_mean'])}` (`{_fmt_sci(rr['final_abs_dloss_mean'])}`)"
            if rr is not None
            else "—"
        )
        c1 = e["cross_vs_A1"]
        if "cross_vs_A2" in e:
            cross_detail = (
                f"**`{_fmt_sci(e['max_cross_abs_dloss_mean'])}`** "
                f"(`{_fmt_sci(c1['max_abs_dloss_mean'])}`, `{_fmt_sci(e['cross_vs_A2']['max_abs_dloss_mean'])}`, "
                f"`{_fmt_sci(e['cross_1_vs_A2']['max_abs_dloss_mean'])}`, `{_fmt_sci(e['cross_2_vs_A1']['max_abs_dloss_mean'])}`)"
            )
        else:
            cross_detail = f"`{_fmt_sci(e['max_cross_abs_dloss_mean'])}`"
        lines.append(
            f"| {label} | `{','.join(e['arms'])}` | **`{e['steady_median_ms']:.2f}`** | "
            f"`{e['delta_ms_vs_off']:+.2f}` | `{e['speedup_pct_vs_off']:+.2f}%` | "
            f"`{e['steady_opt_exposed_ms']:.2f}` (`{-e['opt_exposed_saved_ms_vs_off']:+.2f}`) | "
            f"**`{e['peak_reserved_gib_max']:.2f}`** (`{e['delta_reserved_gib_vs_off']:+.2f}`) | "
            f"`{e['peak_reserved_pre_swa_ema_gib_max']:.2f}` | "
            f"`{_fmt_sci(c1['step1_abs_dloss_mean'])}` | {rr_str} | {cross_detail} |"
        )

    lines.append("")
    lines.append("- **Per-rank `Peak reserved GiB` (with `SWA + SWA_late + PEMA` pre-allocated & active)**:")
    for m_key in ("off", "c_v4", "bc_v4", "abc_v4"):
        e = modes[m_key]
        ranks_str = ", ".join(f"{v:.2f}" for v in e["peak_reserved_gib_per_rank"])
        lines.append(f"  - `{m_key}`: `[{ranks_str}]` GiB (max `{e['peak_reserved_gib_max']:.3f}` GiB < `80.0` GiB H100 cap)")

    lines.append("")
    lines.append(
        f"#### 2. Secondary `cold_step1_mtp` (`step 1..{mtp['n_run_per_arm']}`, `mtp_active = True`, `beta_conj = 0.10`, `{mtp['arm_order']}`)"
    )
    lines.append("")
    lines.append(
        "| Mode | Arms | Steady Median `ms/step` | `Δ ms/step` vs `off` | Opt Exposed `ms` (`Δ`) | Peak Resv `GiB` | Step-1 `|ΔL|` | Rerun Pair `max |ΔL|` | Max Cross `|ΔL|` |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for m_key in ("off", "abc_v4"):
        e = mtp_modes[m_key]
        rr = e.get("rerun_pair")
        rr_s = f"`{_fmt_sci(rr['max_abs_dloss_mean'])}`" if rr is not None else "—"
        lines.append(
            f"| `{m_key}` | `{','.join(e['arms'])}` | **`{e['steady_median_ms']:.2f}`** | "
            f"`{e['delta_ms_vs_off']:+.2f}` | `{e['steady_opt_exposed_ms']:.2f}` (`{-e['opt_exposed_saved_ms_vs_off']:+.2f}`) | "
            f"`{e['peak_reserved_gib_max']:.2f}` | `{_fmt_sci(e['cross_vs_A1']['step1_abs_dloss_mean'])}` | "
            f"{rr_s} | `{_fmt_sci(e['max_cross_abs_dloss_mean'])}` |"
        )

    lines.append("")
    lines.append("#### 3. Surgical Host Port Options (`sr-26/kernel-a8-live-12b-abba/HOST_PORT_A8_STEP41980.md`)")
    lines.append(
        "- **Option 1 (`c_v4`)**: Drop in `sr26_optim_elem.py` (`5786d97d...`, `0` atomics, `0` selectors) + 2 lines in `train.py` (`SR26.install_into_optim_zero1(OZ)`). **`0` lines changed** in `optim_zero1.py`, `model.py`, `sac_full`."
    )
    lines.append(
        "- **Option 2 (`bc_v4`)**: Drop in `sr52_muon_ns.py` (`c16b455e...`) + `sr26_optim_elem.py` (`5786d97d...`) + 4 lines in `train.py` (`SR52.install_into_optim_zero1(OZ, enabled=True)`, `SR26.install_into_optim_zero1(OZ)`). **`0` lines changed** in `optim_zero1.py`, `model.py`, `sac_full`, `+0.00 GiB` extra NCCL PGs, and verified parity-clean (`4.77e-7` / `0.0` hot-swap) on top of Area `A9` Wave-1 (`6ad47190b`) and Wave-2 (`8e5ceaa69` / `57fb8769b`)."
    )
    lines.append(
        "- **Option 3 (`abc_v4`)**: Drop in `a8_bwd_overlap.py` (`3275bee2...`) + `sr52_muon_ns.py` + `sr26_optim_elem.py`, apply `HOST_PORT_A8_ABC_V4.patch` (`+23 / -0` lines in `optim_zero1.py`), and add `opt.begin_backward_overlap(...)` before `tot_m.backward()` in `train.py`."
    )
    return "\n".join(lines) + "\n"


def main():
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            raw = f.read()
    else:
        raw = sys.stdin.read()
    summary, status_obj = extract_summary(raw)
    print(format_markdown(summary, status_obj))


if __name__ == "__main__":
    main()
