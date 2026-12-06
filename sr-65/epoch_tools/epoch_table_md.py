#!/usr/bin/env python3
"""Render git-bug-safe (no leading '#') `[EPOCH]` Markdown summary tables from `arms_live.json` and `pass_ends_live.json`."""
import argparse
import json
import subprocess
import sys


ARM_CFG = {
    "A1": (0.10, 1, "scratch"),
    "A2": (0.10, 2, "scratch"),
    "A3": (0.10, 2, "continue"),
    "A4": (0.20, 1, "scratch"),
    "B1": (0.05, 1, "scratch"),
    "B2": (0.05, 2, "scratch"),
    "B3": (0.20, 2, "scratch"),
    "B4": (0.40, 1, "scratch"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="/workspace/epoch_runs/arms_live.json")
    ap.add_argument("--pass-ends", default="/workspace/epoch_runs/pass_ends_live.json")
    args = ap.parse_args()

    arms = json.load(open(args.arms, "r", encoding="utf-8"))
    if "arms" in arms and isinstance(arms["arms"], dict):
        arms = arms["arms"]
    try:
        pe = json.load(open(args.pass_ends, "r", encoding="utf-8"))
    except Exception:
        pe = {}

    order = [
        "B1_s0", "B1_s1", "B2_s0", "B2_s1",
        "A1_s0", "A1_s1", "A2_s0", "A2_s1", "A3_s0", "A3_s1", "A4_s0", "A4_s1",
        "B3_s0", "B3_s1", "B4_s0", "B4_s1",
    ]
    keys = [k for k in order if k in arms] + [k for k in sorted(arms) if k not in order]

    lines = [
        "**1. Completed `[EPOCH]` Arms**",
        "",
        "| Arm | Run (`agent job`) | `U` | Passes | Mode | Steps | `tool_args` | `dev_bpb` | `tool_call` | `reply` | Final `args_nll` | `total_s` |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in keys:
        r = arms[k]
        arm_name, s_str = k.split("_s")
        u, p, m = ARM_CFG.get(arm_name, (0.0, 0, ""))
        pe_list = pe.get(k) or []
        nll_s = f"`{pe_list[-1]['args_nll_last200']:.6f}`" if pe_list else "`n/a`"
        lines.append(
            f"| **`{arm_name} s{s_str}`** | `{r.get('id')}` (`{r.get('agent')} j{r.get('job')}`) | `{u:.2f}` | `{p}` | `{m}` | "
            f"`{r.get('steps')}` | **`{r['dev_bpb_tool_args']:.6f}`** | `{r['dev_bpb']:.6f}` | "
            f"`{r['dev_bpb_tool_call']:.6f}` | `{r['dev_bpb_reply']:.6f}` | {nll_s} | `{r['total_seconds']:.1f}` |"
        )

    met_raw = subprocess.check_output(
        ["python3", "/workspace/epoch_metrics.py", args.arms, "--pass-ends", args.pass_ends],
        text=True,
    )
    met = json.loads(met_raw)
    ext_raw = subprocess.check_output(
        ["python3", "/workspace/epoch_extrapolate.py", args.arms],
        text=True,
    )
    ext = json.loads(ext_raw)

    fit1 = ext.get("fit_1ep_power_law")
    if fit1:
        lines.extend([
            "",
            "**2. 1-Epoch Fixed-`130M` Scaling Fit & Seed-Noise Calibration (`dev_bpb_tool_args`)**",
            f"- Form: `{fit1.get('form')}`, `E_inf = {fit1.get('e_inf', 0.0):.6f}`, "
            f"`B = {fit1.get('b', 0.0):.6f}`, `beta = {fit1.get('beta', 0.0):.4f}` (`RMSE = {fit1.get('rmse', 0.0):.2e}`)",
        ])
        u1p = ext.get("u1_ladder_predictions") or {}
        if "fresh_doubling_ceiling_U1_to_U2" in u1p:
            lines.append(
                f"- Implied fresh-doubling ceiling at `130M` (`U = 1.0 -> 2.0`): "
                f"`+{u1p['fresh_doubling_ceiling_U1_to_U2']:.6f} BPB`"
            )
        es = ext.get("empirical_seed_stats") or {}
        if es.get("n_two_seed_arms", 0) > 0:
            lines.append(
                f"- Empirical within-arm 1-seed SD (`{es['n_two_seed_arms']}` two-seed arm(s), `s1 - s0 = {es['s1_minus_s0_by_arm']}`): "
                f"`sigma_emp = {es['pooled_single_seed_sd']:.6f}` (`EPOCH.md` prior `0.0007`)"
            )

    if met["stage_a"].get("partial_scratch_per_seed"):
        lines.extend(["", "**3a. Partial Stage A (`scratch` `A2` vs `A1` & `A4`, pre-`A3`)**", ""])
        for s_id, srow in met["stage_a"]["partial_scratch_per_seed"].items():
            ta = srow["dev_bpb_tool_args"]
            db = srow["dev_bpb"]
            rp = srow["dev_bpb_reply"]
            lines.append(
                f"- **`seed {s_id}`**: `tool_args` `A1 = {ta['A1']:.6f}`, `A2 = {ta['A2']:.6f}`, `A4 = {ta['A4']:.6f}` "
                f"(`A1 - A2 = {ta['gain_repeated_A1_minus_A2']:+.6f}` vs `A1 - A4 = {ta['gain_fresh_A1_minus_A4']:+.6f}`, "
                f"**`r_scratch(0.1) = {ta['recovered_r']}`**, `A2 - A4 = {ta['pair_diff_A2_minus_A4']:+.6f}`); "
                f"`dev_bpb` `r = {db['recovered_r']}`; `reply` `r = {rp['recovered_r']}`"
            )

    if met["stage_a"].get("partial_continue_per_seed"):
        lines.extend(["", "**3b. Partial Stage A (`continue` `A3` vs `A1` & `A4`, pre-`A2`)**", ""])
        for s_id, srow in met["stage_a"]["partial_continue_per_seed"].items():
            ta = srow["dev_bpb_tool_args"]
            db = srow["dev_bpb"]
            rp = srow["dev_bpb_reply"]
            lines.append(
                f"- **`seed {s_id}`**: `tool_args` `A1 - A3 = {ta['gain_continue_A1_minus_A3']:+.6f}` vs "
                f"`A1 - A4 = {ta['gain_fresh_A1_minus_A4']:+.6f}` (**`r_continue(0.1) = {ta['recovered_r_continue']}`**); "
                f"`dev_bpb` `r_continue = {db['recovered_r_continue']}`; `reply` `r_continue = {rp['recovered_r_continue']}`"
            )

    if met["stage_a"].get("per_seed"):
        lines.extend([
            "",
            "**3. Stage A Summary (`U = 0.10`, `dev_bpb_tool_args`)**",
            "",
            "| Seed | `A1` (`1ep U`) | `A2` (`2ep scratch`) | `A3` (`2ep cont`) | `A4` (`1ep 2U`) | `A1 - A2` | `A1 - A4` | **`r(0.1)`** | `A3 - A2` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for s_id, srow in met["stage_a"]["per_seed"].items():
            ta = srow["dev_bpb_tool_args"]
            lines.append(
                f"| `s{s_id}` | `{ta['A1']:.6f}` | `{ta['A2']:.6f}` | `{ta['A3']:.6f}` | `{ta['A4']:.6f}` | "
                f"`{ta['gain_repeated_A1_minus_A2']:+.6f}` | `{ta['gain_fresh_A1_minus_A4']:+.6f}` | "
                f"**`{ta['recovered_r']}`** | `{ta['cost_continue_A3_minus_A2']:+.6f}` |"
            )
        if met["stage_a"].get("mean"):
            ta = met["stage_a"]["mean"]["dev_bpb_tool_args"]
            db = met["stage_a"]["mean"]["dev_bpb"]
            tc = met["stage_a"]["mean"]["dev_bpb_tool_call"]
            rp = met["stage_a"]["mean"]["dev_bpb_reply"]
            lines.append(
                f"| **mean** | `{ta['A1']:.6f}` | `{ta['A2']:.6f}` | `{ta['A3']:.6f}` | `{ta['A4']:.6f}` | "
                f"`{ta['gain_repeated_A1_minus_A2']:+.6f}` | `{ta['gain_fresh_A1_minus_A4']:+.6f}` | "
                f"**`{ta['recovered_r']}`** | `{ta['cost_continue_A3_minus_A2']:+.6f}` |"
            )
            lines.append(
                f"- *Multi-slice (2-seed mean)*: `dev_bpb` `r = {db['recovered_r']}` (`A3 - A2 = {db['cost_continue_A3_minus_A2']:+.6f}`); "
                f"`tool_call` `r = {tc['recovered_r']}` (`A3 - A2 = {tc['cost_continue_A3_minus_A2']:+.6f}`); "
                f"`reply` `r = {rp['recovered_r']}` (`A3 - A2 = {rp['cost_continue_A3_minus_A2']:+.6f}`)"
            )
        else:
            for s_id, srow in met["stage_a"]["per_seed"].items():
                db = srow["dev_bpb"]
                tc = srow["dev_bpb_tool_call"]
                rp = srow["dev_bpb_reply"]
                lines.append(
                    f"- *Multi-slice (`s{s_id}`)*: `dev_bpb` `r = {db['recovered_r']}` (`A3 - A2 = {db['cost_continue_A3_minus_A2']:+.6f}`); "
                    f"`tool_call` `r = {tc['recovered_r']}` (`A3 - A2 = {tc['cost_continue_A3_minus_A2']:+.6f}`); "
                    f"`reply` `r = {rp['recovered_r']}` (`A3 - A2 = {rp['cost_continue_A3_minus_A2']:+.6f}`)"
                )
        lines.append(
            "- *Schedule invariance (`A2` vs `A3`)*: total integrated `sum_lr`, `sum_lr^2`, prose/think `sum(lr*af)`, and MTP `sum(lr*lam)` match to `99.8%` (`2 int_0^1 f = int_0^2 f(u/2)`), so `A3 - A2` isolates pure Pass `0` vs Pass `1` temporal allocation (`85.1%/14.9%` vs `50%/50%` on `sum_lr^2`; `96.5%/3.5%` vs `50%/50%` on MTP)."
        )

    triples = ext.get("triples") or []
    if triples:
        lines.extend([
            "",
            "**4. Matched-Seed Scale-Dependence Triples (`U in {0.05, 0.10, 0.20}`)**",
            "",
            "| `U` | Seeds | `L_1(U)` | `L_2(U)` (`scratch`) | `L_1(2U)` | `gain_rep` | `gain_fresh` | **`r(U) ± SE`** | `m_eff` (`beta`) | `R*(U)` | `|2ep - fresh| < 0.003` |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for t in triples:
            lines.append(
                f"| `{t['U']:.2f}` | `{t.get('common_seeds')}` | `{t['L1_U']:.6f}` | `{t['L2_U_scratch']:.6f}` | "
                f"`{t['L1_2U']:.6f}` | `{t['gain_repeated']:+.6f}` | `{t['gain_fresh']:+.6f}` | "
                f"**`{t['recovered_r']} ± {t['recovered_r_se']}`** | `{t['m_eff_curved_beta']}` | "
                f"`{t['implied_R_star']}` | `{t['needs_seed1_lt_0p003']}` |"
            )
        u1p_tr = ext.get("u1_ladder_predictions") or {}
        ll_tr = u1p_tr.get("loglinear_r") or {}
        pl_tr = u1p_tr.get("powerlaw_R_star_saturation") or {}
        if "slope_per_doubling" in ll_tr:
            gam_s = (
                f"; power-law `R*(U)` exponent `gamma = {pl_tr['gamma_exponent']:+.4f} ± {pl_tr['gamma_se']:.4f}`"
                if "gamma_exponent" in pl_tr
                else ""
            )
            lines.append(
                f"- *Q3 scale-dependence WLS (`1/SE^2`)*: `dr / d(log_2 U) = {ll_tr['slope_per_doubling']:+.4f} ± {ll_tr['slope_se']:.4f}` "
                f"(`z = {ll_tr.get('z_slope')}`){gam_s}"
            )

    tmem = (met.get("train_dev_gap") or {}).get("triples_memorization") or {}
    if tmem:
        lines.extend([
            "",
            "**5. Train-vs-Dev Memorization Excess (`excess_rep_gain_bpb` & `r_train - r_dev`)**",
            "- *(Note: `args_nll_last200` averages `400` rank-0 windows = `13.1M` tokens with 1-draw `SD ~ 0.021` nats = `0.0060` BPB-equiv; `excess_rep_gain_bpb = d_train_bpb_eq - d_dev_bpb` avoids random-denominator blowup when `d_train_fresh` is small.)*",
            "",
            "| Triple | `d_train_rep` (BPB-eq) | `d_dev_rep` (BPB) | **`excess_rep_gain` (BPB)** | `r_train` | `r_dev` | `r_train - r_dev` | `2ep - fresh` (`dev`) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for lbl, tr in tmem.items():
            lines.append(
                f"| `{lbl}` | `{tr['train_gain_rep_bpb_equiv']:+.6f}` | `{tr['dev_gain_rep_bpb']:+.6f}` | "
                f"**`{tr['excess_rep_gain_bpb_equiv']:+.6f}`** | `{tr['r_train_args_nll']}` | `{tr['r_dev_bpb_tool_args']}` | "
                f"`{tr['memorization_excess_r_train_minus_r_dev']}` | "
                f"`{tr['two_pass_minus_2U_fresh_dev_bpb']:+.6f}` |"
            )

    vd = met.get("variance_decomposition") or {}
    if vd.get("fixed_seed_pass0_gpu_reruns"):
        lines.extend([
            "",
            "**5b. Fixed-Seed Pass-0 GPU-Rerun vs Between-Seed Variance Decomposition**",
            f"- Fixed-seed Pass-0 GPU-rerun SD (`A3` Pass 0 vs `A1`, identical `loader.ab[0]`): "
            f"`sigma_gpu_nll = {vd.get('sigma_gpu_args_nll')}` nats (`~{vd.get('sigma_gpu_bpb_equiv')}` BPB equiv)",
        ])
        for pair_lbl, pr in vd["fixed_seed_pass0_gpu_reruns"].items():
            lines.append(
                f"  - `{pair_lbl}`: `A1 = {pr['A1_args_nll_last200']:.6f}`, "
                f"`A3_pass0 = {pr['A3_pass0_args_nll_last200']:.6f}` (`diff = {pr['diff_args_nll_last200']:+.6f}` nats)"
            )

    u1p = ext.get("u1_ladder_predictions") or {}
    if any(k in u1p for k in ("const_r_mean", "const_R_star_muennighoff", "loglinear_r", "powerlaw_R_star_saturation")):
        rho_c = u1p.get("continue_over_scratch_gain_ratio_at_U0p10")
        cont_pen = u1p.get("continue_penalty_at_U0p10")
        rho_hdr = f", `rho={rho_c:.3f}`" if rho_c is not None else ""
        lines.extend([
            "",
            "**6. `U = 1.00` (`62.9B`) `130M` 2nd-Epoch Extrapolations (`L_1(1.0) = 0.131600`)**",
            "",
            f"| Extrapolation Law | Predicted `r(1.0)` | Predicted 2nd-Epoch Gain | Predicted `130M` `2ep scratch` | `2ep continue` (prop{rho_hdr}) | `2ep continue` (add `+(A3-A2)`) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for law_key, law_lbl, r_field in (
            ("const_r_mean", "Constant mean `r`", "assumed_r_at_U1"),
            ("const_R_star_muennighoff", "Constant `R*` (Muennighoff)", "pred_r_at_U1"),
            ("loglinear_r", "Log-linear `r(U)`", "extrapolated_r_U1_clamped"),
            ("powerlaw_R_star_saturation", "Power-law `R*(U)` saturation", "pred_r_at_U1"),
        ):
            if law_key in u1p and "pred_L2_U1_scratch" in u1p[law_key]:
                lw = u1p[law_key]
                l2_scr = lw["pred_L2_U1_scratch"]
                c_prop = lw.get("pred_L2_U1_continue_proportional")
                c_add = lw.get("pred_L2_U1_continue_additive")
                if c_add is None and cont_pen is not None:
                    c_add = l2_scr + cont_pen
                l2_prop_s = f"**`{c_prop:.6f}`**" if c_prop is not None else "`n/a`"
                l2_add_s = f"`{c_add:.6f}`" if c_add is not None else "`n/a`"
                lines.append(
                    f"| {law_lbl} | `{lw.get(r_field):.4f}` | `-{lw['pred_gain_2nd_epoch_U1']:.6f}` | "
                    f"**`{l2_scr:.6f}`** | {l2_prop_s} | {l2_add_s} |"
                )

    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
