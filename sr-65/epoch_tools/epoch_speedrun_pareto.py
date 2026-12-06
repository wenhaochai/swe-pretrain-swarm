#!/usr/bin/env python3
"""
Compute the Speedrun Pareto Frontier (`total_seconds` to achieve `Dev AgenticBPB <= 0.100`
and safety-buffered `<= 0.0985`) across (N, U, E), comparing:
  1. Submodular Mixed-Partial Law (calibrated on Inkling 2 10%->90% trajectory narrowing)
  2. Additive Hoffman Chinchilla Law (N-independent finite-data penalty B * U^(-0.4885))
  3. Direct Un-Cooled Trajectory x Empirical WSD Cooldown Factor (zero cross-N functional assumption)
Also produces falsifiable Stage-B pre-registrations for B1_s0 (U=0.05) and B4_s0 (U=0.40).
"""
import json
import math
import numpy as np


INKLING_TRAJ = {
    "130M": {0.10: 0.2357, 0.40: 0.1997, 0.50: 0.1865, 0.60: 0.1741, 0.70: 0.1627, 0.80: 0.1532, 0.90: 0.1427, 1.00: 0.1316},
    "300M": {0.10: 0.2044, 0.30: 0.1855, 0.40: 0.1713, 0.50: 0.1576, 0.60: 0.1446, 0.70: 0.1345, 0.80: 0.1254, 0.90: 0.1158, 1.00: 0.1061},
    "520M": {0.10: 0.1785, 0.20: 0.1708, 0.30: 0.1568, 0.40: 0.1436, 0.50: 0.1307, 0.60: 0.1190, 0.70: 0.1096, 0.80: 0.1015, 0.90: 0.0937, 1.00: 0.0864},
    "1.2B": {0.10: 0.1551, 0.20: 0.1483, 0.30: 0.1350, 0.40: 0.1237, 0.50: 0.1131, 0.60: 0.1041},
}

# Measured step counts at U=1.0, step times on 8xH100, and fixed prep+compile+score overheads:
SHAPES = {
    "130M": {
        "steps_U1": 119943,
        "step_s_live": 0.1867,     # Unified A4 + G1 (#dbc99fe #24)
        "overhead_s": 350.0,       # ~320s prep/compile + ~29s score
        "L1_U1": 0.1316,
        "c_submod": 0.010184,
    },
    "300M": {
        "steps_U1": 119943,        # N=65536 per rank (B=16) or 59971 at B=32; 315.56 ms at B=16 (#dbc99fe #24)
        "step_s_live": 0.3156,
        "overhead_s": 400.0,
        "L1_U1": 0.1061,
        "c_submod": 0.010184 * 0.9527,
    },
    "520M_g1_a4": {
        "steps_U1": 59971,         # B=32 (1.0486M tok/step)
        "step_s_live": 1.7215,     # G1 + full ckpt + A4 (#dbc99fe #24)
        "overhead_s": 500.0,
        "L1_U1": 0.0864,           # Measured #10011f2 #46 (w7879, step 59,971)
        "c_submod": 0.010184 * 0.8847,
    },
    "520M_a2_sac_a4": {
        "steps_U1": 59971,
        "step_s_live": 1.3340,     # Projected with gd_a2 + sac_full + A4 (~1.29x over G1+A4)
        "overhead_s": 500.0,
        "L1_U1": 0.0864,           # Measured #10011f2 #46 (w7879, step 59,971)
        "c_submod": 0.010184 * 0.8847,
    },
    "1.2B_live": {
        "steps_U1": 59971,
        "step_s_live": 2.6370,     # Live w7880 step 36,000 (#10011f2 #47): gd_a2 + host sac_full + A4 (2.631s bench)
        "overhead_s": 620.0,
        "L1_U1": 0.0775,           # Projected from 10%..60% gap narrowing vs 520M (-0.0234 -> -0.0149 at 60%=0.1041)
        "c_submod": 0.010184 * 0.7454,
    },
}

BETA = 0.4885
C_ADD = 0.010184


def interp_traj(sz, u):
    pts = sorted(INKLING_TRAJ[sz].items())
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if u <= xs[0]:
        return ys[0]
    if u >= xs[-1]:
        return ys[-1]
    return float(np.interp(u, xs, ys))


def wsd_cooldown_ratio_130m(u):
    """
    Ratio L_cooled(130M, u) / L_uncooled_traj(130M, u), where L_cooled(130M, u) = 0.121416 + 0.010184 * u^(-0.4885).
    At u=0.10: 0.15278 / 0.2357 = 0.6482 (empirical!).
    At u=0.40: 0.13736 / 0.1997 = 0.6878 (pre-registered test for B4_s0!).
    At u=1.00: 0.13160 / 0.1316 = 1.0000 (exact!).
    """
    l_cool = 0.121416 + C_ADD * (u ** (-BETA))
    l_uncool = interp_traj("130M", u)
    return l_cool / l_uncool


def solve_u_power(l1_u1, c_coeff, target_bpb):
    # l1_u1 + c_coeff * (u^(-BETA) - 1) = target_bpb
    if l1_u1 >= target_bpb:
        return None
    rhs = 1.0 + (target_bpb - l1_u1) / c_coeff
    return float(rhs ** (-1.0 / BETA))


def solve_u_traj_cooldown(base_sz, target_bpb):
    # Find smallest u in [0.10, 1.00] where interp_traj(base_sz, u) * wsd_cooldown_ratio_130m(u) <= target_bpb
    max_u = max(INKLING_TRAJ[base_sz].keys())
    for u in np.linspace(0.10, max_u, 901):
        pred = interp_traj(base_sz, float(u)) * wsd_cooldown_ratio_130m(float(u))
        if pred <= target_bpb:
            return float(u), float(pred)
    return None, None


def main():
    # 1. Stage-B pre-registration check on 130M WSD cooldown factor:
    prereg_130m = {}
    for arm, u in (("B1_s0", 0.05), ("A1_s0_measured", 0.10), ("A4_mean_measured", 0.20), ("B4_s0", 0.40), ("Full_1ep_measured", 1.00)):
        l_cool = 0.121416 + C_ADD * (u ** (-BETA))
        l_unc = interp_traj("130M", u) if u >= 0.10 else None
        prereg_130m[arm] = {
            "U": u,
            "pred_cooled_bpb": round(l_cool, 6),
            "uncooled_traj_bpb": round(l_unc, 4) if l_unc is not None else None,
            "cooldown_ratio": round(l_cool / l_unc, 4) if l_unc is not None else None,
            "cooldown_drop_bpb": round(l_unc - l_cool, 5) if l_unc is not None else None,
        }

    # 2. Compute U* and total_seconds across shapes for target <= 0.1000 and <= 0.0985:
    frontier = {}
    for target in (0.1000, 0.0985):
        key_t = f"target_{target:.4f}"
        frontier[key_t] = {}
        for name, cfg in SHAPES.items():
            base_sz = name.split("_")[0]
            u_sub = solve_u_power(cfg["L1_U1"], cfg["c_submod"], target)
            u_add = solve_u_power(cfg["L1_U1"], C_ADD, target)
            u_trj, _ = solve_u_traj_cooldown(base_sz, target) if base_sz in ("520M", "1.2B") else (None, None)

            rec = {}
            for m_name, u_val in (("submodular_law", u_sub), ("additive_chinchilla", u_add), ("traj_x_cooldown_ratio", u_trj)):
                if u_val is None or u_val > 2.0:
                    rec[m_name] = None
                else:
                    steps = int(round(u_val * cfg["steps_U1"]))
                    tot_s = cfg["overhead_s"] + steps * cfg["step_s_live"]
                    rec[m_name] = {
                        "U_star": round(u_val, 4),
                        "steps": steps,
                        "tokens_B": round(u_val * 62.885, 2),
                        "total_seconds": round(tot_s, 1),
                        "total_hours": round(tot_s / 3600.0, 2),
                    }
            # Also compare un-shortened 1-epoch checkpoint crossing (for 520M, where un-cooled 81.9% = 0.1000):
            if base_sz == "520M":
                u_unshort = 0.8192 if target == 0.1000 else 0.8385
                st_un = int(round(u_unshort * cfg["steps_U1"]))
                tot_un = cfg["overhead_s"] + st_un * cfg["step_s_live"]
                rec["unshortened_1ep_checkpoint"] = {
                    "t_frac": u_unshort,
                    "steps": st_un,
                    "total_seconds": round(tot_un, 1),
                    "total_hours": round(tot_un / 3600.0, 2),
                }
            frontier[key_t][name] = rec

    # 3. Equal-step curation break-even threshold Delta_qual* = (1 - r) * (L_1(U/2) - L_1(U)):
    curation_breakeven = {}
    for name in ("130M", "300M", "520M_a2_sac_a4", "1.2B_live"):
        c_cf = SHAPES[name]["c_submod"]
        curation_breakeven[name] = {}
        for u_tot in (0.10, 0.20, 0.40, 1.00):
            d_fresh = c_cf * (((u_tot * 0.5) ** (-BETA)) - (u_tot ** (-BETA)))
            curation_breakeven[name][f"U_{u_tot:.2f}"] = {
                "fresh_gain_Uhalf_to_U": round(d_fresh, 6),
                "min_subset_quality_adv_r0p65": round((1.0 - 0.65) * d_fresh, 6),
                "min_subset_quality_adv_r0p75": round((1.0 - 0.75) * d_fresh, 6),
                "min_subset_quality_adv_r0p85": round((1.0 - 0.85) * d_fresh, 6),
            }

    print(json.dumps({
        "stage_b_130m_cooldown_prereg": prereg_130m,
        "speedrun_pareto_frontier": frontier,
        "equal_step_curation_breakeven_bpb": curation_breakeven,
    }, indent=2))


if __name__ == "__main__":
    main()
