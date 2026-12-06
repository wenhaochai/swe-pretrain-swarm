#!/usr/bin/env python3
"""
Test Additive Chinchilla vs Kaplan Bottleneck scaling across Inkling 2 & Qwen3 ladder endpoints
(#10011f2 + #2153d44) and quantify the exact 2nd-epoch ceiling for 130M, 300M, 520M, and 1.2B.
"""
import json
import math
import numpy as np


# Exact non-embedding parameters (from model shapes)
N_NE = {
    "130M": 22.788160e6,
    "300M": 102.571072e6,
    "520M": 341.101696e6,
    "1.2B": 905.349248e6,
}

# Cooled-down 1-epoch endpoints (Dev AgenticBPB):
# - 130M U=0.10: mean of A1_s0 (0.152778), w8448 s0 (0.1525), w8449 s1 (0.1517) = 0.152326 (also test pure A1_s0 = 0.152778)
# - 130M U=0.20: A4 2-seed mean = 0.143769
# - 130M U=1.00: #10011f2 #19 = 0.131600
# - 300M U=1.00: #10011f2 #27 = 0.106100
# - 520M U=1.00: #10011f2 #46 = 0.086400 (Model output 0.0906, All-token 0.2192, Reply 0.1769; pre-forecast was [0.0855, 0.0870])
QWEN3_U1 = {"130M": 0.1730, "300M": 0.1273, "520M": 0.1026, "1.2B": 0.0932}
INKLING_U1_MEASURED = {"130M": 0.1316, "300M": 0.1061, "520M": 0.0864}

INKLING_TRAJ = {
    "130M": {0.10: 0.2357, 0.40: 0.1997, 0.50: 0.1865, 0.60: 0.1741, 0.70: 0.1627, 0.80: 0.1532, 0.90: 0.1427, 1.00: 0.1316},
    "300M": {0.10: 0.2044, 0.30: 0.1855, 0.40: 0.1713, 0.50: 0.1576, 0.60: 0.1446, 0.70: 0.1345, 0.80: 0.1254, 0.90: 0.1158, 1.00: 0.1061},
    "520M": {0.10: 0.1785, 0.20: 0.1708, 0.30: 0.1568, 0.40: 0.1436, 0.50: 0.1307, 0.60: 0.1190, 0.70: 0.1096, 0.80: 0.1015, 0.90: 0.0937, 1.00: 0.0864},
    "1.2B": {0.10: 0.1551, 0.20: 0.1483, 0.30: 0.1350, 0.40: 0.1237, 0.50: 0.1131, 0.60: 0.1041},
}


def fit_qwen3_n_curve():
    ns = np.array([N_NE[k] / 1e6 for k in ("130M", "300M", "520M", "1.2B")])
    ys = np.array([QWEN3_U1[k] for k in ("130M", "300M", "520M", "1.2B")])
    best = None
    for alpha in np.linspace(0.20, 1.20, 2001):
        x = ns ** (-alpha)
        A = np.column_stack([np.ones_like(x), x])
        c, _, _, _ = np.linalg.lstsq(A, ys, rcond=None)
        if c[0] < 0 or c[1] < 0:
            continue
        sse = float(np.sum((ys - (c[0] + c[1] * x)) ** 2))
        if best is None or sse < best["sse"]:
            best = {"asymp_at_U1": float(c[0]), "A_M": float(c[1]), "alpha": float(alpha), "sse": sse, "rmse": math.sqrt(sse / 4)}
    return best


def main():
    q_fit = fit_qwen3_n_curve()

    # Compare trajectory drops per 10% across model sizes at identical WSD schedule fractions:
    # Under pure additive L(N, t) = f(N) + g(t), INKLING_TRAJ[sz1][t] - INKLING_TRAJ[sz2][t] would be CONSTANT in t!
    # Under interaction, larger models improve MORE or LESS with t than smaller models!
    pair_gaps = {}
    for s_hi, s_lo in (("130M", "300M"), ("300M", "520M"), ("520M", "1.2B")):
        common_t = sorted(set(INKLING_TRAJ[s_hi].keys()) & set(INKLING_TRAJ[s_lo].keys()))
        pair_gaps[f"{s_lo}_minus_{s_hi}"] = {f"{int(round(t*100))}%": round(INKLING_TRAJ[s_lo][t] - INKLING_TRAJ[s_hi][t], 4) for t in common_t}

    # Measured Inkling 2 520M final (#10011f2 #46, w7879, step 59,971): 0.0864
    meas_520m_100 = 0.0864

    # Exact 3-point Inkling U=1 N-curve across 130M (0.1316), 300M (0.1061), 520M (0.0864):
    ns_ink = np.array([N_NE["130M"] / 1e6, N_NE["300M"] / 1e6, N_NE["520M"] / 1e6])
    ys_ink = np.array([0.1316, 0.1061, meas_520m_100])
    best_ink = None
    for alpha in np.linspace(0.05, 1.00, 1901):
        x = ns_ink ** (-alpha)
        A = np.column_stack([np.ones_like(x), x])
        c, _, _, _ = np.linalg.lstsq(A, ys_ink, rcond=None)
        if c[0] < 0 or c[1] < 0:
            continue
        sse = float(np.sum((ys_ink - (c[0] + c[1] * x)) ** 2))
        if best_ink is None or sse < best_ink["sse"]:
            best_ink = {
                "asymp_at_U1": round(float(c[0]), 6),
                "A_M": round(float(c[1]), 6),
                "alpha": round(float(alpha), 4),
                "sse": sse,
                "rmse": round(math.sqrt(sse / 3), 7),
                "pred_1p2B_U1": round(float(c[0] + c[1] * ((N_NE["1.2B"] / 1e6) ** (-alpha))), 4),
            }

    drops_10_to_100 = {
        sz: round(INKLING_TRAJ[sz][0.10] - INKLING_TRAJ[sz][1.00], 4)
        for sz in ("130M", "300M", "520M")
    }
    drops_10_to_90 = {
        sz: round(INKLING_TRAJ[sz][0.10] - INKLING_TRAJ[sz][0.90], 4)
        for sz in ("130M", "300M", "520M")
    }
    drops_50_to_90 = {
        sz: round(INKLING_TRAJ[sz][0.50] - INKLING_TRAJ[sz][0.90], 4)
        for sz in ("130M", "300M", "520M")
    }

    # Linear fit of full-run drop_10_to_100 vs L_1(N, 1) across 130M (0.1316 -> 0.1041), 300M (0.1061 -> 0.0983), 520M (0.0864 -> 0.0921):
    l1_vec = np.array([0.1316, 0.1061, meas_520m_100])
    dr_vec = np.array([drops_10_to_100["130M"], drops_10_to_100["300M"], drops_10_to_100["520M"]])
    c_dr = np.linalg.lstsq(np.column_stack([np.ones_like(l1_vec), l1_vec]), dr_vec, rcond=None)[0]
    pred_1p2b = best_ink["pred_1p2B_U1"]
    mult_fresh_ceiling_u1_to_u2 = {}
    for sz, l1_val in (("130M", 0.1316), ("300M", 0.1061), ("520M", meas_520m_100), ("1.2B", pred_1p2b)):
        scale_vs_130m = float((c_dr[0] + c_dr[1] * l1_val) / (c_dr[0] + c_dr[1] * 0.1316))
        d_fr = 0.002925 * scale_vs_130m
        mult_fresh_ceiling_u1_to_u2[sz] = {
            "L1_U1": l1_val,
            "drop_scale_vs_130M": round(scale_vs_130m, 4),
            "pred_fresh_ceiling_U1_to_U2": round(d_fr, 6),
            "pred_2ep_fresh_floor": round(l1_val - d_fr, 6),
        }

    print(json.dumps({
        "qwen3_u1_fit": q_fit,
        "inkling_measured_520m_final": meas_520m_100,
        "inkling_u1_n_fit": best_ink,
        "within_run_pair_gaps_vs_progress": pair_gaps,
        "within_run_drops_10_to_100": drops_10_to_100,
        "within_run_drops_10_to_90": drops_10_to_90,
        "within_run_drops_50_to_90": drops_50_to_90,
        "submodular_fresh_ceiling_by_size": mult_fresh_ceiling_u1_to_u2,
    }, indent=2))


if __name__ == "__main__":
    main()
