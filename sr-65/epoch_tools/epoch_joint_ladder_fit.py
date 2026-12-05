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
# - 520M U=1.00: #10011f2 #40 90% is 0.0937 (80%->90% drop was -0.0078; 300M 90%->100% drop was -0.0097, Qwen3 520M 90%->100% was -0.0020 because Qwen3 uses cosine while Inkling WSD decays linearly to 100%: projected 520M 100% in [0.0855, 0.0870])
QWEN3_U1 = {"130M": 0.1730, "300M": 0.1273, "520M": 0.1026, "1.2B": 0.0932}

INKLING_TRAJ = {
    "130M": {0.10: 0.2357, 0.40: 0.1997, 0.50: 0.1865, 0.60: 0.1741, 0.70: 0.1627, 0.80: 0.1532, 0.90: 0.1427, 1.00: 0.1316},
    "300M": {0.10: 0.2044, 0.30: 0.1855, 0.40: 0.1713, 0.50: 0.1576, 0.60: 0.1446, 0.70: 0.1345, 0.80: 0.1254, 0.90: 0.1158, 1.00: 0.1061},
    "520M": {0.10: 0.1785, 0.20: 0.1708, 0.30: 0.1568, 0.40: 0.1436, 0.50: 0.1307, 0.60: 0.1190, 0.70: 0.1096, 0.80: 0.1015, 0.90: 0.0937},
    "1.2B": {0.10: 0.1551, 0.20: 0.1483, 0.30: 0.1350, 0.40: 0.1237, 0.50: 0.1131},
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

    # Project 520M final (100%) using 300M's 80%->90%->100% WSD cooldown ratio:
    # On 130M: 80%->90% = -0.0105, 90%->100% = -0.0111 (ratio 1.057)
    # On 300M: 80%->90% = -0.0096, 90%->100% = -0.0097 (ratio 1.010)
    # On 520M: 80%->90% = -0.0078 -> 90%->100% ~ -0.0079..-0.0082 -> 520M 100% ~ 0.0856..0.0858!
    pred_520m_100 = round(0.0937 - 0.0078 * 1.02, 4)

    # FitInkling U=1 N-curve across 130M (0.1316), 300M (0.1061), 520M_proj (0.0857):
    ns_ink = np.array([N_NE["130M"] / 1e6, N_NE["300M"] / 1e6, N_NE["520M"] / 1e6])
    ys_ink = np.array([0.1316, 0.1061, pred_520m_100])
    best_ink = None
    for alpha in np.linspace(0.15, 1.00, 1701):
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

    # Compare 2nd-epoch ceiling on 300M (starting from 0.1061) under:
    # Model 1 (Additive Chinchilla): B * U^(-beta) is N-independent -> fresh doubling U=1->2 is +0.002925 BPB -> L_1(300M, U=2) = 0.10318 (cannot reach <=0.100!)
    # Model 2 (Kaplan / D-per-N bottleneck): data finite-sample term scales with (D / N^gamma)^(-beta).
    # Wait: test whether 10%->100% drop INCREASES or DECREASES with N!
    drops_10_to_90 = {
        sz: round(INKLING_TRAJ[sz][0.10] - INKLING_TRAJ[sz][0.90], 4)
        for sz in ("130M", "300M", "520M")
    }
    drops_50_to_90 = {
        sz: round(INKLING_TRAJ[sz][0.50] - INKLING_TRAJ[sz][0.90], 4)
        for sz in ("130M", "300M", "520M")
    }

    # Joint multiplicative-data law across cooled-down Inkling 2 endpoints:
    # L_1(N, U) = E_inf + f(N) * (1 + c_u * U^(-beta))
    # Notice for N_hi > N_lo (f(N_hi) < f(N_lo)), L_1(N_hi, U) - L_1(N_lo, U) = -(f(N_lo) - f(N_hi)) * (1 + c_u * U^(-beta)),
    # whose derivative wrt U is +beta * c_u * (f(N_lo) - f(N_hi)) * U^(-beta - 1) > 0 — exact match to the observed narrowing!
    # At 130M: L_1(130M, U) = 0.121416 + 0.010184 * U^(-0.4885).
    # Write L_1(N, U) = E_inf_global + f(N) * (1 + kappa * U^(-0.4885)):
    # At U = 1.0: L_1(N, 1) - E_inf_global = f(N) * (1 + kappa)
    # Fresh doubling ceiling U=1 -> U=2 at size N:
    # Delta_fresh(N) = f(N) * kappa * (1 - 2^(-0.4885)) = (L_1(N, 1) - E_inf_global) * [kappa * (1 - 2^(-0.4885)) / (1 + kappa)]
    # Calibrate E_inf_global from ratio of 10%->90% drops (300M / 130M = 0.0886 / 0.0930 = 0.9527, 520M / 130M = 0.0848 / 0.0930 = 0.9118):
    # Wait: under pure multiplicative scaling of U-drop with (L_1(N, 1) - E_floor),
    # 0.9118 = (0.0857 - E_floor) / (0.1316 - E_floor) => solve or fit linear slope of drop vs L_1(N, 1):
    # Linear fit of drop_10_to_90 vs L_1(N, 1) across 130M (0.1316 -> 0.0930), 300M (0.1061 -> 0.0886), 520M (0.0857 -> 0.0848):
    l1_vec = np.array([0.1316, 0.1061, pred_520m_100])
    dr_vec = np.array([drops_10_to_90["130M"], drops_10_to_90["300M"], drops_10_to_90["520M"]])
    c_dr = np.linalg.lstsq(np.column_stack([np.ones_like(l1_vec), l1_vec]), dr_vec, rcond=None)[0]
    mult_fresh_ceiling_u1_to_u2 = {}
    for sz, l1_val in (("130M", 0.1316), ("300M", 0.1061), ("520M", pred_520m_100), ("1.2B", 0.0753)):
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
        "inkling_projected_520m_final": pred_520m_100,
        "inkling_u1_n_fit": best_ink,
        "within_run_pair_gaps_vs_progress": pair_gaps,
        "within_run_drops_10_to_90": drops_10_to_90,
        "within_run_drops_50_to_90": drops_50_to_90,
        "submodular_fresh_ceiling_by_size": mult_fresh_ceiling_u1_to_u2,
    }, indent=2))


if __name__ == "__main__":
    main()
