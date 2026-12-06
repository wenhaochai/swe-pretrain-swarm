#!/usr/bin/env python3
"""
[EPOCH] Q1/Q2/Q3 Scaling-Law & Cross-Ladder Extrapolator (/opt/start/mainline/EPOCH.md).

Fits:
  1. 1-epoch scaling curve L_1(U) = E_inf + B * U^(-beta) across U in {0.05, 0.10, 0.20, 0.40, 1.00}
  2. Empirical recovered fraction r(U) = (L_1(U) - L_2(U)) / (L_1(U) - L_1(2U)),
     effective unique-data multiplier m_emp(U) = 2**r(U), and implied Muennighoff R*(U)
  3. Three U -> 1.00 predictions for 2nd-epoch 130M ladder:
     (a) Constant-R* Muennighoff fit across U in {0.05, 0.10, 0.20}
     (b) Log-linear r(U) = r_0 + s_r * log2(U / 0.10)
     (c) Power-law R*(U) = R0 * (U / 0.10)^(-gamma) (token-to-parameter saturation)
  4. Stage-B seed-1 trigger check (|pair_diff| < 0.003 per EPOCH.md line 62-63)
"""
import argparse
import json
import math
import sys
import numpy as np


TOKENS_FULL_EPOCH = 62.9e9  # 1,756,559 sessions, 62.9B tokens (EPOCH.md line 6)
LADDER_130M_U1_DEV = 0.1316  # Host #10011f2 #19 (step 119,943)
LADDER_300M_U1_DEV = 0.1061  # Host #10011f2 #27 (All-token BPB 0.2492, #36)
LADDER_520M_U1_DEV = 0.0864  # Host #10011f2 #46 (step 59,971: Model output 0.0906, All-token 0.2192, Reply 0.1769)
LADDER_SHAPES_NON_EMB = {
    "130M": 22_788_160,
    "300M": 102_571_072,
    "520M": 341_101_696,
    "1.2B": 905_349_248,
}
ALL_SLICES = ("dev_bpb_tool_args", "dev_bpb", "dev_bpb_tool_call", "dev_bpb_reply")


def predict_subset91_solved(dev_bpb_tool_args: float) -> float:
    """Host 71-checkpoint SWE-bench Verified subset91 binomial GLM (#10011f2 #40-#44): logit(p) = 5.210 - 67.04 * bpb."""
    z = 5.210 - 67.04 * float(dev_bpb_tool_args)
    p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
    return round(91.0 * p, 2)


def muennighoff_mult(r_star: float, epochs: int = 2) -> float:
    """D_eff(U, E) / U = 1 + R* * (1 - exp(-(E - 1) / R*))."""
    if r_star <= 1e-9:
        return 1.0
    if r_star > 1e6:
        return float(epochs)
    return 1.0 + r_star * (1.0 - math.exp(-(epochs - 1.0) / r_star))


def m_eff_from_r(r: float, beta: float) -> float | None:
    """Invert r = (L_1(U) - L_1(m*U)) / (L_1(U) - L_1(2*U)) under L_1(U) = E_inf + B * U^(-beta)."""
    if r is None or not (-2.0 < r < 3.0):
        return None
    if beta <= 1e-6:
        return 2.0 ** r
    one_minus_2mb = 1.0 - (2.0 ** (-beta))
    inner = 1.0 - r * one_minus_2mb
    if inner <= 1e-9:
        return None
    return inner ** (-1.0 / beta)


def r_from_m_eff(m: float, beta: float) -> float:
    """Forward map m_eff -> r under L_1(U) = E_inf + B * U^(-beta)."""
    if m <= 1.0:
        return 0.0
    if beta <= 1e-6:
        return math.log2(m)
    return (1.0 - (m ** (-beta))) / (1.0 - (2.0 ** (-beta)))


def invert_muennighoff_r_star(m_target: float) -> float | None:
    """Solve 1 + R* * (1 - exp(-1 / R*)) = m_target for m_target in (1, 2)."""
    if m_target <= 1.0:
        return 0.0
    if m_target >= 2.0:
        return float("inf")
    lo, hi = 1e-5, 1e6
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if muennighoff_mult(mid, 2) < m_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fit_power_law_1ep(u_vals: list[float], y_vals: list[float], weights: list[float] | None = None) -> dict:
    """Fit y(U) = e_inf + b * U**(-beta) with e_inf >= 0 using WLS (weights = n_seeds)."""
    u = np.asarray(u_vals, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    w = np.ones_like(u) if weights is None else np.asarray(weights, dtype=np.float64)
    sw = np.sqrt(np.maximum(w, 1e-12))
    # 1. Log-linear limit (beta -> 0+): y(U) = a - s * log2(U)
    lx = -np.log2(u)
    Al = np.column_stack([np.ones_like(lx), lx]) * sw[:, None]
    c_log, _, _, _ = np.linalg.lstsq(Al, y * sw, rcond=None)
    pred_log = c_log[0] + c_log[1] * lx
    wsse_log = float(np.sum(w * ((y - pred_log) ** 2)))
    sse_log = float(np.sum((y - pred_log) ** 2))
    best = {
        "form": "loglinear_limit",
        "e_inf": 0.0,
        "a_at_U1": float(c_log[0]),
        "slope_per_doubling": float(c_log[1]),
        "beta": 0.0,
        "wsse": wsse_log,
        "sse": sse_log,
        "rmse": math.sqrt(sse_log / len(u)),
    }
    # 2. Non-negative asymptote power law: e_inf >= 0, b >= 0
    for beta in np.linspace(0.02, 1.20, 2361):
        x = u ** (-beta)
        A = np.column_stack([np.ones_like(x), x]) * sw[:, None]
        coef, _, _, _ = np.linalg.lstsq(A, y * sw, rcond=None)
        e_inf, b = float(coef[0]), float(coef[1])
        if e_inf < 0.0:
            e_inf = 0.0
            b = float(np.dot(w * x, y) / max(1e-30, np.dot(w * x, x)))
        if b < 0.0:
            continue
        pred = e_inf + b * x
        wsse = float(np.sum(w * ((y - pred) ** 2)))
        sse = float(np.sum((y - pred) ** 2))
        if wsse < best["wsse"]:
            best = {
                "form": "power_law_nonneg",
                "e_inf": e_inf,
                "b": b,
                "beta": float(beta),
                "wsse": wsse,
                "sse": sse,
                "rmse": math.sqrt(sse / len(u)),
            }
    return best


def predict_1ep(fit: dict, u: float) -> float:
    if fit.get("form") == "loglinear_limit":
        return fit["a_at_U1"] - fit["slope_per_doubling"] * math.log2(u)
    return fit["e_inf"] + fit["b"] * (u ** (-fit["beta"]))


def extrapolate_slice(
    one_ep: dict[float, float],
    two_ep: dict[float, float],
    cont_u01: float | None = None,
    n_seeds_1ep: dict[float, int] | None = None,
    n_seeds_2ep: dict[float, int] | None = None,
    sigma_single_seed: float = 0.0007,
    matched_triples_override: dict[float, dict] | None = None,
    matched_cont_cost_u01: float | None = None,
    matched_cont_ratio_u01: float | None = None,
    require_matched_cont_seeds: bool = False,
) -> dict:
    """
    one_ep: {U: BPB} for available U in {0.05, 0.10, 0.20, 0.40, 1.00}
    two_ep: {U: BPB} for available U in {0.05, 0.10, 0.20}
    matched_triples_override: optional {U: {"L1_U": float, "L2_U": float, "L1_2U": float, "seeds": list[int]}}
      enforcing exact common-seed matching across nested `data_prep.py` subsets.
    """
    u1_sorted = sorted(one_ep.keys())
    w1_sorted = [float((n_seeds_1ep or {}).get(u, 1)) for u in u1_sorted]
    fit1 = fit_power_law_1ep(u1_sorted, [one_ep[u] for u in u1_sorted], weights=w1_sorted) if len(u1_sorted) >= 3 else None
    rng = np.random.default_rng(20261205)
    n_mc = 10000

    triples = []
    for u in sorted(two_ep.keys()):
        u2 = round(2.0 * u, 6)
        if u in one_ep and u2 in one_ep:
            mt = (matched_triples_override or {}).get(u)
            if mt is not None:
                l1_u = mt["L1_U"]
                l2_u = mt["L2_U"]
                l1_2u = mt["L1_2U"]
                c_seeds = mt["seeds"]
                k1 = k2 = k1_2u = len(c_seeds)
            else:
                l1_u = one_ep[u]
                l2_u = two_ep[u]
                l1_2u = one_ep[u2]
                c_seeds = None
                k1 = (n_seeds_1ep or {}).get(u, 2 if u in (0.10, 0.20) else 1)
                k2 = (n_seeds_2ep or {}).get(u, 2 if u == 0.10 else 1)
                k1_2u = (n_seeds_1ep or {}).get(u2, 2 if u2 in (0.10, 0.20) else 1)
            g_rep = l1_u - l2_u
            g_fresh = l1_u - l1_2u
            r = g_rep / g_fresh if abs(g_fresh) > 1e-12 else None
            s_l1 = l1_u + rng.normal(0.0, sigma_single_seed / math.sqrt(k1), size=n_mc)
            s_l2 = l2_u + rng.normal(0.0, sigma_single_seed / math.sqrt(k2), size=n_mc)
            s_l1_2u = l1_2u + rng.normal(0.0, sigma_single_seed / math.sqrt(k1_2u), size=n_mc)
            s_r = (s_l1 - s_l2) / np.where(np.abs(s_l1 - s_l1_2u) > 1e-6, s_l1 - s_l1_2u, np.nan)
            r_se = float(np.nanstd(s_r))
            beta_cur = float(fit1.get("beta", 0.0)) if fit1 is not None else 0.0
            m_log = (2.0 ** r) if (r is not None and -2.0 < r < 3.0) else None
            m_beta = m_eff_from_r(r, beta_cur)
            m_for_rstar = m_beta if m_beta is not None else m_log
            r_star = invert_muennighoff_r_star(m_for_rstar) if (m_for_rstar is not None and 1.0 < m_for_rstar < 2.0) else None
            r_smooth = None
            if fit1 is not None:
                l1_u_fit = predict_1ep(fit1, u)
                l1_2u_fit = predict_1ep(fit1, u2)
                if abs(l1_u_fit - l1_2u_fit) > 1e-12:
                    r_smooth = (l1_u_fit - l2_u) / (l1_u_fit - l1_2u_fit)
            triples.append({
                "U": u,
                "common_seeds": c_seeds,
                "tokens_unique_B": round(u * 62.9, 3),
                "tok_per_non_emb_22_8M": round((u * TOKENS_FULL_EPOCH) / 22.8e6, 1),
                "L1_U": round(l1_u, 6),
                "L2_U_scratch": round(l2_u, 6),
                "L1_2U": round(l1_2u, 6),
                "gain_repeated": round(g_rep, 6),
                "gain_fresh": round(g_fresh, 6),
                "pair_diff_2ep_minus_fresh": round(l2_u - l1_2u, 6),
                "needs_seed1_lt_0p003": bool(abs(l2_u - l1_2u) < 0.003) if u != 0.10 else False,
                "recovered_r": None if r is None else round(r, 4),
                "recovered_r_smooth_1ep_fit": None if r_smooth is None else round(r_smooth, 4),
                "recovered_r_se": round(r_se, 4),
                "m_eff_2pow_r": None if m_log is None else round(m_log, 4),
                "m_eff_curved_beta": None if m_beta is None else round(m_beta, 4),
                "implied_R_star": None if (r_star is None or math.isinf(r_star)) else round(r_star, 3),
            })

    preds_u1 = {}
    beta_cur = float(fit1.get("beta", 0.0)) if fit1 is not None else 0.0
    l1_1p0 = one_ep.get(1.0)
    delta_fresh_1p0 = (predict_1ep(fit1, 1.0) - predict_1ep(fit1, 2.0)) if fit1 is not None else None
    if delta_fresh_1p0 is not None:
        preds_u1["fresh_doubling_ceiling_U1_to_U2"] = round(delta_fresh_1p0, 6)

    valid_r = [
        (t["U"], t["recovered_r"], 1.0 / (max(float(t.get("recovered_r_se") or 0.08), 1e-4) ** 2))
        for t in triples
        if t["recovered_r"] is not None
    ]
    valid_rs = []
    for t in triples:
        rs_v = t.get("implied_R_star")
        if rs_v is not None and rs_v > 0:
            se_r = max(float(t.get("recovered_r_se") or 0.08), 1e-4)
            eps = 0.01
            r_hi = r_from_m_eff(muennighoff_mult(rs_v * math.exp(eps), 2), beta_cur)
            r_lo = r_from_m_eff(muennighoff_mult(rs_v * math.exp(-eps), 2), beta_cur)
            dr_dlnrs = max(abs(r_hi - r_lo) / (2.0 * eps), 1e-4)
            se_lnrs = se_r / dr_dlnrs
            valid_rs.append((t["U"], rs_v, 1.0 / (se_lnrs ** 2)))

    if valid_r:
        w_sum = sum(w for _, _, w in valid_r)
        mean_r = sum(w * rv for _, rv, w in valid_r) / w_sum
        unw_mean_r = sum(rv for _, rv, _ in valid_r) / len(valid_r)
        mean_r_se = 1.0 / math.sqrt(w_sum)
        entry_cr = {
            "assumed_r_at_U1": round(mean_r, 4),
            "assumed_r_se": round(mean_r_se, 4),
            "unweighted_mean_r": round(unw_mean_r, 4),
        }
        if delta_fresh_1p0 is not None:
            entry_cr["pred_delta_fresh_U1_to_U2"] = round(delta_fresh_1p0, 6)
            entry_cr["pred_gain_2nd_epoch_U1"] = round(mean_r * delta_fresh_1p0, 6)
            if l1_1p0 is not None:
                entry_cr["pred_L2_U1_scratch"] = round(l1_1p0 - mean_r * delta_fresh_1p0, 6)
        preds_u1["const_r_mean"] = entry_cr

    if valid_rs:
        wrs_sum = sum(w for _, _, w in valid_rs)
        gmean_rs = math.exp(sum(w * math.log(rs) for _, rs, w in valid_rs) / wrs_sum)
        m_u1_crs = muennighoff_mult(gmean_rs, 2)
        r_u1_crs = r_from_m_eff(m_u1_crs, beta_cur)
        entry_crs = {
            "fitted_R_star_ivar_geom_mean": round(gmean_rs, 3),
            "pred_m_eff_U1": round(m_u1_crs, 4),
            "pred_r_at_U1": round(r_u1_crs, 4),
        }
        if delta_fresh_1p0 is not None:
            entry_crs["pred_gain_2nd_epoch_U1"] = round(r_u1_crs * delta_fresh_1p0, 6)
            if l1_1p0 is not None:
                entry_crs["pred_L2_U1_scratch"] = round(l1_1p0 - r_u1_crs * delta_fresh_1p0, 6)
        preds_u1["const_R_star_muennighoff"] = entry_crs

    if len(valid_rs) >= 2:
        x_rs = np.array([math.log(u / 0.10) for u, _, _ in valid_rs], dtype=np.float64)
        y_rs = np.array([math.log(rs) for _, rs, _ in valid_rs], dtype=np.float64)
        sw_rs = np.sqrt(np.array([w for _, _, w in valid_rs], dtype=np.float64))
        Ars = np.column_stack([np.ones_like(x_rs), -x_rs])
        ln_r0, gamma = np.linalg.lstsq(Ars * sw_rs[:, None], y_rs * sw_rs, rcond=None)[0]
        cov_rs = np.linalg.pinv((Ars * (sw_rs[:, None] ** 2)).T @ Ars)
        gamma_se = float(math.sqrt(max(cov_rs[1, 1], 0.0)))
        r0_val = math.exp(float(ln_r0))
        rs_u1 = r0_val * ((1.0 / 0.10) ** (-float(gamma)))
        m_u1_pl = muennighoff_mult(rs_u1, 2)
        r_u1_pl = r_from_m_eff(m_u1_pl, beta_cur)
        entry_pl = {
            "R_star_at_0p10": round(r0_val, 3),
            "gamma_exponent": round(float(gamma), 4),
            "gamma_se": round(gamma_se, 4),
            "extrapolated_R_star_U1": round(rs_u1, 3),
            "pred_m_eff_U1": round(m_u1_pl, 4),
            "pred_r_at_U1": round(r_u1_pl, 4),
        }
        if delta_fresh_1p0 is not None:
            entry_pl["pred_gain_2nd_epoch_U1"] = round(r_u1_pl * delta_fresh_1p0, 6)
            if l1_1p0 is not None:
                entry_pl["pred_L2_U1_scratch"] = round(l1_1p0 - r_u1_pl * delta_fresh_1p0, 6)
        preds_u1["powerlaw_R_star_saturation"] = entry_pl

    if len(valid_r) >= 2:
        xs = np.array([math.log2(u / 0.10) for u, _, _ in valid_r], dtype=np.float64)
        ys = np.array([rv for _, rv, _ in valid_r], dtype=np.float64)
        sw_r = np.sqrt(np.array([w for _, _, w in valid_r], dtype=np.float64))
        A = np.column_stack([np.ones_like(xs), xs])
        c0, c1 = np.linalg.lstsq(A * sw_r[:, None], ys * sw_r, rcond=None)[0]
        cov_r = np.linalg.pinv((A * (sw_r[:, None] ** 2)).T @ A)
        slope_se = float(math.sqrt(max(cov_r[1, 1], 0.0)))
        x_u1_vec = np.array([1.0, math.log2(1.0 / 0.10)], dtype=np.float64)
        r_u1_se = float(math.sqrt(max(float(x_u1_vec @ cov_r @ x_u1_vec), 0.0)))
        r_u1 = float(c0 + c1 * math.log2(1.0 / 0.10))
        r_u1_clamped = max(0.0, min(1.05, r_u1))
        entry_ll = {
            "r_at_0p10": round(float(c0), 4),
            "slope_per_doubling": round(float(c1), 4),
            "slope_se": round(slope_se, 4),
            "z_slope": round(float(c1) / slope_se, 2) if slope_se > 1e-9 else None,
            "extrapolated_r_U1_raw": round(r_u1, 4),
            "extrapolated_r_U1_se": round(r_u1_se, 4),
            "extrapolated_r_U1_clamped": round(r_u1_clamped, 4),
        }
        if delta_fresh_1p0 is not None:
            entry_ll["pred_gain_2nd_epoch_U1"] = round(r_u1_clamped * delta_fresh_1p0, 6)
            if l1_1p0 is not None:
                entry_ll["pred_L2_U1_scratch"] = round(l1_1p0 - r_u1_clamped * delta_fresh_1p0, 6)
        preds_u1["loglinear_r"] = entry_ll
        # Cross-ladder D / N_non_emb matched predictions at U = 1.0 (62.9B tokens):
        cross_ladder = {}
        n130 = LADDER_SHAPES_NON_EMB["130M"]
        u1_known_bpb = {"130M": LADDER_130M_U1_DEV, "300M": LADDER_300M_U1_DEV, "520M": LADDER_520M_U1_DEV}
        for sz, n_ne in LADDER_SHAPES_NON_EMB.items():
            u_eq = n130 / n_ne  # 130M fraction U having identical tok/non_emb as `sz` at U=1.0
            r_sz = max(0.0, min(1.05, float(c0 + c1 * math.log2(u_eq / 0.10))))
            m_sz = m_eff_from_r(r_sz, beta_cur) or (2.0 ** r_sz)
            row_cl = {
                "non_emb_params_M": round(n_ne / 1e6, 2),
                "tok_per_non_emb_at_U1": round(TOKENS_FULL_EPOCH / n_ne, 1),
                "target_schema_tok_per_non_emb_at_U1": round(6.89e9 / n_ne, 1),
                "matched_130M_U_eq": round(u_eq, 4),
                "pred_recovered_r_at_U1": round(r_sz, 4),
                "pred_m_eff": round(m_sz, 4),
            }
            if sz in u1_known_bpb and l1_1p0 is not None:
                row_cl["u1_dev_bpb_tool_args"] = u1_known_bpb[sz]
                row_cl["u1_pred_subset91_solved"] = predict_subset91_solved(u1_known_bpb[sz])
            cross_ladder[sz] = row_cl
        preds_u1["cross_ladder_tok_per_non_emb_matched"] = cross_ladder

    cost_cont = matched_cont_cost_u01
    if cost_cont is None and not require_matched_cont_seeds and cont_u01 is not None and 0.10 in two_ep:
        cost_cont = cont_u01 - two_ep[0.10]
    rho_cont = matched_cont_ratio_u01
    if rho_cont is None and not require_matched_cont_seeds and cont_u01 is not None and 0.10 in two_ep and 0.10 in one_ep:
        denom_scr = one_ep[0.10] - two_ep[0.10]
        if abs(denom_scr) > 1e-12:
            rho_cont = (one_ep[0.10] - cont_u01) / denom_scr
    if cost_cont is not None:
        preds_u1["continue_penalty_at_U0p10"] = round(cost_cont, 6)
    if rho_cont is not None:
        preds_u1["continue_over_scratch_gain_ratio_at_U0p10"] = round(rho_cont, 4)
    for law_key in ("const_r_mean", "const_R_star_muennighoff", "powerlaw_R_star_saturation", "loglinear_r"):
        lw = preds_u1.get(law_key)
        if lw and "pred_L2_U1_scratch" in lw and "pred_gain_2nd_epoch_U1" in lw and l1_1p0 is not None:
            if cost_cont is not None:
                lw["pred_L2_U1_continue_additive"] = round(lw["pred_L2_U1_scratch"] + cost_cont, 6)
            if rho_cont is not None:
                lw["pred_L2_U1_continue_proportional"] = round(
                    l1_1p0 - rho_cont * lw["pred_gain_2nd_epoch_U1"], 6
                )
    if "loglinear_r" in preds_u1 and "pred_L2_U1_scratch" in preds_u1["loglinear_r"]:
        if cost_cont is not None:
            preds_u1["pred_L2_U1_continue"] = preds_u1["loglinear_r"].get("pred_L2_U1_continue_additive")
        if rho_cont is not None:
            preds_u1["pred_L2_U1_continue_proportional"] = preds_u1["loglinear_r"].get("pred_L2_U1_continue_proportional")

    return {
        "fit_1ep_power_law": fit1,
        "triples": triples,
        "u1_ladder_predictions": preds_u1,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms_json", nargs="?", default="", help="JSON mapping arm_s0 -> metrics, or omit for host-prior demo")
    ap.add_argument("--slice", default="dev_bpb_tool_args")
    ap.add_argument("--all-slices", action="store_true", help="Run extrapolation across all 4 BPB slices")
    ap.add_argument("--u1-anchor", type=float, default=LADDER_130M_U1_DEV)
    args = ap.parse_args()

    if not args.arms_json:
        # Demo on host EPOCH.md prior predictions to verify algebra
        one_ep = {0.05: 0.1588, 0.10: 0.1522, 0.20: 0.1460, 0.40: 0.1401, 1.00: args.u1_anchor}
        two_ep = {0.05: 0.1531, 0.10: 0.1471, 0.20: 0.1413}
        cont_01 = 0.1491
        out = extrapolate_slice(one_ep, two_ep, cont_u01=cont_01)
        out["mode"] = "host_prior_sanity_check"
        print(json.dumps(out, indent=2))
        return

    raw = json.load(open(args.arms_json, "r", encoding="utf-8"))
    if "arms" in raw and isinstance(raw["arms"], dict):
        raw = raw["arms"]
    arm_u_1ep = {"B1": 0.05, "A1": 0.10, "A4": 0.20, "B4": 0.40}
    arm_u_2ep = {"B2": 0.05, "A2": 0.10, "B3": 0.20}

    def run_one_slice(k: str) -> dict:
        def arm_by_seed(arm_name: str) -> dict[int, float]:
            out_s = {}
            for key, v in raw.items():
                if key.startswith(arm_name + "_s") and k in v and v[k] is not None:
                    s_idx = int(key.split("_s", 1)[1])
                    out_s[s_idx] = float(v[k])
            return out_s

        def arm_vals(arm_name: str) -> list[float]:
            return list(arm_by_seed(arm_name).values())

        one_ep = {u: sum(arm_vals(a)) / len(arm_vals(a)) for a, u in arm_u_1ep.items() if arm_vals(a)}
        ns_1ep = {u: len(arm_vals(a)) for a, u in arm_u_1ep.items() if arm_vals(a)}
        if k == "dev_bpb_tool_args" and args.u1_anchor > 0:
            one_ep[1.00] = args.u1_anchor
            ns_1ep[1.00] = 1
        two_ep = {u: sum(arm_vals(a)) / len(arm_vals(a)) for a, u in arm_u_2ep.items() if arm_vals(a)}
        ns_2ep = {u: len(arm_vals(a)) for a, u in arm_u_2ep.items() if arm_vals(a)}
        cont_vals = arm_vals("A3")
        cont_01 = (sum(cont_vals) / len(cont_vals)) if cont_vals else None

        # Exact common-seed triples across nested data_prep.py subsets:
        triple_arms = {
            0.05: ("B1", "B2", "A1"),
            0.10: ("A1", "A2", "A4"),
            0.20: ("A4", "B3", "B4"),
        }
        matched_triples = {}
        for u_val, (a_1u, a_2u, a_1_2u) in triple_arms.items():
            s1, s2, sf = arm_by_seed(a_1u), arm_by_seed(a_2u), arm_by_seed(a_1_2u)
            c_seeds = sorted(set(s1.keys()) & set(s2.keys()) & set(sf.keys()))
            if c_seeds:
                matched_triples[u_val] = {
                    "L1_U": sum(s1[s] for s in c_seeds) / len(c_seeds),
                    "L2_U": sum(s2[s] for s in c_seeds) / len(c_seeds),
                    "L1_2U": sum(sf[s] for s in c_seeds) / len(c_seeds),
                    "seeds": c_seeds,
                }

        s_a1, s_a3, s_a2 = arm_by_seed("A1"), arm_by_seed("A3"), arm_by_seed("A2")
        c_cont_seeds = sorted(set(s_a3.keys()) & set(s_a2.keys()))
        matched_cont_cost = (
            sum(s_a3[s] - s_a2[s] for s in c_cont_seeds) / len(c_cont_seeds)
            if c_cont_seeds else None
        )
        c_ratio_seeds = sorted(set(s_a1.keys()) & set(s_a2.keys()) & set(s_a3.keys()))
        matched_cont_ratio = None
        if c_ratio_seeds:
            g_scr = sum(s_a1[s] - s_a2[s] for s in c_ratio_seeds) / len(c_ratio_seeds)
            g_cnt = sum(s_a1[s] - s_a3[s] for s in c_ratio_seeds) / len(c_ratio_seeds)
            if abs(g_scr) > 1e-12:
                matched_cont_ratio = g_cnt / g_scr

        # Empirical pooled within-arm between-seed SD from (s0, s1) pairs:
        pair_vars = []
        pair_diffs = {}
        for a_name in ("B1", "B2", "A1", "A2", "A3", "A4", "B3", "B4"):
            sb = arm_by_seed(a_name)
            if 0 in sb and 1 in sb:
                diff = sb[1] - sb[0]
                pair_diffs[a_name] = round(diff, 6)
                pair_vars.append(0.5 * (diff ** 2))
        sigma_emp = math.sqrt(sum(pair_vars) / len(pair_vars)) if pair_vars else None

        sigma_for_slice = (
            sigma_emp
            if (sigma_emp is not None and (k != "dev_bpb_tool_args" or len(pair_vars) >= 2))
            else 0.0007
        )
        res = extrapolate_slice(
            one_ep,
            two_ep,
            cont_u01=cont_01,
            n_seeds_1ep=ns_1ep,
            n_seeds_2ep=ns_2ep,
            sigma_single_seed=sigma_for_slice,
            matched_triples_override=matched_triples,
            matched_cont_cost_u01=matched_cont_cost,
            matched_cont_ratio_u01=matched_cont_ratio,
            require_matched_cont_seeds=True,
        )
        res["matched_continue_vs_scratch_seeds"] = c_cont_seeds
        res["slice"] = k
        res["empirical_seed_stats"] = {
            "n_two_seed_arms": len(pair_vars),
            "s1_minus_s0_by_arm": pair_diffs,
            "pooled_single_seed_sd": None if sigma_emp is None else round(sigma_emp, 6),
            "sigma_used_for_mc_se": round(sigma_for_slice, 6),
            "prior_single_seed_sd": 0.0007,
        }
        return res

    if args.all_slices:
        print(json.dumps({k: run_one_slice(k) for k in ALL_SLICES}, indent=2))
    else:
        print(json.dumps(run_one_slice(args.slice), indent=2))


if __name__ == "__main__":
    main()
