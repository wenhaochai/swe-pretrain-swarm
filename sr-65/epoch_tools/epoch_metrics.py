#!/usr/bin/env python3
"""Compute `[EPOCH]` Stage A / Stage B summary metrics (`EPOCH.md` lines 79-84) across all 4 BPB slices."""
import argparse
import json
import sys


SLICES = ("dev_bpb_tool_args", "dev_bpb", "dev_bpb_tool_call", "dev_bpb_reply")
NATS_TO_BPB_DIVISOR = 0.6931471805599453 * 5.013  # ln(2) * ~5.013 bytes/CopyTikTok-token on tool_args


def compute_stage_a(arms: dict) -> dict:
    """arms: {(arm, seed): {slice: float, ...}}"""
    out = {
        "per_seed": {},
        "partial_scratch_per_seed": {},
        "partial_continue_per_seed": {},
        "mean": {},
    }
    seeds = sorted({s for (_, s) in arms.keys() if (0 <= s <= 1)})
    for s in seeds:
        if all((a, s) in arms for a in ("A1", "A2", "A4")) and ("A3", s) not in arms:
            srow = {}
            for k in SLICES:
                a1 = arms[("A1", s)][k]
                a2 = arms[("A2", s)][k]
                a4 = arms[("A4", s)][k]
                g_rep = a1 - a2
                g_fresh = a1 - a4
                r_scr = (g_rep / g_fresh) if abs(g_fresh) > 1e-12 else None
                srow[k] = {
                    "A1": round(a1, 6),
                    "A2": round(a2, 6),
                    "A4": round(a4, 6),
                    "gain_repeated_A1_minus_A2": round(g_rep, 6),
                    "gain_fresh_A1_minus_A4": round(g_fresh, 6),
                    "recovered_r": None if r_scr is None else round(r_scr, 4),
                    "pair_diff_A2_minus_A4": round(a2 - a4, 6),
                }
            out["partial_scratch_per_seed"][str(s)] = srow
        if all((a, s) in arms for a in ("A1", "A3", "A4")) and ("A2", s) not in arms:
            prow = {}
            for k in SLICES:
                a1 = arms[("A1", s)][k]
                a3 = arms[("A3", s)][k]
                a4 = arms[("A4", s)][k]
                g_cont = a1 - a3
                g_fresh = a1 - a4
                r_cont = (g_cont / g_fresh) if abs(g_fresh) > 1e-12 else None
                prow[k] = {
                    "A1": round(a1, 6),
                    "A3": round(a3, 6),
                    "A4": round(a4, 6),
                    "gain_continue_A1_minus_A3": round(g_cont, 6),
                    "gain_fresh_A1_minus_A4": round(g_fresh, 6),
                    "recovered_r_continue": None if r_cont is None else round(r_cont, 4),
                    "pair_diff_A3_minus_A4": round(a3 - a4, 6),
                }
            out["partial_continue_per_seed"][str(s)] = prow
        if all((a, s) in arms for a in ("A1", "A2", "A3", "A4")):
            row = {}
            for k in SLICES:
                a1 = arms[("A1", s)][k]
                a2 = arms[("A2", s)][k]
                a3 = arms[("A3", s)][k]
                a4 = arms[("A4", s)][k]
                g_rep = a1 - a2
                g_fresh = a1 - a4
                r = (g_rep / g_fresh) if abs(g_fresh) > 1e-12 else None
                c_cont = a3 - a2
                row[k] = {
                    "A1": round(a1, 6),
                    "A2": round(a2, 6),
                    "A3": round(a3, 6),
                    "A4": round(a4, 6),
                    "gain_repeated_A1_minus_A2": round(g_rep, 6),
                    "gain_fresh_A1_minus_A4": round(g_fresh, 6),
                    "recovered_r": None if r is None else round(r, 4),
                    "cost_continue_A3_minus_A2": round(c_cont, 6),
                    "gain_continue_A1_minus_A3": round(a1 - a3, 6),
                }
            out["per_seed"][str(s)] = row

    if len(out["per_seed"]) >= 2:
        for k in SLICES:
            vals = [out["per_seed"][str(s)][k] for s in seeds if str(s) in out["per_seed"]]
            a1 = sum(v["A1"] for v in vals) / len(vals)
            a2 = sum(v["A2"] for v in vals) / len(vals)
            a3 = sum(v["A3"] for v in vals) / len(vals)
            a4 = sum(v["A4"] for v in vals) / len(vals)
            g_rep = a1 - a2
            g_fresh = a1 - a4
            r = (g_rep / g_fresh) if abs(g_fresh) > 1e-12 else None
            out["mean"][k] = {
                "A1": round(a1, 6),
                "A2": round(a2, 6),
                "A3": round(a3, 6),
                "A4": round(a4, 6),
                "gain_repeated_A1_minus_A2": round(g_rep, 6),
                "gain_fresh_A1_minus_A4": round(g_fresh, 6),
                "recovered_r": None if r is None else round(r, 4),
                "cost_continue_A3_minus_A2": round(a3 - a2, 6),
                "gain_continue_A1_minus_A3": round(a1 - a3, 6),
            }
    return out


def compute_stage_b(arms: dict) -> dict:
    """Stage B triples at U=0.05 (B1, B2, A1), U=0.10 (A1, A2, A4), and U=0.2 (A4, B3, B4) on matched common_seeds."""
    out = {}
    triples = {
        "U_0.05": ("B1", "B2", "A1"),
        "U_0.10": ("A1", "A2", "A4"),
        "U_0.20": ("A4", "B3", "B4"),
    }
    for label, (one_u, two_u, one_2u) in triples.items():
        c_seeds = [s for s in (0, 1) if all((a, s) in arms for a in (one_u, two_u, one_2u))]
        if c_seeds:
            row = {"common_seeds": c_seeds}
            for k in SLICES:
                v1 = sum(arms[(one_u, s)][k] for s in c_seeds) / len(c_seeds)
                v2 = sum(arms[(two_u, s)][k] for s in c_seeds) / len(c_seeds)
                vf = sum(arms[(one_2u, s)][k] for s in c_seeds) / len(c_seeds)
                g_rep = v1 - v2
                g_fresh = v1 - vf
                r = (g_rep / g_fresh) if abs(g_fresh) > 1e-12 else None
                row[k] = {
                    one_u: round(v1, 6),
                    two_u: round(v2, 6),
                    one_2u: round(vf, 6),
                    f"gain_repeated_{one_u}_minus_{two_u}": round(g_rep, 6),
                    f"gain_fresh_{one_u}_minus_{one_2u}": round(g_fresh, 6),
                    "recovered_r": None if r is None else round(r, 4),
                    f"pair_diff_{two_u}_minus_{one_2u}": round(v2 - vf, 6),
                }
            out[label] = row
    return out


def compute_train_dev_gap(arms: dict, pass_ends: dict) -> dict:
    """EPOCH.md line 84: end-of-pass train args_nll vs dev_bpb_tool_args + dimensionless r_train vs r_dev."""
    per_arm = {}
    final_nll = {}
    for (arm, s), recs in sorted(pass_ends.items()):
        if not recs or (arm, s) not in arms:
            continue
        dev_args = arms[(arm, s)]["dev_bpb_tool_args"]
        last_rec = recs[-1]
        nll = float(last_rec["args_nll_last200"])
        final_nll[(arm, s)] = nll
        train_bpb_eq = nll / NATS_TO_BPB_DIVISOR
        entry = {
            "final_pass": int(last_rec.get("pass", len(recs) - 1)),
            "step": int(last_rec.get("step", arms[(arm, s)].get("steps", 0))),
            "loss_last200": round(float(last_rec["loss_last200"]), 6),
            "args_nll_last200": round(nll, 6),
            "train_bpb_equiv_5.013B": round(train_bpb_eq, 6),
            "dev_bpb_tool_args": round(dev_args, 6),
            "raw_args_nll_minus_dev_bpb": round(nll - dev_args, 6),
            "bpb_equiv_train_minus_dev": round(train_bpb_eq - dev_args, 6),
        }
        if len(recs) >= 2:
            p0 = recs[0]
            entry["pass0_step"] = int(p0.get("step", 0))
            entry["pass0_args_nll_last200"] = round(float(p0["args_nll_last200"]), 6)
            entry["pass1_minus_pass0_args_nll"] = round(nll - float(p0["args_nll_last200"]), 6)
        per_arm[f"{arm}_s{s}"] = entry

    triples_memorization = {}
    triples = {
        "U_0.05_s0": (("B1", 0), ("B2", 0), ("A1", 0)),
        "U_0.05_s1": (("B1", 1), ("B2", 1), ("A1", 1)),
        "U_0.10_scratch_s0": (("A1", 0), ("A2", 0), ("A4", 0)),
        "U_0.10_continue_s0": (("A1", 0), ("A3", 0), ("A4", 0)),
        "U_0.10_scratch_s1": (("A1", 1), ("A2", 1), ("A4", 1)),
        "U_0.10_continue_s1": (("A1", 1), ("A3", 1), ("A4", 1)),
        "U_0.20_s0": (("A4", 0), ("B3", 0), ("B4", 0)),
        "U_0.20_s1": (("A4", 1), ("B3", 1), ("B4", 1)),
    }
    for label, (k1, k2, kf) in triples.items():
        if k1 in final_nll and k2 in final_nll and kf in final_nll:
            dt_rep = final_nll[k1] - final_nll[k2]
            dt_fr = final_nll[k1] - final_nll[kf]
            dd_rep = arms[k1]["dev_bpb_tool_args"] - arms[k2]["dev_bpb_tool_args"]
            dd_fr = arms[k1]["dev_bpb_tool_args"] - arms[kf]["dev_bpb_tool_args"]
            r_tr = (dt_rep / dt_fr) if abs(dt_fr) > 1e-12 else None
            r_dv = (dd_rep / dd_fr) if abs(dd_fr) > 1e-12 else None
            tr_rep_bpb = dt_rep / NATS_TO_BPB_DIVISOR
            triples_memorization[label] = {
                "train_gain_rep_nats": round(dt_rep, 6),
                "train_gain_fresh_nats": round(dt_fr, 6),
                "train_gain_rep_bpb_equiv": round(tr_rep_bpb, 6),
                "dev_gain_rep_bpb": round(dd_rep, 6),
                "excess_rep_gain_bpb_equiv": round(tr_rep_bpb - dd_rep, 6),
                "r_train_args_nll": None if r_tr is None else round(r_tr, 4),
                "r_dev_bpb_tool_args": None if r_dv is None else round(r_dv, 4),
                "memorization_excess_r_train_minus_r_dev": (
                    None if (r_tr is None or r_dv is None) else round(r_tr - r_dv, 4)
                ),
                "two_pass_minus_2U_fresh_args_nll": round(final_nll[k2] - final_nll[kf], 6),
                "two_pass_minus_2U_fresh_dev_bpb": round(
                    arms[k2]["dev_bpb_tool_args"] - arms[kf]["dev_bpb_tool_args"], 6
                ),
            }
    return {"per_arm": per_arm, "triples_memorization": triples_memorization}


def compute_variance_decomposition(arms: dict, pass_ends: dict) -> dict:
    """Separate fixed-seed Pass-0 GPU nondeterminism (A1 vs A3 Pass 0) from between-seed (s1 - s0) variance."""
    pass0_rerun_pairs = {}
    gpu_nll_vars = []
    for s in (0, 1):
        pe_a1 = pass_ends.get(("A1", s)) or []
        pe_a3 = pass_ends.get(("A3", s)) or []
        if pe_a1 and pe_a3:
            p0_a1 = pe_a1[0]
            p0_a3 = pe_a3[0]
            dl = float(p0_a3["loss_last200"]) - float(p0_a1["loss_last200"])
            da = float(p0_a3["args_nll_last200"]) - float(p0_a1["args_nll_last200"])
            gpu_nll_vars.append(0.5 * (da ** 2))
            pass0_rerun_pairs[f"s{s}_A3p0_minus_A1"] = {
                "step_A1": int(p0_a1.get("step", 0)),
                "step_A3_pass0": int(p0_a3.get("step", 0)),
                "A1_args_nll_last200": round(float(p0_a1["args_nll_last200"]), 6),
                "A3_pass0_args_nll_last200": round(float(p0_a3["args_nll_last200"]), 6),
                "diff_loss_last200": round(dl, 6),
                "diff_args_nll_last200": round(da, 6),
                "diff_bpb_equiv_5.013B": round(da / NATS_TO_BPB_DIVISOR, 6),
            }

    sigma_gpu_nll = (sum(gpu_nll_vars) / len(gpu_nll_vars)) ** 0.5 if gpu_nll_vars else None
    between_seed = {}
    for k in SLICES:
        pvars = []
        diffs = {}
        for a_name in ("B1", "B2", "A1", "A2", "A3", "A4", "B3", "B4"):
            if (a_name, 0) in arms and (a_name, 1) in arms:
                d = float(arms[(a_name, 1)][k]) - float(arms[(a_name, 0)][k])
                diffs[a_name] = round(d, 6)
                pvars.append(0.5 * (d ** 2))
        between_seed[k] = {
            "n_pairs": len(pvars),
            "s1_minus_s0": diffs,
            "pooled_1seed_sd": round((sum(pvars) / len(pvars)) ** 0.5, 6) if pvars else None,
        }

    return {
        "fixed_seed_pass0_gpu_reruns": pass0_rerun_pairs,
        "sigma_gpu_args_nll": None if sigma_gpu_nll is None else round(sigma_gpu_nll, 6),
        "sigma_gpu_bpb_equiv": None if sigma_gpu_nll is None else round(sigma_gpu_nll / NATS_TO_BPB_DIVISOR, 6),
        "between_seed_dev_bpb": between_seed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms_json", help="JSON mapping 'A1_s0' -> {dev_bpb_tool_args, dev_bpb, ...}")
    ap.add_argument("--pass-ends", default="", help="Optional JSON mapping 'A1_s0' -> EP_PASS_ENDS list")
    args = ap.parse_args()
    raw = json.load(open(args.arms_json, "r", encoding="utf-8"))
    if "arms" in raw and isinstance(raw["arms"], dict):
        raw = raw["arms"]
    parsed = {}
    for key, val in raw.items():
        arm, seed_s = key.split("_s")
        parsed[(arm, int(seed_s))] = val
    out = {"stage_a": compute_stage_a(parsed), "stage_b_s0": compute_stage_b(parsed)}
    if args.pass_ends:
        pe_raw = json.load(open(args.pass_ends, "r", encoding="utf-8"))
        pe_parsed = {}
        for key, val in pe_raw.items():
            arm, seed_s = key.split("_s")
            pe_parsed[(arm, int(seed_s))] = val
        out["train_dev_gap"] = compute_train_dev_gap(parsed, pe_parsed)
        out["variance_decomposition"] = compute_variance_decomposition(parsed, pe_parsed)
    json.dump(out, sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
