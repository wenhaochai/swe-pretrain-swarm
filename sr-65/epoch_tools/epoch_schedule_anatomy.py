#!/usr/bin/env python3
"""Exact schedule & role-weight exposure anatomy across all [EPOCH] arms (A1-A4, B1-B4)."""
import ast
import json


def load_v1_schedule_fns():
    src = open("/opt/start/mainline/v1_130m/train.py", "r", encoding="utf-8").read()
    mod = ast.parse(src)
    ns = {}
    for node in mod.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("step_wsd_schedule", "compute_aux_schedules"):
            code = compile(ast.Module(body=[node], type_ignores=[]), "v1_train.py", "exec")
            exec(code, ns)
    return ns["step_wsd_schedule"], ns["compute_aux_schedules"]


def analyze_arm(name, P, passes, mode, step_wsd, aux_sched):
    total = P * passes
    by_pass = []
    for e in range(passes):
        sum_lr = 0.0
        sum_lr2 = 0.0
        sum_lr_af = 0.0
        sum_lr_mtp = 0.0
        mtp_on = 0
        first_rec = None
        last_rec = None
        peak_rec = None
        for k in range(1, P + 1):
            s = e * P + k
            if mode == "continue":
                sched_s, sched_tot = k, P
            else:
                sched_s, sched_tot = s, total
            warm = max(1, min(200, sched_tot // 100))
            mom_warm = max(1, min(200, sched_tot // 20))
            t_frac, lr, af, mom_cd = step_wsd(
                step_1idx=sched_s,
                total_steps=sched_tot,
                peak_lr=1.0,
                warmup_steps=warm,
                anneal_min=0.15,
            )
            af_dead, af_src, w6_cur, w7_cur, beta_conj, lam2, lam3, head_drop = aux_sched(
                t_frac, has_conj_vocab=True, use_mtp=True, anneal_min=0.15
            )
            mtp_w = lam2 + lam3
            # ShardedInklingMuonH momentum warmup & cooldown:
            opt_t = k if mode == "continue" else s
            mfrac = min(opt_t / mom_warm, 1.0)
            muon_b1 = (1.0 - mfrac) * 0.85 + mfrac * 0.95 - 0.10 * mom_cd

            sum_lr += lr
            sum_lr2 += lr * lr
            sum_lr_af += lr * af
            sum_lr_mtp += lr * mtp_w
            if mtp_w > 0.0:
                mtp_on += 1
            rec = {
                "step": s,
                "lr": round(lr, 6),
                "af": round(af, 6),
                "mtp_w": round(mtp_w, 6),
                "muon_b1": round(muon_b1, 5),
                "warm": warm,
                "mom_warm": mom_warm,
            }
            if k == 1:
                first_rec = rec
            if k == warm:
                peak_rec = rec
            if k == P:
                last_rec = rec
        by_pass.append({
            "pass": e,
            "steps": P,
            "sum_lr": round(sum_lr, 3),
            "mean_lr": round(sum_lr / P, 6),
            "sum_lr2": round(sum_lr2, 3),
            "sum_lr_af": round(sum_lr_af, 3),
            "sum_lr_mtp": round(sum_lr_mtp, 3),
            "mtp_active_steps": mtp_on,
            "first": first_rec,
            "at_warmup_end": peak_rec,
            "last": last_rec,
        })
    return {
        "arm": name,
        "P": P,
        "passes": passes,
        "mode": mode,
        "total_steps": total,
        "total_sum_lr": round(sum(p["sum_lr"] for p in by_pass), 3),
        "total_sum_lr2": round(sum(p["sum_lr2"] for p in by_pass), 3),
        "total_sum_lr_af": round(sum(p["sum_lr_af"] for p in by_pass), 3),
        "total_sum_lr_mtp": round(sum(p["sum_lr_mtp"] for p in by_pass), 3),
        "by_pass": by_pass,
    }


def main():
    step_wsd, aux_sched = load_v1_schedule_fns()
    arms = [
        ("A1", 12034, 1, "scratch"),
        ("A2", 12034, 2, "scratch"),
        ("A3", 12034, 2, "continue"),
        ("A4", 24068, 1, "scratch"),
        ("B1", 6017, 1, "scratch"),
        ("B2", 6017, 2, "scratch"),
        ("B3", 24068, 2, "scratch"),
        ("B4", 48136, 1, "scratch"),
    ]
    out = [analyze_arm(*a, step_wsd, aux_sched) for a in arms]
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
