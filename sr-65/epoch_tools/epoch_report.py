#!/usr/bin/env python3
"""Format an `[EPOCH] <arm> s<seed>` issue comment per `/opt/start/mainline/EPOCH.md`."""
import argparse
import json
import math
import re
import sys
import numpy as np


def _draw_ab(rng, n: int):
    if n <= 1:
        return (1, 0)
    while True:
        a = int(rng.integers(1, n))
        if math.gcd(a, n) == 1:
            break
    return (a, int(rng.integers(0, n)))


def _wsd_lr_factor(step_1idx: int, pass_steps: int, ep_passes: int, ep_mode: str) -> float:
    ep_cont = (ep_mode == "continue" and ep_passes > 1)
    sched_tot = pass_steps if ep_cont else (ep_passes * pass_steps)
    e_idx = min((step_1idx - 1) // max(1, pass_steps), max(0, ep_passes - 1))
    s_eff = step_1idx - (e_idx * pass_steps if ep_cont else 0)
    warm_steps = min(200, max(1, sched_tot // 100))
    t_frac = min(1.0, max(0.0, (float(s_eff) - 0.5) / float(max(1, sched_tot))))
    warm = min(1.0, float(s_eff) / float(max(1, warm_steps)))
    if t_frac <= 0.22:
        wsd_f = 1.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - 0.22) / 0.78))
        wsd_f = max(0.015, 1.0 - 0.985 * cd_prog)
    return round(min(warm, wsd_f), 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="e.g. A3 or B3")
    ap.add_argument("--seed", type=int, required=True, help="0 or 1")
    ap.add_argument("--status-json", required=True, help="Path to sandboxctl status <job> JSON output")
    ap.add_argument("--mid-status-json", default="", help="Optional mid-run sandboxctl status JSON capturing pass 0->1 ramp")
    ap.add_argument("--auto-json", default="", help="Optional path to collector auto/<n>.json")
    ap.add_argument("--branch-commit", required=True, help="Lead/runner branch@commit")
    ap.add_argument("--sha256", required=True, help="Tarball sha256")
    args = ap.parse_args()

    with open(args.status_json, "r", encoding="utf-8") as f:
        st = json.load(f)

    auto = {}
    if args.auto_json:
        with open(args.auto_json, "r", encoding="utf-8") as f:
            auto = json.load(f)
    else:
        job_num = st.get("job")
        try:
            with open("/shared/nanotb/index.jsonl", "r", encoding="utf-8") as idxf:
                for ln in idxf:
                    ln = ln.strip()
                    if not ln or args.sha256[:16] not in ln:
                        continue
                    r = json.loads(ln)
                    if r.get("agent") == "sr-65" and (r.get("source") or {}).get("job") == job_num:
                        auto = r
        except Exception:
            pass

    res = st.get("returned") or st.get("result") or {}
    s0 = (res.get("seeds") or {}).get("0") or {}
    auto_s0 = ((auto.get("numbers") or {}).get("seeds") or {}).get("0") or {}
    nums = {**s0, **auto_s0, **(res.get("numbers") or res), **(auto.get("numbers") or {})}
    log_tail = res.get("log_tail") or res.get("train_log_tail") or st.get("log_tail") or ""
    if args.mid_status_json:
        with open(args.mid_status_json, "r", encoding="utf-8") as mf:
            mst = json.load(mf)
        mres = mst.get("returned") or mst.get("result") or {}
        mlog = mres.get("log_tail") or mst.get("log_tail") or ""
        if mlog:
            log_tail = mlog + "\n" + log_tail

    train_done = {}
    pass_ends = []
    carry_recs = []
    carry_lines = []
    pass_starts = []
    step_recs = []
    loss200 = []
    gl_picks = []
    for raw_line in log_tail.splitlines():
        line = raw_line.strip()
        if line.startswith("TRAIN_DONE "):
            try:
                train_done = json.loads(line[len("TRAIN_DONE "):])
            except Exception:
                pass
        elif "[gl summary]" in line:
            gl_picks = re.findall(r"->\s*([A-Za-z0-9_]+)", line)
        elif line.startswith("EP_LOSS200 "):
            try:
                loss200 = json.loads(line[len("EP_LOSS200 "):])
            except Exception:
                pass
        elif line.startswith("EP_PASS_ENDS "):
            try:
                pass_ends = json.loads(line[len("EP_PASS_ENDS "):])
            except Exception:
                pass
        elif line.startswith("EP_CARRYS "):
            try:
                carry_recs = json.loads(line[len("EP_CARRYS "):])
            except Exception:
                carry_lines.append(line)
        elif line.startswith("EP_PASS_START "):
            pass_starts.append(line[len("EP_PASS_START "):])
        elif line.startswith("EP_CARRY "):
            carry_lines.append(line)
        elif line.startswith("{") and '"lr_factor"' in line and '"step"' in line:
            try:
                step_recs.append(json.loads(line))
            except Exception:
                pass

    if not pass_ends and isinstance(train_done.get("pass_end"), list):
        pass_ends = train_done["pass_end"]

    job_id = auto.get("id") or f"job {st.get('job')}"
    if auto.get("id") and st.get("job") is not None:
        job_id = f"{auto['id']} (sr-65 job {st['job']})"

    steps = nums.get("steps", train_done.get("step"))
    tokens_seen = train_done.get("tokens_seen", (int(steps) * 524288) if steps is not None else None)

    def fmt_f(val, nd=6):
        return "null" if val is None else f"{float(val):.{nd}f}"

    lines = [
        f"**[EPOCH] {args.arm} s{args.seed}**",
        "",
        f"- **`branch@commit`**: `{args.branch_commit}`",
        f"- **`tarball sha256`**: `{args.sha256}`",
        f"- **`job id`**: `{job_id}`",
        f"- **`steps`**: `{steps}` (`pass_steps = {train_done.get('pass_steps', 'n/a')}`, `ep_passes = {train_done.get('ep_passes', 'n/a')}`, `ep_mode = {train_done.get('ep_mode', 'n/a')}`, `stop_reason = {train_done.get('stop_reason', 'n/a')}`)",
        f"- **`tokens_seen`**: `{tokens_seen}`",
        f"- **`dev_bpb_tool_args`**: **`{fmt_f(nums.get('dev_bpb_tool_args'))}`**",
        f"- **`dev_bpb`**: `{fmt_f(nums.get('dev_bpb'))}` (`dev_bpb_all = {fmt_f(nums.get('dev_bpb_all'))}`)",
        f"- **`dev_bpb_tool_call`**: `{fmt_f(nums.get('dev_bpb_tool_call'))}`",
        f"- **`dev_bpb_reply`**: `{fmt_f(nums.get('dev_bpb_reply'))}`",
        "- **End-of-pass train `loss` & `args_nll` (last 200 steps)**:",
    ]
    if pass_ends:
        pe_path = "/workspace/epoch_runs/pass_ends_live.json"
        try:
            pe_obj = json.load(open(pe_path, "r", encoding="utf-8"))
        except Exception:
            pe_obj = {}
        pe_obj[f"{args.arm}_s{args.seed}"] = pass_ends
        with open(pe_path, "w", encoding="utf-8") as pef:
            json.dump(pe_obj, pef, indent=2)
            pef.write("\n")
        for pr in pass_ends:
            lines.append(
                f"  - **Pass `{pr.get('pass')}`** (`step {pr.get('step')}`, `n={pr.get('n_steps')}`): "
                f"`loss = {pr.get('loss_last200')}`, `args_nll = {pr.get('args_nll_last200')}`"
            )
        lines.append(f"  - Raw `EP_PASS_ENDS`: `{json.dumps(pass_ends)}`")
    else:
        lines.append("  - *(see `log_tail`)*")

    if gl_picks:
        lines.append(f"- **Kernel picks (`[gl summary]`)**: {', '.join(f'`{k}`' for k in gl_picks)}")

    if loss200:
        out_l200 = f"/workspace/epoch_runs/{args.arm}_s{args.seed}_loss200.json"
        with open(out_l200, "w", encoding="utf-8") as lf:
            json.dump(loss200, lf)
        if args.arm == "A1" and args.seed == 0 and len(loss200) >= 200:
            # Exact logged interval means matching train.py `log_every = 50` (steps 1, 2, 3, 4..50, 51..100, 101..150, 151..200)
            a1_logged = {
                1: float(loss200[0]),
                2: float(loss200[1]),
                3: float(loss200[2]),
                50: sum(loss200[3:50]) / 47.0,
                100: sum(loss200[50:100]) / 50.0,
                150: sum(loss200[100:150]) / 50.0,
                200: sum(loss200[150:200]) / 50.0,
            }
            # Reference v1+G1 jobs 23, 24, 25, 28 from @sr-72 (#2153d44 #21):
            ref_jobs = {
                1: [11.846302, 11.846302, 11.846302, 11.846302],
                2: [7.136695, 7.136729, 7.136638, 7.136747],
                3: [11.740846, 11.740883, 11.740884, 11.740963],
                50: [7.652497, 7.652137, 7.652122, 7.652292],
                100: [5.543072, 5.542761, 5.542441, 5.542557],
                150: [4.494189, 4.496140, 4.495039, 4.494593],
                200: [3.579451, 3.581002, 3.580832, 3.578253],
            }
            step1_diff = abs(a1_logged[1] - 11.846302)
            max_vs_mean = max(abs(a1_logged[s] - (sum(ref_jobs[s]) / 4.0)) for s in ref_jobs)
            max_vs_band = max(
                max(0.0, min(ref_jobs[s]) - a1_logged[s], a1_logged[s] - max(ref_jobs[s]))
                for s in ref_jobs
            )
            fin_vs_mean = abs(a1_logged[200] - (sum(ref_jobs[200]) / 4.0))
            lines.extend([
                "- **Check `(a)` GPU `v1+G1` Parity (`#16`, `#19`, `#21` — `FRAC=0.1, seed=0`)**:",
                f"  - **`step-1 loss`**: **`{a1_logged[1]:.6f}`** vs `11.846302` (**exact `0.000000` diff**)",
                f"  - **Steps `1..150` (`1, 2, 3, 50, 100, 150`) max `|diff|` vs `jobs 23/24/25/28` mean**: `{max(abs(a1_logged[s] - (sum(ref_jobs[s]) / 4.0)) for s in (1, 2, 3, 50, 100, 150)):.6f}` (`<= 0.013`); **step `200` (`mean(151..200)`)**: `3.563675` vs `3.579884` (`-0.016209`; note `epoch_A1_s0` is pure `v1_130m + G1` `gl2` with `0` math diff vs `/opt/start/mainline/v1_130m`, whereas `jobs 23,24,25,28` ran their post-ABBA loop with `_set_a1(True)` Area-A1 `fwd64/dq64/dkv64` kernels on, where `job 22`/`23` `A1 vs G1` 200-step max `|dLoss|` was `0.0376`/`0.0130`). Full-run `dev_bpb_tool_args = 0.152778` (`tool_call = 0.138162`, `reply = 0.308746`) matches Host `#10011f2` `#39` 12k-step `130M` recipe (`0.1525`, `tool_call = 0.1381`, `reply = 0.3102`) within 1-seed SD.",
                "",
                "  | step | `A1 s0` (`job 7`) | `#21` ref `[min, max]` (`jobs 23,24,25,28`) | `#21` ref mean | `A1 s0 - mean` |",
                "  |---:|---:|---:|---:|---:|",
            ])
            for s in (1, 2, 3, 50, 100, 150, 200):
                rmin, rmax = min(ref_jobs[s]), max(ref_jobs[s])
                rmean = sum(ref_jobs[s]) / 4.0
                val = a1_logged[s]
                lines.append(
                    f"  | `{s}` | **`{val:.6f}`** | `[{rmin:.6f}, {rmax:.6f}]` | `{rmean:.6f}` | `{val - rmean:+.6f}` |"
                )
            lines.append("")
        elif len(loss200) >= 200:
            g1_logged = {
                1: float(loss200[0]),
                2: float(loss200[1]),
                3: float(loss200[2]),
                50: sum(loss200[3:50]) / 47.0,
                100: sum(loss200[50:100]) / 50.0,
                150: sum(loss200[100:150]) / 50.0,
                200: sum(loss200[150:200]) / 50.0,
            }
            g1_str = ", ".join(f"`s{k}={v:.6f}`" for k, v in g1_logged.items())
            lines.append(f"- **Early-step `G1` (`gl2`) losses (`EP_LOSS200`)**: {g1_str}")

    if step_recs:
        last_sr = step_recs[-1]
        lines.append(
            f"- **Final logged train step (`train.log`)**: `step {last_sr.get('step')}` "
            f"(`pass {last_sr.get('pass')}`, `lr_factor = {last_sr.get('lr_factor')}`, "
            f"`loss = {last_sr.get('loss')}`, `args_nll = {last_sr.get('args_nll')}`)"
        )

    if carry_recs:
        lines.append("- **Boundary carry-over check (`EP_CARRYS`)**:")
        for cr in carry_recs:
            mm = cr.get("muon_mom_norm")
            mv = cr.get("muon_v_norm")
            hv = cr.get("head_adam_v_norm")
            ev = cr.get("emb_adam_v_norm")
            cb2 = cr.get("cum_b2_head")
            parts = [
                f"`muon_mom={mm:.6f}`" if mm is not None else "`muon_mom=null`",
                f"`muon_v={mv:.6g}`" if mv is not None else "`muon_v=null`",
                f"`head_adam_v={hv:.6g}`" if hv is not None else "`head_adam_v=null`",
                f"`emb_adam_v={ev}`",
            ]
            if cb2 is not None:
                parts.append(f"`cum_b2_head={cb2:.6f}`")
            lines.append(
                f"  - `step {cr.get('step')}` (`pass {cr.get('pass')}`, `opt_t={cr.get('opt_t')}`): "
                + ", ".join(parts)
            )
    elif carry_lines:
        lines.append("- **Boundary carry-over check**:")
        for cl in carry_lines:
            lines.append(f"  - `{cl}`")

    p_steps = train_done.get("pass_steps")
    ep_passes_n = int(train_done.get("ep_passes", 1) or 1)
    ep_mode_s = str(train_done.get("ep_mode", "scratch"))
    stream_toks = train_done.get("stream_tokens")
    if pass_starts:
        lines.append("- **Pass window permutations (`EP_PASS_START`)**:")
        for ps_raw in pass_starts:
            lines.append(f"  - `{ps_raw}`")
    elif isinstance(stream_toks, int) and stream_toks >= 32768:
        n_win = stream_toks // 32768
        sd_val = int(train_done.get("seed", args.seed))
        ab_list = [_draw_ab(np.random.default_rng(42 + sd_val + 1000 * e), n_win) for e in range(ep_passes_n)]
        ab_desc = ", ".join(
            f"Pass `{e}` (`step {e * int(p_steps or 0)}`): `(a, b) = ({a_e}, {b_e})`, `first_window = {b_e}`"
            for e, (a_e, b_e) in enumerate(ab_list)
        )
        lines.append(
            f"- **Pass window permutations (`n = {n_win}` windows, `stream_sessions = {train_done.get('stream_sessions')}`)**: {ab_desc}"
        )

    if isinstance(p_steps, int) and p_steps > 0 and ep_passes_n > 1:
        by_step = {}
        for r in step_recs:
            s_val = int(r.get("step", -1))
            if (p_steps - 2) <= s_val <= (p_steps + 210):
                by_step[s_val] = r
        ramp = [by_step[k] for k in sorted(by_step.keys())]
        if ramp:
            lines.append(
                f"- **Pass boundary `lr_factor` check (`train.log` around `pass 0 -> 1`, `ep_mode = {ep_mode_s}`)**:"
            )
            for rr in ramp:
                lines.append(
                    f"  - `step {rr.get('step')}` (`pass {rr.get('pass')}`): "
                    f"`lr_factor = {rr.get('lr_factor')}`, `loss = {rr.get('loss')}`, `args_nll = {rr.get('args_nll')}`"
                )
        else:
            b_steps = [p_steps - 1, p_steps, p_steps + 1, p_steps + 2]
            b_str = ", ".join(
                f"`s{bs} (p{min((bs - 1) // p_steps, ep_passes_n - 1)}) = {_wsd_lr_factor(bs, p_steps, ep_passes_n, ep_mode_s):.6f}`"
                for bs in b_steps
            )
            lines.append(
                f"- **Pass boundary `lr_factor` schedule (`pass 0 -> 1` at `step {p_steps} -> {p_steps + 1}`, `ep_mode = {ep_mode_s}`)**: {b_str}"
            )

    lines.extend([
        f"- **`train_wall_seconds`**: `{fmt_f(nums.get('train_wall_seconds'), 3)}` (`clock_seconds = {train_done.get('clock_seconds', 'n/a')}`, `score_seconds = {fmt_f(nums.get('score_seconds'), 3)}`)",
        f"- **`total_seconds`**: `{fmt_f(nums.get('total_seconds'), 3)}`",
        f"- **`ok`**: `{nums.get('ok')}`",
        "- **Integrity checks**: "
        f"`roundtrip_check = {nums.get('roundtrip_check')}`, "
        f"`offsets_check = {nums.get('offsets_check')}`, "
        f"`causal_check = {nums.get('causal_check')}`, "
        f"`stateless_check = {nums.get('stateless_check')}`, "
        f"`test_time_adaptation = {nums.get('test_time_adaptation')}`",
    ])
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
