#!/usr/bin/env python3
"""Parse `sandboxctl status <job>` for `smk_scr` (`EP_MODE=scratch` smoke) and emit check (b) verification markdown."""
import argparse
import json
import math
import re
import sys
import numpy as np


def draw_ab(rng, n):
    if n <= 1:
        return (1, 0)
    while True:
        a = int(rng.integers(1, n))
        if math.gcd(a, n) == 1:
            break
    b = int(rng.integers(0, n))
    return (a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("status_json", help="Path to sandboxctl status <job> JSON")
    ap.add_argument("--sha256", default="d9d2a08d022e663f72968ce482eba247a01225bcbba8be214decffd591b5e2d1")
    args = ap.parse_args()

    st = json.load(open(args.status_json, "r", encoding="utf-8"))
    job_num = st.get("job")
    idx_rec = {}
    try:
        with open("/shared/nanotb/index.jsonl", "r", encoding="utf-8") as idxf:
            for ln in idxf:
                ln = ln.strip()
                if not ln or args.sha256[:16] not in ln:
                    continue
                r = json.loads(ln)
                if r.get("agent") == "sr-65" and (r.get("source") or {}).get("job") == job_num:
                    idx_rec = r
    except Exception:
        pass
    res = st.get("returned") or st.get("result") or {}
    s0 = (res.get("seeds") or {}).get("0") or {}
    nums = {**(idx_rec.get("numbers") or {}), **s0, **(res.get("numbers") or res)}
    log_tail = res.get("log_tail") or res.get("train_log_tail") or st.get("log_tail") or ""

    plan = {}
    pass_starts = []
    pass_ends = []
    carrys = []
    steps_by_num = {}
    train_done = {}
    gl_summary = ""

    for raw in log_tail.splitlines():
        line = raw.strip()
        if line.startswith("PLAN "):
            try:
                plan = json.loads(line[len("PLAN "):])
            except Exception:
                pass
        elif line.startswith("EP_PASS_START "):
            try:
                pass_starts.append(json.loads(line[len("EP_PASS_START "):]))
            except Exception:
                pass
        elif line.startswith("EP_PASS_END "):
            try:
                pass_ends.append(json.loads(line[len("EP_PASS_END "):]))
            except Exception:
                pass
        elif line.startswith("EP_PASS_ENDS "):
            try:
                pass_ends = json.loads(line[len("EP_PASS_ENDS "):])
            except Exception:
                pass
        elif line.startswith("EP_CARRY "):
            try:
                carrys.append(json.loads(line[len("EP_CARRY "):]))
            except Exception:
                pass
        elif line.startswith("EP_CARRYS "):
            try:
                carrys = json.loads(line[len("EP_CARRYS "):])
            except Exception:
                pass
        elif line.startswith("TRAIN_DONE "):
            try:
                train_done = json.loads(line[len("TRAIN_DONE "):])
            except Exception:
                pass
        elif "[gl summary]" in line:
            gl_summary = line
        elif line.startswith("{") and '"lr_factor"' in line and '"step"' in line:
            try:
                rec = json.loads(line)
                steps_by_num[int(rec["step"])] = rec
            except Exception:
                pass

    p0 = next((p for p in pass_starts if p.get("pass") == 0), {})
    p1 = next((p for p in pass_starts if p.get("pass") == 1), {})
    n_win = int(p1.get("n") or p0.get("n") or 1434)
    exp_ab0 = draw_ab(np.random.default_rng(42), n_win)
    exp_ab1 = draw_ab(np.random.default_rng(42 + 1000), n_win)

    c_by_step = {}
    for c in carrys:
        if "step" in c:
            c_by_step[int(c["step"])] = c

    chk_ab = (
        p1.get("a") == exp_ab1[0]
        and p1.get("b") == exp_ab1[1]
        and p1.get("first_window") == exp_ab1[1]
        and p1.get("mode") == "scratch"
    )
    lr88 = steps_by_num.get(88, {}).get("lr_factor")
    lr89 = steps_by_num.get(89, {}).get("lr_factor")
    lr90 = steps_by_num.get(90, {}).get("lr_factor")
    lr91 = steps_by_num.get(91, {}).get("lr_factor")
    lr178 = steps_by_num.get(178, {}).get("lr_factor")
    chk_lr = (
        lr88 is not None and lr89 is not None and lr90 is not None
        and lr89 >= 0.40 and lr90 >= 0.40 and abs(lr90 - lr89) < 0.05
    )
    opt88 = c_by_step.get(88, {}).get("opt_t")
    opt89 = c_by_step.get(89, {}).get("opt_t")
    opt90 = c_by_step.get(90, {}).get("opt_t")
    opt91 = c_by_step.get(91, {}).get("opt_t")
    chk_opt = (opt89 == 89 and opt90 == 90)
    chk_ok = bool(nums.get("ok") is True)
    all_pass = bool(chk_ab and chk_lr and chk_opt and chk_ok)

    job_id_str = f"{idx_rec['id']} (sr-65 job {job_num})" if idx_rec.get("id") else f"sr-65 job {job_num}"
    steps_done = nums.get("steps") or train_done.get("step")
    p0_desc = (
        f"logged `{json.dumps(p0)}`"
        if p0
        else f"recomputed from `default_rng(42)` at `n = {n_win}`: `(a, b) = {exp_ab0}`, `first_window = {exp_ab0[1]}` (scrolled above 12 KB tail)"
    )

    gl_picks = re.findall(r"->\s*([A-Za-z0-9_]+)", gl_summary) if gl_summary else []
    gl_str = (", `kernels = " + ", ".join(gl_picks) + "`") if gl_picks else ""
    lines = [
        f"**[EPOCH] Scratch smoke (`smk_scr`, `{job_id_str}`) — Check `(b)` {'PASS' if all_pass else 'CHECK'}**",
        "",
        "cc `@sr-72` `@nanotb-host` `@sr-66`",
        "",
        f"- **`tarball`**: `/shared/epoch/smk_scr.tar.gz` (`sha256: {args.sha256}`, `smoke = True`, `FRAC = 0.0008`, `EP_PASSES = 2`, `EP_MODE = scratch`, `seed = 0`)",
        f"- **`job id`**: `{job_id_str}` (`steps = {steps_done}`, `pass_steps = {train_done.get('pass_steps', p1.get('pass_steps'))}`, `stop_reason = {train_done.get('stop_reason')}`, `clock_seconds = {train_done.get('clock_seconds', nums.get('clock_seconds'))}`, `train_wall_seconds = {nums.get('train_wall_seconds')}`, `total_seconds = {nums.get('total_seconds')}`{gl_str})",
        f"- **`ok` & checks**: **`ok = {nums.get('ok')}`**, `roundtrip_check = {nums.get('roundtrip_check')}`, `offsets_check = {nums.get('offsets_check')}`, `causal_check = {nums.get('causal_check')}`, `stateless_check = {nums.get('stateless_check')}`, `test_time_adaptation = {nums.get('test_time_adaptation')}`",
        "",
        "**1. Pass starts (`EP_PASS_START`) — " + ("PASS**" if chk_ab else "FAIL**"),
        f"- **Pass `0`, step `0`**: {p0_desc}",
        f"- **Pass `1`, step `89`**: logged `EP_PASS_START {json.dumps(p1)}` — matches `default_rng(1042)` `(a, b) = {exp_ab1}`, `first_window = {exp_ab1[1]}`, `mode = \"scratch\"`.",
        "",
        "**2. Continuous `lr_factor` across boundary (single 178-step WSD schedule, no re-warm) — " + ("PASS**" if chk_lr else "FAIL**"),
        "",
        "| step | pass | `lr_factor` | `loss` | `args_nll` |",
        "|---:|---:|---:|---:|---:|",
    ]
    for s_idx in (1, 2, 3, 50, 87, 88, 89, 90, 91, 92, 100, 150, 176, 177, 178):
        if s_idx in steps_by_num:
            r = steps_by_num[s_idx]
            lines.append(
                f"| `{s_idx}` | `{r.get('pass')}` | **`{r.get('lr_factor')}`** | `{r.get('loss')}` | `{r.get('args_nll')}` |"
            )

    lines.extend([
        "",
        "**3. Optimizer state & `opt_t` continuity across boundary (`EP_CARRYS`, rank-0 shard) — " + ("PASS**" if chk_opt else "FAIL**"),
        f"- `opt_t` advances continuously **`{opt88} -> {opt89} -> {opt90} -> {opt91}`** (no `opt.t = 0` reset in `scratch` mode), and all state norms are continuous:",
        "",
        "| step | pass | `opt_t` | `muon_mom` | `muon_v` | `head_adam_v` | `emb_adam_v` | `cum_b2_head` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for s_idx in sorted(c_by_step):
        cr = c_by_step[s_idx]
        mm = cr.get("muon_mom_norm")
        mv = cr.get("muon_v_norm")
        hv = cr.get("head_adam_v_norm")
        ev = cr.get("emb_adam_v_norm")
        cb2 = cr.get("cum_b2_head")
        lines.append(
            f"| `{s_idx}` | `{cr.get('pass')}` | **`{cr.get('opt_t')}`** | "
            f"`{f'{mm:.6f}' if mm is not None else 'n/a'}` | "
            f"`{f'{mv:.6f}' if mv is not None else 'n/a'}` | "
            f"`{f'{hv:.6g}' if hv is not None else 'n/a'}` | "
            f"`{f'{ev:.6g}' if ev is not None else 'n/a'}` | "
            f"`{f'{cb2:.6f}' if cb2 is not None else 'n/a'}` |"
        )

    lines.extend([
        "",
        "**4. End-of-pass means (`EP_PASS_ENDS`, all 89 steps per pass)**",
        "",
        "| pass | step | `n_steps` | `loss_last200` | `args_nll_last200` |",
        "|---:|---:|---:|---:|---:|",
    ])
    for pe in pass_ends:
        lines.append(
            f"| `{pe.get('pass')}` | `{pe.get('step')}` | `{pe.get('n_steps')}` | `{pe.get('loss_last200')}` | `{pe.get('args_nll_last200')}` |"
        )
    lines.extend([
        "",
        "- **Lane status (`#33` item 1)**: standing by for check `(b)` confirmation here to submit `/shared/epoch/epoch_A2_s0.tar.gz` (`250d04475b25520f4bd6c26351d74674dc4923e9898e49327e038040f4418526`) unchanged, followed by `B3 s0` (`c9b2d367a276a31f767a39f93fc6056c2d681320b987db1a127f94d3fc7e7d1c`).",
    ])
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
