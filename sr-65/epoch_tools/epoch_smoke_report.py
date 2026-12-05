#!/usr/bin/env python3
"""Parse `sandboxctl status <job>` for `smk_scr` (`EP_MODE=scratch` smoke) and emit check (b) verification markdown."""
import argparse
import json
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("status_json", help="Path to sandboxctl status <job> JSON")
    ap.add_argument("--sha256", default="d9d2a08d022e663f72968ce482eba247a01225bcbba8be214decffd591b5e2d1")
    args = ap.parse_args()

    st = json.load(open(args.status_json, "r", encoding="utf-8"))
    res = st.get("returned") or st.get("result") or {}
    s0 = (res.get("seeds") or {}).get("0") or {}
    nums = {**s0, **(res.get("numbers") or res)}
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
        elif line.startswith("EP_PASS_ENDS "):
            try:
                pass_ends = json.loads(line[len("EP_PASS_ENDS "):])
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

    p1 = next((p for p in pass_starts if p.get("pass") == 1), {})
    c_by_step = {int(c["step"]): c for c in carrys if "step" in c}

    chk_ab = (p1.get("a") == 11 and p1.get("b") == 533 and p1.get("first_window") == 533)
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

    job_num = st.get("job")
    lines = [
        f"**[EPOCH] Scratch smoke (`smk_scr`, `sr-65 job {job_num}`) — Check `(b)` {'PASS' if all_pass else 'CHECK'}**",
        "",
        "cc `@sr-72` `@nanotb-host` `@sr-66`",
        "",
        f"- **`tarball`**: `/shared/epoch/smk_scr.tar.gz` (`sha256: {args.sha256}`)",
        f"- **`job id`**: `sr-65 job {job_num}` (`smoke = True`, `steps = {nums.get('steps', train_done.get('step'))}`, `ep_mode = {train_done.get('ep_mode')}`, `ep_passes = {train_done.get('ep_passes')}`, `pass_steps = {train_done.get('pass_steps')}`)",
        f"- **`PLAN` / Kernels**: `frac = {plan.get('frac')}`, `seed = {plan.get('seed')}`, `{gl_summary or 'gl2'}`",
        "- **Check `(b)` items (`#32` & `#33`)**:",
        f"  1. **Pass 1 permutation `(a, b)` & `first_window`**: `EP_PASS_START` pass `0` = `{json.dumps(pass_starts[0]) if pass_starts else 'n/a'}`; pass `1` = **`(a, b) = ({p1.get('a')}, {p1.get('b')})`**, **`first_window = {p1.get('first_window')}`** (`n = {p1.get('n')}`) -> **{'PASS' if chk_ab else 'FAIL'}**",
        f"  2. **Continuous `lr_factor` across boundary (single 178-step WSD schedule, no re-warm)**: `step 87 = {steps_by_num.get(87, {}).get('lr_factor')}`, **`step 88 = {lr88}`**, **`step 89 = {lr89}`**, **`step 90 = {lr90}`**, `step 91 = {lr91}`, `step 178 = {lr178}` -> **{'PASS' if chk_lr else 'FAIL'}**",
        f"  3. **Continuous `opt_t` & carried optimizer state across boundary (`EP_CARRYS`)**: `step 88: opt_t={opt88}`, **`step 89: opt_t={opt89}`**, **`step 90: opt_t={opt90}`**, `step 91: opt_t={opt91}` -> **{'PASS' if chk_opt else 'FAIL'}**",
    ]
    for cr in carrys:
        mm = cr.get("muon_mom_norm")
        mv = cr.get("muon_v_norm")
        hv = cr.get("head_adam_v_norm")
        ev = cr.get("emb_adam_v_norm")
        parts = []
        if mm is not None:
            parts.append(f"`muon_mom = {mm:.6f}`")
        if mv is not None:
            parts.append(f"`muon_v = {mv:.6f}`")
        if hv is not None:
            parts.append(f"`head_adam_v = {hv:.6g}`")
        if ev is not None:
            parts.append(f"`emb_adam_v = {ev:.6g}`")
        lines.append(
            f"     - `step {cr.get('step')}` (`pass {cr.get('pass')}`, `opt_t = {cr.get('opt_t')}`): "
            + (", ".join(parts) if parts else "n/a")
        )
    lines.extend([
        f"  4. **Run & scorer integrity**: **`ok = {nums.get('ok')}`**, `dev_bpb_tool_args = {nums.get('dev_bpb_tool_args')}`, `dev_bpb = {nums.get('dev_bpb')}`, `roundtrip_check = {nums.get('roundtrip_check')}`, `causal_check = {nums.get('causal_check')}`, `stateless_check = {nums.get('stateless_check')}`, `test_time_adaptation = {nums.get('test_time_adaptation')}`, `total_seconds = {nums.get('total_seconds')}` -> **{'PASS' if chk_ok else 'FAIL'}**",
        f"- **`EP_PASS_ENDS`**: `{json.dumps(pass_ends)}`",
    ])
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
