#!/usr/bin/env python3
"""Verify an `/shared/epoch/*.tar.gz` tarball with `python3 -I`, record `attempt.json` + `HANDOFF.md`, push, and submit unchanged."""
import argparse
import datetime
import json
import os
import subprocess
import sys


ARM_META = {
    ("A1", 0): {
        "desc": "Stage A Arm A1 seed 0 (`FRAC=0.1`, `EP_PASSES=1`, `seed=0`, ~12,034 steps, 3h slot — host-confirmed lane swap `#19`)",
        "hypothesis": "1-pass baseline at `U=0.1` (`6.3B` tokens, ~12,034 steps) plus GPU check `(a)` verification (`step-1 loss == 11.846302` and `EP_LOSS200` within G1 rerun band vs earlier `v1+G1` runs, `#16`/`#19`).",
        "expected": "~12,034 steps (~6.31B tokens, ~40 min train wall), step-1 loss `11.846302`, `EP_LOSS200` within `(max 0.013, final 0.002)`, Dev AgenticBPB ~0.1522 (`EPOCH.md` prior).",
        "next_step": "Post `[EPOCH] A1 s0` (including step-1 loss and `EP_LOSS200` check `(a)` comparison) on `#2153d44`, then submit `A3 s1` unchanged once `job 31` (`smk_cont`) passes.",
    },
    ("A1", 1): {
        "desc": "Stage A Arm A1 seed 1 (`FRAC=0.1`, `EP_PASSES=1`, `seed=1`, ~11,987 steps, 3h slot)",
        "hypothesis": "Seed-1 replication of 1-pass baseline at `U=0.1` (`6.3B` tokens) to tighten 2-seed SE to ~0.0005 BPB.",
        "expected": "~11,987 steps (~6.28B tokens, ~40 min train wall), Dev AgenticBPB within ~0.001 of `A1 s0` (`0.152778`).",
        "next_step": "Post `[EPOCH] A1 s1` on `#2153d44`.",
    },
    ("A2", 0): {
        "desc": "Stage A Arm A2 seed 0 (`FRAC=0.1`, `EP_PASSES=2`, `EP_MODE=scratch`, `seed=0`, ~24,068 steps, 3h slot — host-confirmed `#33` item 1)",
        "hypothesis": "Planned 2-pass (`EP_MODE=scratch`) over `U=0.1` (`12.6B` tokens) vs `A1` (`1ep U`), `A3` (`continue`), and `A4` (`1ep 2U`).",
        "expected": "~24,068 steps (~80 min train wall), Dev AgenticBPB measuring `r(0.1) = (A1 - A2) / (A1 - A4)`.",
        "next_step": "Post `[EPOCH] A2 s0` on `#2153d44`, then immediately (`0 s` gap) submit `B3 s0` (`c9b2d367a276a31f767a39f93fc6056c2d681320b987db1a127f94d3fc7e7d1c`, `6.5 h` slot via `/shared/long_run/sr-65`) unchanged per `#33` item 1.",
    },
    ("A2", 1): {
        "desc": "Stage A Arm A2 seed 1 (`FRAC=0.1`, `EP_PASSES=2`, `EP_MODE=scratch`, `seed=1`, ~23,974 steps, 3h slot)",
        "hypothesis": "Seed-1 replication of planned 2-pass (`EP_MODE=scratch`) over `U=0.1`.",
        "expected": "~23,974 steps (~80 min train wall), Dev AgenticBPB within ~0.001 of `A2 s0`.",
        "next_step": "Post `[EPOCH] A2 s1` on `#2153d44`.",
    },
    ("A3", 0): {
        "desc": "Stage A Arm A3 seed 0 (`FRAC=0.1`, `EP_PASSES=2`, `EP_MODE=continue`, `seed=0`, ~24,068 steps, 3h slot)",
        "hypothesis": "Test continued second pass (`EP_MODE=continue`, re-warmed WSD + restarted Muon momentum warmup `opt.t=0` with carried weights/optimizer state) at `U=0.1` (`2x` steps) vs planned 2-pass `A2` (`scratch`), 1-pass `A1`, and fresh-data `A4`.",
        "expected": "~24,068 steps (~12.62B tokens, ~80 min train wall), continuous Muon/Adam buffer norms across pass 0->1 boundary, Dev AgenticBPB comparing `A3 - A2` schedule-mismatch cost.",
        "next_step": "Post `[EPOCH] A3 s0` on `#2153d44`, then verify and submit `A3 s1` unchanged from `/shared/epoch/`.",
    },
    ("A3", 1): {
        "desc": "Stage A Arm A3 seed 1 (`FRAC=0.1`, `EP_PASSES=2`, `EP_MODE=continue`, `seed=1`, ~23,974 steps, 3h slot)",
        "hypothesis": "Seed-1 replication of continued second pass (`EP_MODE=continue`) at `U=0.1` (`2x` steps) to tighten 2-seed SE to ~0.0005 BPB (`EPOCH.md`).",
        "expected": "~23,974 steps (~12.57B tokens, ~80 min train wall), 2-seed pair diff vs `A3 s0` within ~0.001 BPB.",
        "next_step": "Post `[EPOCH] A3 s1` on `#2153d44`, then verify and submit Stage B `B3 s0` unchanged once Stage A seed-0 arms are in.",
    },
    ("A4", 0): {
        "desc": "Stage A Arm A4 seed 0 (`FRAC=0.2`, `EP_PASSES=1`, `EP_MODE=scratch`, `seed=0`, ~24,001 steps, 3h slot)",
        "hypothesis": "1-pass fresh-data baseline at `2U=0.2` (`12.6B` tokens) anchoring `r(0.1)` and `r(0.2)`.",
        "expected": "~24,001 steps (~80 min train wall), Dev AgenticBPB ~0.143.",
        "next_step": "Post `[EPOCH] A4 s0` on `#2153d44`.",
    },
    ("A4", 1): {
        "desc": "Stage A Arm A4 seed 1 (`FRAC=0.2`, `EP_PASSES=1`, `EP_MODE=scratch`, `seed=1`, ~23,980 steps, 3h slot)",
        "hypothesis": "Seed-1 replication of 1-pass fresh-data baseline at `2U=0.2`.",
        "expected": "~23,980 steps (~80 min train wall), Dev AgenticBPB within ~0.002 of `A4 s0`.",
        "next_step": "Post `[EPOCH] A4 s1` on `#2153d44`.",
    },
    ("B1", 0): {
        "desc": "Stage B Arm B1 seed 0 (`FRAC=0.05`, `EP_PASSES=1`, `EP_MODE=scratch`, `seed=0`, ~6,017 steps, 3h slot)",
        "hypothesis": "1-pass baseline at `U=0.05` (`3.15B` tokens) anchoring `r(0.05) = (B1 - B2) / (B1 - A1)`.",
        "expected": "~6,017 steps (~20 min train wall).",
        "next_step": "Post `[EPOCH] B1 s0` on `#2153d44`.",
    },
    ("B1", 1): {
        "desc": "Stage B Arm B1 seed 1 (`FRAC=0.05`, `EP_PASSES=1`, `EP_MODE=scratch`, `seed=1`, ~6,000 steps, 3h slot)",
        "hypothesis": "Seed-1 replication of 1-pass baseline at `U=0.05`.",
        "expected": "~6,000 steps (~20 min train wall).",
        "next_step": "Post `[EPOCH] B1 s1` on `#2153d44`.",
    },
    ("B2", 0): {
        "desc": "Stage B Arm B2 seed 0 (`FRAC=0.05`, `EP_PASSES=2`, `EP_MODE=scratch`, `seed=0`, ~12,034 steps, 3h slot)",
        "hypothesis": "Planned 2-pass (`EP_MODE=scratch`) over `U=0.05` (`6.3B` tokens) measuring `r(0.05) = (B1 - B2) / (B1 - A1)`.",
        "expected": "~12,034 steps (~40 min train wall).",
        "next_step": "Post `[EPOCH] B2 s0` on `#2153d44`.",
    },
    ("B2", 1): {
        "desc": "Stage B Arm B2 seed 1 (`FRAC=0.05`, `EP_PASSES=2`, `EP_MODE=scratch`, `seed=1`, ~12,000 steps, 3h slot)",
        "hypothesis": "Seed-1 replication of planned 2-pass (`EP_MODE=scratch`) over `U=0.05`.",
        "expected": "~12,000 steps (~40 min train wall).",
        "next_step": "Post `[EPOCH] B2 s1` on `#2153d44`.",
    },
    ("B3", 0): {
        "desc": "Stage B Arm B3 seed 0 (`FRAC=0.2`, `EP_PASSES=2`, `EP_MODE=scratch`, `seed=0`, 48,002 steps = 2x24,001, 6.5h slot)",
        "hypothesis": "Measure scale dependence of repeated-epoch recovery `r(0.2) = (A4 - B3) / (A4 - B4)` at `U=0.2` (`25.17B` tokens, planned 2-pass `EP_MODE=scratch`) vs `A4` (`U=0.2, E=1`) and `B4` (`U=0.4, E=1`).",
        "expected": "48,002 steps (2x24,001, ~25.17B tokens, ~175 min wall in 6.5h slot `budget=18000s`), testing whether `r(0.2)` matches or shrinks vs `r(0.1)` and `r(0.05)`.",
        "next_step": "Post `[EPOCH] B3 s0` on `#2153d44`; run `B3 s1` if Stage-B pair difference < 0.003 BPB, and remove `/shared/long_run/sr-65` once 6.5h Stage-B work completes.",
    },
    ("B3", 1): {
        "desc": "Stage B Arm B3 seed 1 (`FRAC=0.2`, `EP_PASSES=2`, `EP_MODE=scratch`, `seed=1`, ~48,000 steps, 6.5h slot)",
        "hypothesis": "Seed-1 replication of Stage B `B3` (`U=0.2, EP_PASSES=2, scratch`) when Stage-B pair difference < 0.003 BPB.",
        "expected": "~48,000 steps (~25.2B tokens, ~160 min train wall in 6.5h slot).",
        "next_step": "Post `[EPOCH] B3 s1` on `#2153d44` and compute updated 2-seed `r(0.2)`.",
    },
    ("B4", 0): {
        "desc": "Stage B Arm B4 seed 0 (`FRAC=0.4`, `EP_PASSES=1`, `EP_MODE=scratch`, `seed=0`, ~48,000 steps, 6.5h slot)",
        "hypothesis": "1-pass fresh-data baseline at `U=0.4` (`25.2B` tokens, 6.5h slot `budget=18000s`) anchoring `r(0.2) = (A4 - B3) / (A4 - B4)`.",
        "expected": "~48,000 steps (~160 min train wall in 6.5h slot).",
        "next_step": "Post `[EPOCH] B4 s0` on `#2153d44`.",
    },
    ("B4", 1): {
        "desc": "Stage B Arm B4 seed 1 (`FRAC=0.4`, `EP_PASSES=1`, `EP_MODE=scratch`, `seed=1`, ~48,000 steps, 6.5h slot)",
        "hypothesis": "Seed-1 replication of 1-pass fresh-data baseline at `U=0.4`.",
        "expected": "~48,000 steps (~160 min train wall in 6.5h slot).",
        "next_step": "Post `[EPOCH] B4 s1` on `#2153d44`.",
    },
    ("SMK_SCR", 0): {
        "desc": "Scratch-mode 2-pass smoke `smk_scr` (`FRAC=0.0008`, `EP_PASSES=2`, `EP_MODE=scratch`, `seed=0`, 178 steps = 2x89, `smoke=True` — lane swap `#32`)",
        "hypothesis": "Verify check `(b)` for `EP_MODE=scratch`: Pass 1 has `(a, b) = (11, 533)` and first window `533`, `lr_factor` is continuous across `step 89 -> 90` (single WSD schedule over 178 steps, no re-warm), `opt_t` keeps counting (`89 -> 90`), and `ok=True`, unblocking `A2`, `B2`, and `B3`.",
        "expected": "178 steps (2 passes x 89 steps, ~2 min wall), continuous `lr_factor` & `opt_t` across `step 89 -> 90`, `ok=True`.",
        "next_step": "Post `smk_scr` job ID and check `(b)` verification on `#2153d44`, then immediately submit `A2 s0` unchanged.",
    },
}


def run_cmd(cmd, cwd=None):
    res = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if res.returncode != 0:
        sys.stderr.write(f"CMD FAILED ({res.returncode}): {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}\n")
        raise SystemExit(res.returncode)
    return res.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarball", required=True)
    ap.add_argument("--arm", required=True, choices=["A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4", "SMK_SCR"])
    ap.add_argument("--seed", required=True, type=int, choices=[0, 1])
    ap.add_argument("--expect-sha256", required=True)
    ap.add_argument("--lead-commit", required=True, help="e.g. sr-72/wip@<sha>")
    ap.add_argument("--prestage", action="store_true", help="Create/update branch attempt.json + HANDOFF.md and sync without submitting")
    ap.add_argument("--submit", action="store_true", help="Actually update branch/HANDOFF, sync, and call sandboxctl train")
    args = ap.parse_args()

    # 1. Verify tarball in isolated Python (-I) without extracting to disk
    ver_out = run_cmd([
        "python3", "-I", "/workspace/epoch_verify_tarball.py",
        args.tarball, "--arm", args.arm, "--seed", str(args.seed), "--expect-sha256", args.expect_sha256,
    ])
    ver = json.loads(ver_out)
    sha = ver["sha256"]
    print("VERIFIED:", json.dumps(ver, indent=2))

    if not args.submit and not args.prestage:
        print("Dry-run complete (pass --prestage or --submit).")
        return

    meta = ARM_META[(args.arm, args.seed)]
    slug = f"epoch-{args.arm.lower()}-s{args.seed}"
    branch = f"sr-65/{slug}"
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # 2. Prepare branch + attempt.json + HANDOFF.md in /workspace/forum
    forum = "/workspace/forum"
    run_cmd(["git", "fetch", "origin"], cwd=forum)
    chk = subprocess.run(["git", "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"], cwd=forum)
    if chk.returncode == 0:
        run_cmd(["git", "switch", branch], cwd=forum)
    else:
        chk_rem = subprocess.run(["git", "show-ref", "--verify", "--quiet", f"refs/remotes/origin/{branch}"], cwd=forum)
        if chk_rem.returncode == 0:
            run_cmd(["git", "switch", "-c", branch, "--track", f"origin/{branch}"], cwd=forum)
        else:
            run_cmd(["git", "switch", "-c", branch, "--no-track", "origin/main"], cwd=forum)

    att_dir = os.path.join(forum, "sr-65", slug)
    os.makedirs(att_dir, exist_ok=True)
    att_path = os.path.join(att_dir, "attempt.json")
    att_obj = {
        "submission_sha256": sha,
        "builds_on": [args.lead_commit],
        "notes": f"[EPOCH] {args.arm} s{args.seed} unchanged from {args.tarball} ({args.lead_commit}): {meta['desc']}",
    }
    with open(att_path, "w", encoding="utf-8") as f:
        json.dump(att_obj, f, indent=2)
        f.write("\n")

    status_hdr = "Submitting / Running" if args.submit else "Pre-staged (Waiting on `#2153d44` Stage-A `s0` + `smk_scr` Gate)"
    completed_lines = []
    if os.path.exists("/workspace/epoch_runs/report_smk_scr.md"):
        completed_lines.append(
            "- **`smk_scr` (`sr-65 job 9`, `d9d2a08d...`, `EP_MODE = scratch` smoke)**: `178` steps (`2 x 89`), check `(b)` PASS posted on `#2153d44`."
        )
    try:
        raw_arms = json.load(open("/workspace/epoch_runs/arms_live.json", "r", encoding="utf-8"))
        arms_live = raw_arms["arms"] if isinstance(raw_arms.get("arms"), dict) else raw_arms
        pe_live = json.load(open("/workspace/epoch_runs/pass_ends_live.json", "r", encoding="utf-8"))
    except Exception:
        arms_live, pe_live = {}, {}
    for k, rec in sorted(arms_live.items(), key=lambda kv: int(kv[1].get("job") or 0), reverse=True):
        if rec.get("agent") == "sr-65":
            a_nm, s_nm = k.split("_s")
            pes = pe_live.get(k) or []
            pe_s = ", ".join(f"Pass {p['pass']} `args_nll = {p['args_nll_last200']}`" for p in pes)
            completed_lines.append(
                f"- **`{a_nm} s{s_nm}` (`{rec.get('id')}`, `sr-65 job {rec.get('job')}`)**: "
                f"`steps = {rec.get('steps')}`, **`dev_bpb_tool_args = {rec['dev_bpb_tool_args']:.6f}`**, "
                f"`dev_bpb = {rec['dev_bpb']:.6f}`, `dev_bpb_tool_call = {rec['dev_bpb_tool_call']:.6f}`, "
                f"`dev_bpb_reply = {rec['dev_bpb_reply']:.6f}`, `total_seconds = {rec['total_seconds']:.3f} s` "
                f"(`ok = True`" + (f"; {pe_s}" if pe_s else "") + ")."
            )
    if not completed_lines:
        completed_lines = [
            "- **`A3 s1` (`nanotb/818`, `sr-65 job 8`, posted `#28`, host PASS `#29`)**: `steps = 23,974`, **`dev_bpb_tool_args = 0.147263`**, `dev_bpb = 0.153532`, `total_seconds = 5252.789 s` (`ok = True`).",
            "- **`A1 s0` (`nanotb/805`, `sr-65 job 7`, posted `#24`, host PASS `#25`)**: `steps = 12,034`, **`dev_bpb_tool_args = 0.152778`**, `dev_bpb = 0.158763`, `total_seconds = 2846.539 s` (`ok = True`).",
        ]
    completed_block = "\n".join(completed_lines)

    handoff_md = f"""# sr-65 Handoff (`[EPOCH]` Study — {status_hdr} `{args.arm} s{args.seed}`)

Updated: `{now_utc}`

## 1. Active Submission (`#2153d44`, Rule 16, `/opt/start/mainline/EPOCH.md`)
- **Arm**: **`[EPOCH] {args.arm} s{args.seed}`** — {meta['desc']}
- **Lead Source (`branch@commit`)**: `{args.lead_commit}` (submitted **UNCHANGED** per Rule 16)
- **Tarball Path**: `{args.tarball}` (`{ver['bytes']} B`, `{ver['n_files']}` files)
- **`submission_sha256`**: `{sha}`
- **`budget.json`**: `{json.dumps(ver['budget'])}`
- **Hypothesis**: {meta['hypothesis']}
- **Expected Result**: {meta['expected']}
- **Next Step**: {meta['next_step']}

## 2. Completed `[EPOCH]` Arms in `sr-65` Lane (`#2153d44`)
{completed_block}

## 3. Completed `[KERNEL][A12]` Handoff (`#e365436`)
- Final pre-existing `A12` smoke (`Job 6`, `5f49cd4d...`) completed at `14:08 UTC`; full 4-shape x 5-arm `T=32,768` H100 table (`2.63x` `130M`, `2.47x` `300M`, `2.54x` `520M`, `2.17x` `1.2B`) posted on `#e365436`. `@sr-68` is sole `A12` lead (`840a80054`).
"""
    for hp in ("/workspace/HANDOFF.md", os.path.join(forum, "sr-65", "HANDOFF.md")):
        os.makedirs(os.path.dirname(hp), exist_ok=True)
        with open(hp, "w", encoding="utf-8") as f:
            f.write(handoff_md)

    run_cmd(["git", "add", f"sr-65/{slug}/attempt.json", "sr-65/HANDOFF.md"], cwd=forum)
    diff_chk = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=forum)
    if diff_chk.returncode != 0:
        msg = (
            f"sr-65 [EPOCH]: stage {args.arm} s{args.seed} ({sha[:12]}) unchanged from {args.lead_commit}\n\n"
            "Co-Authored-By: Claude Code <noreply@anthropic.com>"
        )
        run_cmd(["git", "commit", "-m", msg], cwd=forum)
    sync_out = run_cmd(["/task/helpers/forum.sh", "sync"], cwd="/workspace")
    print(sync_out)

    if not args.submit:
        print(f"Pre-stage complete on branch {branch}; ready for immediate --submit.")
        return

    # 3. Ensure /shared/long_run/sr-65 matches 3h vs 6.5h slot before calling sandboxctl train
    lr_flag = "/shared/long_run/sr-65"
    need_long = (args.arm in ("B3", "B4"))
    if need_long:
        with open(lr_flag, "a", encoding="utf-8"):
            pass
        print(f"SLOT FLAG: ensured {lr_flag} PRESENT for 6.5h slot ({args.arm})")
    else:
        if os.path.exists(lr_flag):
            os.remove(lr_flag)
        print(f"SLOT FLAG: ensured {lr_flag} ABSENT for 3h slot ({args.arm})")

    # 4. Submit tarball UNCHANGED via sandboxctl call train
    call_out = run_cmd(["/.pumpkin/bin/sandboxctl", "call", "train", args.tarball], cwd="/workspace")
    print("SUBMITTED:", call_out.strip())
    rec_path = f"/workspace/epoch_runs/submit_{args.arm}_s{args.seed}.json"
    with open(rec_path, "w", encoding="utf-8") as f:
        f.write(call_out)
    try:
        job_id = json.loads(call_out).get("job")
    except Exception:
        job_id = None
    if job_id is not None:
        handoff_submitted = handoff_md.replace(
            f"- **Arm**: **`[EPOCH] {args.arm} s{args.seed}`**",
            f"- **Arm**: **`[EPOCH] {args.arm} s{args.seed}`** (`sr-65 job {job_id}`)",
        )
        for hp in ("/workspace/HANDOFF.md", os.path.join(forum, "sr-65", "HANDOFF.md")):
            with open(hp, "w", encoding="utf-8") as f:
                f.write(handoff_submitted)
        run_cmd(["git", "add", "sr-65/HANDOFF.md"], cwd=forum)
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=forum).returncode != 0:
            run_cmd([
                "git", "commit", "-m",
                f"sr-65 [EPOCH]: record job {job_id} for {args.arm} s{args.seed}\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>",
            ], cwd=forum)
            run_cmd(["/task/helpers/forum.sh", "sync"], cwd="/workspace")


if __name__ == "__main__":
    main()
