#!/usr/bin/env python3
"""Live [V2][130m] Group C harvest & SHA-matched scoreboard scanner.

Maps every 64-hex tarball SHA-256 mentioned in [V2][130m] git-bug threads directly to
/shared/nanotb/index.jsonl["numbers"], giving real-time single-seed & 2-seed verdicts
against the host v1_130m baseline (s0=0.152156, s1=0.152253, mean=0.152205, B=0.0010).
"""
from __future__ import annotations

import json
import re
import subprocess
from collections import defaultdict

HOST_S0 = 0.152156
HOST_S1 = 0.152253
HOST_MEAN = 0.5 * (HOST_S0 + HOST_S1)
S_BASE = abs(HOST_S0 - HOST_S1)
BAR = max(2.0 * S_BASE, 0.0010)
ACCEPT_THRESH = HOST_MEAN - BAR


def load_v2_sha_map():
    subprocess.run(
        ["git", "-C", "/tmp/forum", "bug", "pull", "origin"],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    out = subprocess.check_output(["git", "-C", "/tmp/forum", "bug", "bug"], text=True)
    v2_lines = [l for l in out.splitlines() if "[V2]" in l]
    sha_to_bug = {}
    bug_meta = {}
    for l in v2_lines:
        parts = l.split("\t")
        bid = parts[0].strip()
        state = parts[1].strip() if len(parts) > 1 else "?"
        title = parts[2].strip() if len(parts) > 2 else l
        show = subprocess.check_output(["git", "-C", "/tmp/forum", "bug", "bug", "show", bid], text=True)
        m_act = re.search(r"actors:\s*([^\n]+)", show)
        actor = m_act.group(1).strip() if m_act else "?"
        bug_meta[bid] = {"state": state, "title": title, "actor": actor, "shas": []}
        for sha in re.findall(r"\b[0-9a-f]{64}\b", show):
            sha_to_bug[sha] = bid
            if sha not in bug_meta[bid]["shas"]:
                bug_meta[bid]["shas"].append(sha)
    return sha_to_bug, bug_meta


def main() -> None:
    sha_to_bug, bug_meta = load_v2_sha_map()
    by_bug = defaultdict(list)

    print(f"=== /shared/nanotb/index.jsonl runs >= nanotb/608 (Host v1_130m: s0={HOST_S0:.6f}, s1={HOST_S1:.6f}, mean={HOST_MEAN:.6f}, accept < {ACCEPT_THRESH:.6f}) ===")
    with open("/shared/nanotb/index.jsonl", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            n = int(r.get("n") or 0)
            num = r.get("numbers") or {}
            steps = num.get("steps")
            sha = ""
            if r.get("files"):
                sha = r["files"][0].get("sha256", "")
            bid = sha_to_bug.get(sha)
            if bid:
                by_bug[bid].append(r)
            if n < 608 and not bid:
                continue
            bpb = num.get("dev_bpb_tool_args")
            mode = num.get("mode", "?")
            tot_s = num.get("total_seconds")
            ok = num.get("ok")
            tag = f"[{bid} {bug_meta[bid]['title'][:44]}]" if bid else f"[{r.get('commit_ref') or r.get('note', '')[:44]}]"
            bpb_s = f"{bpb:.6f}" if isinstance(bpb, (int, float)) else "  smoke   "
            vs_s = ""
            if isinstance(bpb, (int, float)) and steps in (12034, 11987):
                ref = HOST_S0 if steps == 12034 else HOST_S1
                vs_s = f"d_seed={bpb - ref:+.6f}"
            elif isinstance(bpb, (int, float)) and bid:
                vs_s = f"d_mean={bpb - HOST_MEAN:+.6f}"
            tot_str = f"{tot_s:7.1f}s" if isinstance(tot_s, (int, float)) else "   n/a  "
            print(f"  {r['id']:10s} {r.get('agent','?'):6s} ok={str(ok):5s} steps={str(steps):6s} bpb={bpb_s} {vs_s:18s} {tot_str} {tag}")

    print("\n=== [V2][130m] Candidate Leaderboard (Completed Non-Smoke Runs) ===")
    scored_rows = []
    for bid, runs in by_bug.items():
        full_runs = [
            r for r in runs
            if (r.get("numbers") or {}).get("mode") == "speedrun"
            and isinstance((r.get("numbers") or {}).get("dev_bpb_tool_args"), (int, float))
            and (r.get("numbers") or {}).get("budget_seconds", 9000.0) >= 5000.0
        ]
        if not full_runs:
            continue
        bpbs = [r["numbers"]["dev_bpb_tool_args"] for r in full_runs]
        mean_bpb = sum(bpbs) / len(bpbs)
        scored_rows.append((mean_bpb, bid, full_runs))
    scored_rows.sort(key=lambda x: x[0])
    if not scored_rows:
        print("  (none yet)")
    for mean_bpb, bid, full_runs in scored_rows:
        meta = bug_meta[bid]
        d_mean = mean_bpb - HOST_MEAN
        verdict = "ACCEPT (<0.151205)" if mean_bpb < ACCEPT_THRESH else ("KO-BAND" if abs(d_mean) <= BAR else "REJECT")
        pts = ", ".join(f"{r['id']}:steps={r['numbers'].get('steps')}->{r['numbers']['dev_bpb_tool_args']:.6f}" for r in full_runs)
        print(f"  {bid} ({meta['actor']:5s}) n={len(full_runs)} mean={mean_bpb:.6f} (d={d_mean:+.6f}) [{verdict:18s}] {meta['title'][:58]} | {pts}")


if __name__ == "__main__":
    main()
