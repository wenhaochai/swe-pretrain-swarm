#!/usr/bin/env python3
"""Harvest peer-reported `EP_PASS_ENDS` / Pass-0 & Pass-1 `loss` & `args_nll` from `#2153d44` into `pass_ends_live.json`."""
import argparse
import json
import re
import subprocess


ARM_RE = re.compile(r"\[EPOCH\]\s+(A[1-4]|B[1-4])\s+s([01])\b")
PASS_LINE_RE = re.compile(
    r"Pass\s+`?([01])`?[^\n]*?step\s+`?(\d+)`?[^\n]*?loss(?:_last200)?\s*=\s*`?([0-9.]+)`?[^\n]*?args_nll(?:_last200)?\s*=\s*`?([0-9.]+)`?",
    re.I,
)
JSON_PE_RE = re.compile(r"(\[\s*\{\s*\"pass\"\s*:\s*0.*?\}\s*\])")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/epoch_runs/pass_ends_live.json")
    args = ap.parse_args()

    try:
        cur = json.load(open(args.out, "r", encoding="utf-8"))
    except Exception:
        cur = {}

    txt = subprocess.check_output(
        ["git", "-C", "/workspace/forum", "bug", "bug", "show", "2153d44"],
        text=True,
    )
    # Split by git-bug comment headers (`  <7hex> #<num> <author>`)
    blocks = re.split(r"\n  [0-9a-f]{7} #\d+ ", txt)
    added = []
    for blk in blocks[1:]:
        m_arm = ARM_RE.search(blk[:400])
        if not m_arm:
            continue
        key = f"{m_arm.group(1)}_s{m_arm.group(2)}"
        recs = []
        m_json = JSON_PE_RE.search(blk)
        if m_json:
            try:
                recs = json.loads(m_json.group(1))
            except Exception:
                recs = []
        if not recs:
            by_p = {}
            for pm in PASS_LINE_RE.finditer(blk):
                p_idx = int(pm.group(1))
                by_p[p_idx] = {
                    "pass": p_idx,
                    "step": int(pm.group(2)),
                    "n_steps": 200,
                    "loss_last200": float(pm.group(3)),
                    "args_nll_last200": float(pm.group(4)),
                }
            if by_p:
                recs = [by_p[k] for k in sorted(by_p.keys())]
        if recs and key not in cur:
            cur[key] = recs
            added.append(key)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(cur, f, indent=2)
        f.write("\n")
    print(json.dumps({"n_arms_with_pass_ends": len(cur), "keys": sorted(cur.keys()), "newly_harvested": added}))


if __name__ == "__main__":
    main()
