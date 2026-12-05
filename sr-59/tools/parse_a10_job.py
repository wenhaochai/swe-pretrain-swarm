#!/usr/bin/env python3
"""Parse `sandboxctl status <job>` JSON output and extract A10 frontier, BAAB 4-arm parity, and judge metrics."""
from __future__ import annotations

import json
import sys


def main() -> None:
    raw = open(sys.argv[1], encoding="utf-8").read() if len(sys.argv) > 1 else sys.stdin.read()
    line = [ln for ln in raw.splitlines() if ln.strip().startswith("{")][-1]
    obj = json.loads(line)
    print(f"kind={obj.get('kind')} job={obj.get('job')} state={obj.get('state')}")
    if obj.get("state") in ("queued", "running"):
        return
    if "failure" in obj:
        print("FAILURE:", json.dumps(obj["failure"], indent=2))
    res = obj.get("returned") or obj.get("output") or obj.get("result") or obj
    keys = (
        "ok", "mode", "dev_bpb_tool_args", "dev_bpb", "train_seconds", "train_wall_seconds",
        "score_seconds", "total_seconds", "wall_seconds", "roundtrip_check", "causal_check",
        "stateless_check", "offsets_check", "over_budget", "killed", "error", "submission_sha256",
    )
    summary = {k: res.get(k) for k in keys if k in res}
    print("JUDGE SUMMARY:", json.dumps(summary, indent=2))

    # Search any embedded log text fields for A10 markers
    text_blobs: list[str] = []
    for k, v in res.items():
        if isinstance(v, str) and ("\n" in v or "[A10" in v or "Traceback" in v or "PLAN " in v):
            text_blobs.append(f"=== {k} ===\n{v}")
        elif isinstance(v, list) and v and all(isinstance(x, str) for x in v):
            text_blobs.append(f"=== {k} ===\n" + "\n".join(v))

    markers = ("[A10-", "PLAN ", '"phase":', "TRAIN_DONE", "SUMMARY")
    for blob in text_blobs:
        lines = blob.splitlines()
        print(lines[0], f"({len(lines) - 1} lines)")
        for ln in lines[1:]:
            if any(m in ln for m in markers):
                print(" ", ln)
        if not res.get("ok", True):
            print("--- TAIL (last 60 lines) ---")
            for ln in lines[-60:]:
                print(" ", ln)


if __name__ == "__main__":
    main()
