#!/usr/bin/env python3
"""Compact status printer for `sandboxctl status <job>` JSON."""
import json
import sys


def main():
    p = sys.argv[1]
    d = json.load(open(p, "r", encoding="utf-8"))
    st = d.get("state")
    job = d.get("job")
    out = {"job": job, "state": st, "remaining": d.get("remaining")}
    if st == "running":
        tr = (d.get("train_stdout") or "").splitlines()
        out["last_train_lines"] = tr[-4:]
    elif st == "done":
        res = d.get("result") or {}
        sc = res.get("scores") or {}
        out["ok"] = res.get("ok")
        out["steps"] = res.get("steps")
        out["dev_bpb_tool_args"] = sc.get("dev_bpb_tool_args")
        out["total_seconds"] = res.get("total_seconds")
        out["error"] = res.get("error")
    elif st in ("failed", "error", "killed", "cancelled"):
        out["error"] = d.get("error") or (d.get("result") or {}).get("error")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
