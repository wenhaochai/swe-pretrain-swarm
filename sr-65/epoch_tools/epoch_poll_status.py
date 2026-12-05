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
        tr = (d.get("train_log_tail") or d.get("log_tail") or d.get("train_stdout") or "").splitlines()
        out["last_train_lines"] = tr[-4:]
    elif st in ("completed", "done"):
        res = d.get("returned") or d.get("result") or {}
        s0 = (res.get("seeds") or {}).get("0") or {}
        sc = res.get("scores") or {}
        out["ok"] = res.get("ok")
        out["steps"] = res.get("steps") or s0.get("steps")
        out["dev_bpb_tool_args"] = res.get("dev_bpb_tool_args") or sc.get("dev_bpb_tool_args") or s0.get("dev_bpb_tool_args")
        out["total_seconds"] = res.get("total_seconds") or s0.get("total_seconds")
        out["error"] = res.get("error")
    elif st in ("failed", "error", "killed", "cancelled"):
        res = d.get("returned") or d.get("result") or {}
        out["error"] = d.get("error") or res.get("error")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
