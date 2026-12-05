#!/usr/bin/env python3
"""Rule 8 epoch-guarded wrapper for /.pumpkin/bin/sandboxctl status."""
import datetime
import json
import os
import subprocess
import sys
import time

STAMP_PATH = "/dev/shm/sr20_last_poll_epoch"
MIN_INTERVAL_S = 315.0  # > 5 minutes (300s) with 15s safety margin


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: poll_job.py <job_id> [out_json_path]", file=sys.stderr)
        return 2
    job_id = sys.argv[1]
    out_json = sys.argv[2] if len(sys.argv) > 2 else f"/dev/shm/sr20_job{job_id}_status.json"

    now = time.time()
    utc_str = datetime.datetime.fromtimestamp(now, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with open("/task_live/ANNOUNCEMENTS.md", "r", encoding="utf-8") as f:
        ann_line1 = f.readline().strip()
    print(f"[{utc_str}] ANNOUNCEMENTS: {ann_line1}")

    alert_path = "/shared/alerts/sr-20.md"
    if os.path.exists(alert_path):
        with open(alert_path, "r", encoding="utf-8") as f:
            print(f"[{utc_str}] ALERT: {f.read().strip()[:400]}")

    if os.path.exists(STAMP_PATH):
        with open(STAMP_PATH, "r", encoding="utf-8") as f:
            last = float(f.read().strip())
        elapsed = now - last
        if elapsed < MIN_INTERVAL_S:
            rem = MIN_INTERVAL_S - elapsed
            print(f"[{utc_str}] REFUSING EARLY POLL: elapsed={elapsed:.1f}s < {MIN_INTERVAL_S:.0f}s (wait {rem:.1f}s more)")
            return 3

    proc = subprocess.run(
        ["/.pumpkin/bin/sandboxctl", "status", str(job_id)],
        capture_output=True,
        text=True,
        check=False,
    )
    poll_done = time.time()
    with open(STAMP_PATH, "w", encoding="utf-8") as f:
        f.write(f"{poll_done:.3f}\n")

    done_utc = datetime.datetime.fromtimestamp(poll_done, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    if proc.returncode != 0:
        print(f"[{done_utc}] sandboxctl rc={proc.returncode} stderr={proc.stderr.strip()}")
        return proc.returncode

    raw = proc.stdout
    with open(out_json, "w", encoding="utf-8") as f:
        f.write(raw)

    data = json.loads(raw)
    state = data.get("state")
    pos = data.get("position")
    err = data.get("error")
    ret = data.get("returned") or {}
    print(
        f"{done_utc} job {data.get('job')} state: {state} position: {pos} error: {err} "
        f"ok: {ret.get('ok')} causal_check: {ret.get('causal_check')} roundtrip_check: {ret.get('roundtrip_check')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
