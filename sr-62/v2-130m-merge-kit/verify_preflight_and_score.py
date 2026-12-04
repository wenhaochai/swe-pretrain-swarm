#!/usr/bin/env python3
"""10/10 CPU Preflight + Scorer Check Verifier for [V2][130m] Submissions (sr-62).

Wraps `/opt/start/tools/preflight.py` in memory, ensuring `TMPDIR=/tmp`, `PYTHONPATH=/task`,
CPU-safe `--train-args "--seq_len 1024 --layers 2 --batch 2 --micro 1"` (unless overridden), and
removing `dump="tool_args"` so `/task/nanotb/score.py` executes `roundtrip_check`, `offsets_check`,
`causal_check`, and `stateless_check` to `10/10 PASS`.
"""
import os
import sys
import tempfile

os.environ["TMPDIR"] = "/tmp"
tempfile.tempdir = "/tmp"
cur_pp = os.environ.get("PYTHONPATH", "")
if "/task" not in cur_pp.split(":"):
    os.environ["PYTHONPATH"] = f"/task:{cur_pp}" if cur_pp else "/task"

if "--train-args" not in sys.argv and "--no-train" not in sys.argv:
    sys.argv.extend(["--train-args", "--seq_len 1024 --layers 2 --batch 2 --micro 1"])

sys.path.insert(0, "/opt/start/tools")
import preflight as PF  # noqa: E402

PF.SCORE_PY = PF.SCORE_PY.replace(', dump="tool_args"', "")

if __name__ == "__main__":
    PF.main()
