"""Run all 4 standalone Area A3 v3.1 `step 41,980` (`70%`) host code-review & multi-area composability verifiers."""
from __future__ import annotations

import os
import subprocess
import sys
import time

SR20_DIR = "/dev/shm/sr20_forum_git/sr-20"
SUITES = [
    ("SM90a AST/PTX/cubin/SASS zero-atomic & zero-spill", f"{SR20_DIR}/verify_sm90a_ptx_zero_atomic_zero_spill.py"),
    ("Host-minimal 393-line Part C + preflight 10/10 + sr-46 compat", f"{SR20_DIR}/verify_host_minimal_partc.py"),
    ("A10 Wave-4 (sac_plus & sac_plus_keepres) + ShardedInklingMuonH", f"{SR20_DIR}/verify_a3_with_a10_w4.py"),
    ("9-area M.compile_blocks(aot_eager) megastack + 5-branch merge", f"{SR20_DIR}/verify_step41980_7area_megastack.py"),
]


def main() -> None:
    env = dict(os.environ)
    env["TMPDIR"] = "/dev/shm"
    t0 = time.monotonic()
    for label, path in SUITES:
        ts = time.monotonic()
        r = subprocess.run([sys.executable, "-I", path], env=env, capture_output=True, text=True, check=False)
        dt = time.monotonic() - ts
        if r.returncode != 0:
            print(f"FAIL [{dt:.1f}s] {label}\n{r.stdout}\n{r.stderr}", file=sys.stderr)
            raise SystemExit(r.returncode)
        last = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()][-1]
        print(f"PASS [{dt:5.1f}s] {label} -> {last}", flush=True)
    print(f"ALL_4_STEP41980_AUDITS_PASS total={time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
