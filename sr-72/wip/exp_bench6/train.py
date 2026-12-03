"""sr-72 group D bench job 2 (no model is trained). Every rank runs its own benchmark subprocesses on its own GPU;
there is no process group, no NCCL and no collective, so no rank can hang at teardown. Ranks report through files
in --out; rank 0 waits for them (bounded) and prints a compact summary (< 12 KB) at the end of its log.

rank 0: near+DCT op-level CUDA checks (test_fourier vs fp32 reference, self_check vs the exact bf16 kernel)
ranks 1-2: e2e equivalence of near+DCT against sr-69's kernel on the projected profile (baseproj)
ranks 3-7: torch.profiler CUDA time per kernel family on sr-69's exp08 model for fourier / fa3 / base / hybsplit
"""
import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = {
    0: [("equiv_fourier", "test_fourier.py", {}),
        ("selfcheck", "check_self.py", {})],
    1: [("e2e_proj_mixed", "bench_e2e2.py", {"E2E_DOCS": "mixed", "E2E_VARIANTS": "baseproj,fourier,base",
                                             "E2E_ROUNDS": "1"})],
    2: [("e2e_proj_docs1_nockpt", "bench_e2e2.py", {"E2E_DOCS": "1", "E2E_CKPT": "none",
                                                    "E2E_VARIANTS": "baseproj,fourier", "E2E_ROUNDS": "1"})],
    3: [("prof_fourier", "bench_prof.py", {"PROF_VARIANT": "fourier", "E2E_DOCS": "mixed"})],
    4: [("prof_fa3", "bench_prof.py", {"PROF_VARIANT": "fa3", "E2E_DOCS": "mixed"})],
    5: [("prof_base", "bench_prof.py", {"PROF_VARIANT": "base", "E2E_DOCS": "mixed"})],
    6: [("prof_hybsplit", "bench_prof.py", {"PROF_VARIANT": "hybsplit", "E2E_DOCS": "mixed"})],
    7: [("prof_fourier_nockpt", "bench_prof.py", {"PROF_VARIANT": "fourier", "E2E_DOCS": "mixed",
                                                  "E2E_CKPT": "none"})],
}
JOB_TIMEOUT = 1500
WAIT_CAP = 2700


def run_job(name, script, env_extra, out, rank):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED="1", **env_extra)
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RUN_ID"):
        env.pop(k, None)
    log = os.path.join(out, f"r{rank}_{name}.log")
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.Popen([sys.executable, os.path.join(HERE, script)], cwd=HERE, env=env, stdout=f,
                             stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = p.wait(timeout=JOB_TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            rc = "timeout"
    return {"name": name, "rc": rc, "sec": round(time.time() - t0, 1), "log": log}


def pick(lines, name):
    """The lines of a job log that go into the summary."""
    if name.startswith(("equiv", "selfcheck")):
        keep = [l for l in lines if "worst_rel_err" in l or l.startswith(("PASS", "FAIL"))]
        return [l[:400] for l in keep]
    if name.startswith("prof"):
        return [l[:1200] for l in lines if l.startswith("[prof]")]
    e2e = [l for l in lines if l.startswith("[e2e2]")]
    return [l[:400] for l in e2e if '"equiv"' in l] + e2e[-1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    res = []
    for name, script, env_extra in JOBS.get(rank, []):
        try:
            res.append(run_job(name, script, env_extra, args.out, rank))
        except Exception as e:  # noqa: BLE001
            res.append({"name": name, "rc": f"driver {type(e).__name__}: {e}"})
        print(f"[rank{rank}] {json.dumps(res[-1])}", flush=True)
    with open(os.path.join(args.out, f"done_r{rank}.json.tmp"), "w") as f:
        json.dump(res, f)
    os.replace(os.path.join(args.out, f"done_r{rank}.json.tmp"), os.path.join(args.out, f"done_r{rank}.json"))
    if rank != 0:
        return
    try:
        while time.time() - t_start < WAIT_CAP:
            if len(glob.glob(os.path.join(args.out, "done_r*.json"))) >= world:
                break
            time.sleep(10)
        print("=" * 30 + " sr-72 bench summary " + "=" * 30, flush=True)
        for r in reversed(range(world)):   # rank 0 (op-level checks) last: the job returns only a 12 KB tail
            p = os.path.join(args.out, f"done_r{r}.json")
            if not os.path.exists(p):
                print(f"[sum] rank{r} not done", flush=True)
                continue
            for j in json.load(open(p)):
                print(f"[sum] rank{r} {j['name']} rc={j.get('rc')} sec={j.get('sec')}", flush=True)
                try:
                    lines = open(j["log"]).read().splitlines()
                except Exception:  # noqa: BLE001
                    continue
                for l in pick(lines, j["name"]):
                    print(l, flush=True)
                if j.get("rc") != 0:
                    for l in lines[-6:]:
                        print("   | " + l[:300], flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[sum] summary error {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
