"""sr-72 group D bench job (no model is trained). Every rank runs its own benchmark subprocesses on its own GPU;
there is no process group, no NCCL and no collective, so no rank can hang at teardown. Ranks report through files
in --out; rank 0 waits for them (bounded) and prints a compact summary at the end of its log. Every rank exits 0.

rank 0: CUDA equivalence (test_equiv tile / hyb / hyb+SPLIT_FAR, test_fourier), then bench_attn BENCH_PART=fourier
rank 1: bench_attn BENCH_PART=split_hyb
ranks 2-7: bench_e2e2 (sr-69's 1-pass D=1024 Inkling, nanotb/364 model) with different layouts / variants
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
E2E_ALL = "base,tile,hyb,hybsplit,fourier,fa3"
JOBS = {
    0: [("equiv_tile", "test_equiv.py", {}),
        ("equiv_hyb", "test_equiv.py", {"EQUIV_BIAS": "hyb"}),
        ("equiv_hybsplit", "test_equiv.py", {"EQUIV_BIAS": "hyb", "EQUIV_SPLIT": "1"}),
        ("equiv_fourier", "test_fourier.py", {}),
        ("bench_fourier", "bench_attn.py", {"BENCH_PART": "fourier", "BENCH_CAP": "500"})],
    1: [("bench_split_hyb", "bench_attn.py", {"BENCH_PART": "split_hyb", "BENCH_CAP": "700"})],
    2: [("e2e_docs4", "bench_e2e2.py", {"E2E_DOCS": "4", "E2E_VARIANTS": E2E_ALL})],
    3: [("e2e_mixed", "bench_e2e2.py", {"E2E_DOCS": "mixed", "E2E_VARIANTS": E2E_ALL})],
    4: [("e2e_docs1", "bench_e2e2.py", {"E2E_DOCS": "1", "E2E_VARIANTS": E2E_ALL})],
    5: [("e2e_docs4_nockpt", "bench_e2e2.py", {"E2E_DOCS": "4", "E2E_CKPT": "none",
                                               "E2E_VARIANTS": "base,hyb,hybsplit,fourier,fa3"})],
    6: [("e2e_fourier_knobs", "bench_e2e2.py", {"E2E_DOCS": "mixed", "E2E_VARIANTS":
                                                "base,fourier:64:32,fourier:128:32,fourier:64:16,fourier:32:32"})],
    7: [("e2e_docs4_rev", "bench_e2e2.py", {"E2E_DOCS": "4", "E2E_VARIANTS": ",".join(reversed(E2E_ALL.split(",")))})],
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
    if name.startswith("equiv"):
        keep = [l for l in lines if "worst_rel_err" in l or l.startswith(("PASS", "FAIL"))]
        return [l[:400] for l in keep]
    if name.startswith("bench"):
        return [l[:700] for l in lines if l.startswith("[bench]")]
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
        for r in range(world):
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
