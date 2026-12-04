"""sr-72 group D bench job: G1 (Gluon band attention) at head_dim 128, the 1.2B ladder shape (no model is trained).
Every rank runs its own benchmark subprocess on its own GPU; there is no process group, no NCCL and no collective, so
no rank can hang at teardown. Ranks report through files in --out; rank 0 waits for them (bounded) and prints a
compact summary at the end of its log.

ranks 0-2: 1.2B shape (H 16, KV 4, hd 128) at N 65536 / 32768 / one doc: per-op check + times, e2e fwd+bwd
ranks 3-5: 520M / 300M / 130M shapes (hd 64), same; ranks 6-7: fp32 reference checks at every ladder shape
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
L12 = {"HD_H": "16", "HD_KV": "4", "HD_HD": "128"}
L520 = {"HD_H": "16", "HD_KV": "4", "HD_HD": "64"}
L300 = {"HD_H": "12", "HD_KV": "4", "HD_HD": "64"}
L130 = {"HD_H": "8", "HD_KV": "2", "HD_HD": "64"}
JOBS = {
    0: [("hd128_n64k", "bench_hd.py", dict(L12, HD_N="65536"))],
    1: [("hd128_n32k", "bench_hd.py", dict(L12, HD_N="32768"))],
    2: [("hd128_n64k_onedoc", "bench_hd.py", dict(L12, HD_N="65536", HD_DOCS="one"))],
    3: [("m520_n64k", "bench_hd.py", dict(L520, HD_N="65536"))],
    4: [("m300_n64k", "bench_hd.py", dict(L300, HD_N="65536"))],
    5: [("m130_n64k", "bench_hd.py", dict(L130, HD_N="65536"))],
    6: [("fp32_1p2b", "bench_hd.py", dict(L12, HD_MODE="fp32", HD_NREF="2048")),
        ("fp32_130m", "bench_hd.py", dict(L130, HD_MODE="fp32", HD_NREF="2048"))],
    7: [("fp32_520m", "bench_hd.py", dict(L520, HD_MODE="fp32", HD_NREF="2048")),
        ("fp32_300m", "bench_hd.py", dict(L300, HD_MODE="fp32", HD_NREF="2048"))],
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
    """The lines of a job log that go into the summary (the whole summary must fit the 12 KB log tail)."""
    out = []
    for l in lines:
        if l.startswith("[gl]"):
            out.append(l.replace("[gl] ", "  ").replace(" bias_x", " bx")[:330])
        elif l.startswith("[hd]") and '"dev"' not in l and '"done"' not in l:
            out.append(l.replace('"cfg": ', "")[:420])
    return out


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
