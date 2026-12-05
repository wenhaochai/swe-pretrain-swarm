"""[KERNEL][A1] (sr-72) pre-clock op bench of the head_dim 64 dq variants (bench_dq64.py), before the process group
exists: every rank runs its own subprocesses on its own GPU, one per variant group, so a CUDA fault (sticky for the
process) only loses its own group. Rank 0 waits (bounded) for the other ranks' done files in --out and returns the
compact [hd] lines, which train.py prints again after TRAIN_DONE (the job returns only the log tail)."""
import glob
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
L520 = {"HD_H": "16", "HD_KV": "4", "HD_HD": "64", "HD_N": "32768"}
L300 = {"HD_H": "12", "HD_KV": "4", "HD_HD": "64", "HD_N": "65536"}
L130 = {"HD_H": "8", "HD_KV": "2", "HD_HD": "64", "HD_N": "65536"}
PLAIN = "a1,lim,async,lim_async"
DSB = "dsb,async_dsb,lim_async_dsb"
JOBS = {
    0: [("m130", dict(L130, HD_MODE="ops", HD_VARIANTS=PLAIN))],
    1: [("m130_dsb", dict(L130, HD_MODE="ops", HD_VARIANTS=DSB))],
    2: [("m300", dict(L300, HD_MODE="ops", HD_VARIANTS=PLAIN))],
    3: [("m300_dsb", dict(L300, HD_MODE="ops", HD_VARIANTS=DSB))],
    4: [("m520", dict(L520, HD_MODE="ops", HD_VARIANTS=PLAIN))],
    5: [("m520_dsb", dict(L520, HD_MODE="ops", HD_VARIANTS=DSB))],
    6: [("fp32_130m", dict(L130, HD_MODE="fp32", HD_NREF="2048", HD_VARIANTS=PLAIN)),
        ("fp32_130m_dsb", dict(L130, HD_MODE="fp32", HD_NREF="2048", HD_VARIANTS=DSB))],
    7: [("m130_abl", dict(L130, HD_MODE="ops", HD_VARIANTS="st,nodp,nodp_async,a1_s256")),
        ("m130_dsb_s256", dict(L130, HD_MODE="ops", HD_VARIANTS="async_dsb_s256"))],
}
JOB_TIMEOUT = 240
WAIT_CAP = 600


def _run(name, env_extra, out, local):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(local), PYTHONUNBUFFERED="1", **env_extra)
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "MASTER_ADDR", "MASTER_PORT",
              "TORCHELASTIC_RUN_ID"):
        env.pop(k, None)
    log = os.path.join(out, f"a1b_r{local}_{name}.log")
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.Popen([sys.executable, os.path.join(HERE, "bench_dq64.py")], cwd=HERE, env=env, stdout=f,
                             stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = p.wait(timeout=JOB_TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            rc = "timeout"
    return {"name": name, "rc": rc, "sec": round(time.time() - t0, 1), "log": log}


def run(out, local, world):
    """this rank's bench jobs; on local rank 0 also the summary lines of all ranks (else [])"""
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    res = []
    for name, env_extra in JOBS.get(local, []):
        try:
            res.append(_run(name, env_extra, out, local))
        except OSError as e:
            res.append({"name": name, "rc": f"driver {type(e).__name__}: {e}"})
    done = os.path.join(out, f"a1b_done_r{local}.json")
    with open(done + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(done + ".tmp", done)
    if local != 0:
        return []
    while time.time() - t0 < WAIT_CAP and len(glob.glob(os.path.join(out, "a1b_done_r*.json"))) < min(world, 8):
        time.sleep(5)
    lines = []
    for r in [r for r in (6, 7, 5, 3, 1, 4, 2, 0) if r < world]:     # the 130M timings last (the log tail)
        p = os.path.join(out, f"a1b_done_r{r}.json")
        if not os.path.exists(p):
            lines.append(f"[a1b] rank{r} not done")
            continue
        for j in json.load(open(p)):
            lines.append(f"[a1b] rank{r} {j['name']} rc={j.get('rc')} sec={j.get('sec')}")
            try:
                log = open(j["log"]).read().splitlines()
            except OSError:
                continue
            lines += [l.replace('"cfg": ', "")[:700] for l in log
                      if l.startswith("[hd]") and '"dev"' not in l and '"done"' not in l]
            if j.get("rc") != 0:
                lines += ["   | " + l[:200] for l in log[-3:]]
    return lines
