"""sr-72 data-track screen: paired 15-minute arms of the data reference in one job.

Each arm runs the unchanged data reference trainer (ref_train.py = /opt/start/data_ref/train.py plus an opt-in
`--dead_prune` data option, off by default) as a child of every torchrun rank, one arm after another, with its own
rendezvous port. All arms share the seed, so they share the unseen-repo holdout and the logged held-out <tool_args>
BPB is a paired comparison. Only the LAST arm writes to --out and is dev-scored; it is the plain reference.
No process group lives in this driver; ranks agree through files in a node-local directory.
"""
import argparse
import glob
import os
import re
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WALL = "840"
# (name, extra args); the last arm is the dev-scored one
ARMS = [
    ("prune_soft", ["--dead_prune", "0", "--dp_head", "512", "--dp_tail", "128", "--dp_min", "768"]),
    ("prune_mod", ["--dead_prune", "0", "--dp_head", "256", "--dp_tail", "64", "--dp_min", "384"]),
    ("prune_hard", ["--dead_prune", "0", "--dp_head", "96", "--dp_tail", "32", "--dp_min", "160"]),
    ("prune_mod_think", ["--dead_prune", "0,3", "--dp_head", "256", "--dp_tail", "64", "--dp_min", "384"]),
    ("ref", []),
]
ARM_TIMEOUT_S = 1500.0
KEYS = ("[clock]", "[sr72 prune]", "[swa/ema", "[gap_final", "[done]")


def _wait_all(sync_dir, tag, world, timeout_s):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if len(glob.glob(os.path.join(sync_dir, f"{tag}.r*"))) >= world:
            return True
        time.sleep(2.0)
    return False


def _kill(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        pass
    try:
        proc.wait(timeout=30)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args, rest = ap.parse_known_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    # torchrun --standalone draws a fresh run id per launch; without one, every rank shares the agent as parent
    run_tag = os.environ.get("TORCHELASTIC_RUN_ID") or f"ppid{os.getppid()}"
    sync_dir = os.path.join("/tmp", f"sr72_arms_{re.sub(r'[^A-Za-z0-9_-]', '_', run_tag)}")
    os.makedirs(sync_dir, exist_ok=True)
    t_job0 = time.time()
    summary = []

    for k, (name, extra) in enumerate(ARMS):
        last = k == len(ARMS) - 1
        out_k = args.out if last else os.path.join(sync_dir, f"out_{name}")
        log_k = os.path.join(sync_dir, f"{name}_r{rank}.log")
        cmd = [sys.executable, os.path.join(HERE, "ref_train.py"), "--data", args.data, "--out", out_k,
               "--seed", str(args.seed), "--target_train_wall", WALL] + list(rest) + list(extra)
        env = dict(os.environ)
        env.pop("TORCHELASTIC_USE_AGENT_STORE", None)
        env["MASTER_PORT"] = str(41000 + 37 * k)
        env.setdefault("MASTER_ADDR", "127.0.0.1")
        t0 = time.time()
        rc = None
        with open(log_k, "w") as lf:
            proc = subprocess.Popen(cmd, cwd=os.getcwd(), env=env, stdout=lf, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                if time.time() - t0 > ARM_TIMEOUT_S:
                    _kill(proc)
                    rc = "timeout"
                    break
                if glob.glob(os.path.join(sync_dir, f"fail_{name}.r*")):
                    # another rank's child died: stop waiting on its collectives
                    time.sleep(20.0)
                    if proc.poll() is None:
                        _kill(proc)
                        rc = "peer_fail"
                    else:
                        rc = proc.returncode
                    break
                time.sleep(2.0)
        if rc != 0:
            with open(os.path.join(sync_dir, f"fail_{name}.r{rank}"), "w") as ff:
                ff.write(str(rc))
        open(os.path.join(sync_dir, f"done_{name}.r{rank}"), "w").close()
        _wait_all(sync_dir, f"done_{name}", world, 300.0)
        dt = time.time() - t0
        if rank == 0 and rc != 0:
            # a killed arm cannot clean its re-tokenized corpus; free it for the next arm
            for d in glob.glob("/dev/shm/nanotb_retok_*") + glob.glob("/tmp/nanotb_retok_*"):
                if os.path.getmtime(d) >= t0 - 5.0:
                    subprocess.run(["rm", "-rf", d], check=False)

        if rank == 0:
            lines = []
            try:
                with open(log_k, "r", errors="replace") as f:
                    for ln in f:
                        if ln.startswith(KEYS):
                            lines.append(ln.rstrip()[:420])
            except Exception as exc:
                lines.append(f"(log read failed: {exc!r})")
            print(f"\n===== arm {k} {name} rc={rc} wall={dt:.0f}s", flush=True)
            for ln in lines:
                print(ln, flush=True)
            fails = sorted(glob.glob(os.path.join(sync_dir, f"fail_{name}.r*")),
                           key=lambda fp: open(fp).read() == "peer_fail")
            if fails:
                for fp in fails[:2]:
                    r = fp.rsplit(".r", 1)[1]
                    try:
                        tail = open(os.path.join(sync_dir, f"{name}_r{r}.log"), errors="replace").read()[-1500:]
                    except Exception:
                        tail = ""
                    print(f"--- rank {r} log tail:\n{tail}", flush=True)
            val = re.findall(r"\[gap_final \S*\] raw=\(tr=([\d.]+), val=([\d.]+).*?best\((\S+)\)=\(tr=([\d.]+), val=([\d.]+)",
                             "\n".join(lines))
            steps = re.findall(r"\[done\] ensemble=\d+ total_steps=(\d+)", "\n".join(lines))
            kept = re.findall(r"'kept_frac': ([\d.]+)", "\n".join(lines))
            summary.append((name, rc, dt, steps[-1] if steps else "-", kept[-1] if kept else "1.0",
                            val[-1] if val else None))

    if rank == 0:
        print(f"\n===== sr72 data screen summary (seed {args.seed}, job wall {time.time() - t_job0:.0f}s)", flush=True)
        print("arm | rc | wall_s | steps | kept_frac | val_raw | val_best(winner) | train_raw", flush=True)
        for name, rc, dt, steps, kept, v in summary:
            if v:
                print(f"{name} | {rc} | {dt:.0f} | {steps} | {kept} | {v[1]} | {v[4]}({v[2]}) | {v[0]}", flush=True)
            else:
                print(f"{name} | {rc} | {dt:.0f} | {steps} | {kept} | - | - | -", flush=True)
    last_rc = summary[-1][1] if rank == 0 and summary else 0
    sys.exit(0 if (rank != 0 or last_rc == 0) else 1)


if __name__ == "__main__":
    main()
