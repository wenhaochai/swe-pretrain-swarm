"""sr-72 group D bench job kb3 (no model is trained): data_ref_v2 attention (base) vs sr72_attn_v3 (same math).

Every rank runs its own benchmark subprocesses on its own GPU; there is no process group, no NCCL and no collective,
so no rank can hang at teardown. Ranks report through files in --out; rank 0 waits for them (bounded) and prints a
compact summary (< 12 KB) at the end of its log, rank 0's e2e result last.

rank 0: e2e data_ref_v2 trunk at N_loc = 32768 (1 x 32K, mixed docs): base, base again, v3 knob sets
rank 1: e2e, stage-1 shape (2 x 16K windows)          rank 7: e2e, 1 doc per 32K window
ranks 2-5: op level, one layer (sliding / full x mixed docs / 1 doc)
rank 6: CUDA equality test (v3 vs base vs the fp32 reference, bf16 hd64, sliding and full layers, inference_mode)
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
HYB = "v3:BIAS_MODE='hyb'"
T3264 = "v3:DQ_TILE=(32,64,8,2);DP_MODE=0"
BTILE = "base:BIAS_MODE='tile'"
E2E = ["base", "baseb", "v3", HYB, T3264, BTILE]
OPS = "|".join(["base", BTILE, "v3", HYB, T3264, "v3:BIAS_MODE='hyb';DQ_TILE=(32,64,8,2)", "v3:DQ_TILE=(64,64,8,2)",
                 "v3:MASK_SPLIT=0", "v3:NOBIAS=1"])
JOBS = {
    0: [("e2e_mixed", "bench_ref.py", {"KB_DOCS": "mixed", "KB_CKPT": "none", "KB_VARIANTS": "|".join(E2E)})],
    1: [("e2e_stage1", "bench_ref.py", {"KB_DOCS": "mixed", "KB_CKPT": "none", "KB_SEQ": "16384", "KB_NWIN": "2",
                                         "KB_VARIANTS": "|".join(E2E[:1] + E2E[2:])})],
    2: [("op_sl_mixed", "bench_op.py", {"OP_DOCS": "mixed", "OP_LAYER": "sliding", "OP_CASES": OPS})],
    3: [("op_full_mixed", "bench_op.py", {"OP_DOCS": "mixed", "OP_LAYER": "full", "OP_CASES": OPS})],
    4: [("op_sl_docs1", "bench_op.py", {"OP_DOCS": "1", "OP_LAYER": "sliding", "OP_CASES": OPS})],
    5: [("op_full_docs1", "bench_op.py", {"OP_DOCS": "1", "OP_LAYER": "full", "OP_CASES": OPS})],
    6: [("equiv", "test_v3.py", {})],
    7: [("e2e_docs1", "bench_ref.py", {"KB_DOCS": "1", "KB_CKPT": "none", "KB_VARIANTS": "|".join(E2E[:1] + E2E[2:])})],
}
JOB_TIMEOUT = 2100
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


def _op_line(l):
    try:
        d = json.loads(l[5:])
    except Exception:  # noqa: BLE001
        return l[:300]
    if "case" not in d:
        return "[op] " + json.dumps({k: v for k, v in d.items() if k != "tag"})
    s = f"[op] {d['case']}: f={d.get('fwd')} fb={d.get('fb')} inf={d.get('infer')} prof={_fam(d.get('prof'))}"
    if "err_base" in d:
        s += f" e={d['err_base']}"
    if "err" in d:
        s += f" ERR {d['err'][:120]}"
    return s


def _fam(pr):
    if not isinstance(pr, dict) or "err" in pr:
        return str(pr)[:60]
    return "/".join(f"{k[:2]}{pr[k]}" for k in ("fwd", "dq", "dkv", "fa3", "other") if k in pr)


def _e2e_lines(l):
    """One compact line per variant from the bench_ref summary json."""
    try:
        d = json.loads(l[5:])
    except Exception:  # noqa: BLE001
        return [l[:600]]
    out = [f"[e2e] {d.get('tag')} {d.get('gpu', '')[:20]}"]
    eqs = d.get("equiv", {})
    for v, x in d.items():
        if not isinstance(x, dict) or v == "equiv":
            continue
        e = eqs.get(v, {})
        s = (f"[e2e] {v}: fb={x.get('fb_ms')} min={x.get('fb_min')} x={x.get('speedup')} inf={x.get('infer_ms')} "
             f"ix={x.get('infer_speedup')} pk={x.get('peak_gb')} prof={_fam(x.get('prof_ms'))}")
        if e:
            s += f" eq={e.get('dloss')}/{e.get('grad_med')}/{e.get('infer_h')} w={e.get('grad_worst')}"
            if "err" in e:
                s += f" ERR {e['err'][:100]}"
        if "time_err" in x:
            s += f" TERR {x['time_err'][:100]}"
        out.append(s[:400])
    return out


def pick(lines, name):
    """The lines of a job log that go into the summary."""
    if name.startswith("equiv"):
        keep = [l for l in lines if l.startswith("[test_v3]")]
        bad = [l for l in keep if " BAD " in l]
        good = [l for l in keep if " BAD " not in l]
        return [l[:260] for l in bad[:6]] + [l[:200] for l in good[-3:]]
    if name.startswith("op"):
        return [_op_line(l) for l in lines if l.startswith("[op]")]
    kb = [l for l in lines if l.startswith("[kb]")]
    # the summary line carries the equality numbers too; per-variant lines only for failures
    return [l[:300] for l in kb if '"equiv"' in l and '"err"' in l] + (_e2e_lines(kb[-1]) if kb else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args, _ = ap.parse_known_args()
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
        print("=" * 30 + " sr-72 kb3 summary " + "=" * 30, flush=True)
        for r in (6, 5, 4, 3, 2, 7, 1, 0):   # rank 0 (main e2e) last: the job returns only a 12 KB tail
            if r >= world:
                continue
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
