"""sr-69/exp04 multi-arm proxy job (group A): Inkling 2 Mini vs Qwen3 trunks under heavy repetition.

8 single-GPU trainings of the owner's /opt/start/arch trainers (arch/ink = inkling_2_mini, arch/qwen = qwen3; 154M,
Marin tokenizer, MuonH), one arm per GPU, on repo-disjoint subsets of /data/train (proxy_prep: s32 ~1/32 of the repos,
s8, s4; nested). Every arm trains for the same clocked time TRAIN_S (no step barrier, so all 8 GPUs stay busy; owner
22:40 UTC), so the faster trunk sees more steps/epochs; the table reports steps and epochs per arm. Each arm is scored
with nanotb.score (32K windows, tool-argument BPB) on 128 resolved sessions from repos in no subset (held-out) and 64
resolved sessions of s32 (seen by every arm).

Arm 0's model is copied to --out so the judge scores something; its dev number is not the point of this job.
Sized for the 1-hour setup (owner 20:00 UTC): ~3 min prep + compile + TRAIN_S + held-out eval + dev score <= 3600 s.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

TRAIN_S = 2600.0      # clocked train seconds per arm (NANOTB_TRAIN_SECONDS of the arm; also the step calibration budget)
CAL_STEPS = 0         # timed lr-0 warm-up steps per arm; 0 = no step agreement (equal time per arm)
ARMS = [              # (name, code dir, subset, config override, seed)
    ("a0_ink_s32", "ink", "s32", {}, 0),
    ("a1_qwen_s32", "qwen", "s32", {}, 0),
    ("a2_ink_s8", "ink", "s8", {}, 0),
    ("a3_qwen_s8", "qwen", "s8", {}, 0),
    ("a4_ink_s4", "ink", "s4", {}, 0),
    ("a5_qwen_s4", "qwen", "s4", {}, 0),
    ("a6_ink1pass_s32", "ink", "s32", {"loop_num_passes": 1}, 0),
    ("a7_ink_s32_seed1", "ink", "s32", {}, 1),
]
COMMON = ["--batch", "2", "--steps", "1000000", "--time_schedule", "1", "--eval_split", "none", "--log_every", "200"]

EVAL_CODE = r"""
import json, sys, torch
sys.path.insert(0, sys.argv[1])
from nanotb.score import worker, aggregate
dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
lim = int(sys.argv[6]) if len(sys.argv) > 6 else None
r = worker(sys.argv[2], sys.argv[3], sys.argv[4], 0, 1, None, limit=lim, device=dev, causal=False, max_window=32768)
a = aggregate([r], 1, r["seconds"])
json.dump({k: a[k] for k in ("bpb_tool_args", "bpb_tool_call", "bpb", "bpb_reply", "bytes_tool_args", "sessions",
                              "tokens", "roundtrip_check", "seconds")}, open(sys.argv[5], "w"))
"""

DIST_KEYS = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK",
             "ROLE_WORLD_SIZE", "ROLE_NAME", "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RUN_ID",
             "TORCHELASTIC_RESTART_COUNT", "TORCHELASTIC_MAX_RESTARTS", "TORCHELASTIC_USE_AGENT_STORE",
             "TORCHELASTIC_ERROR_FILE", "TORCH_NCCL_ASYNC_ERROR_HANDLING")


def arm_env(gpu, name, cfg, cal_dir, n_arms):
    env = {k: v for k, v in os.environ.items() if k not in DIST_KEYS}
    env.update({"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "1",
                "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(29650 + gpu)})
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    jit = os.path.join("/tmp", f"sr69px4_jit_{os.getuid()}_{gpu}")
    env["TRITON_CACHE_DIR"] = os.path.join(jit, "triton")
    env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(jit, "inductor")
    env["OMP_NUM_THREADS"] = "8"
    env["NANOTB_ROOT"] = HERE
    env["NANOTB_TRAIN_SECONDS"] = str(TRAIN_S)
    env["NANOTB_CKPT_SECONDS"] = "0"
    env["SR69_SUBSET"] = "1"
    env["SR69_CFG"] = json.dumps(cfg)
    env["SR69_CAL_DIR"] = cal_dir
    env["SR69_CAL_ARMS"] = str(n_arms)
    env["SR69_CAL_STEPS"] = str(CAL_STEPS)
    env["SR69_ARM"] = name
    return env


def wait_for(path, timeout):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > timeout:
            return False
        time.sleep(2.0)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    n_arms = min(world, len(ARMS))
    t0 = time.time()
    px = os.path.join(args.out, "px")
    prep_json = os.path.join(px, "prep.json")
    if rank == 0:
        os.makedirs(px, exist_ok=True)
        sys.path.insert(0, HERE)
        import proxy_prep
        info = proxy_prep.prepare(args.data, px, subsets=(32, 8, 4), n_heldout=128, n_seen=64)
        info["prep_s"] = round(time.time() - t0, 1)
        with open(prep_json + ".tmp", "w") as f:
            json.dump(info, f)
        os.replace(prep_json + ".tmp", prep_json)
        print(f"[px] prep {json.dumps(info)}", flush=True)
    if not wait_for(prep_json, 1800):
        raise RuntimeError("prep timed out")
    info = json.load(open(prep_json))

    if rank < n_arms:
        name, code, sub, cfg, seed_off = ARMS[rank]
        code_dir = os.path.join(HERE, "arch", code)
        arm_dir = os.path.join(args.out, "arms", name)
        os.makedirs(arm_dir, exist_ok=True)
        cmd = [sys.executable, os.path.join(code_dir, "train.py"), "--data", info[sub]["dir"], "--out", arm_dir,
               "--seed", str(args.seed + seed_off)] + COMMON
        env = arm_env(rank, name, cfg, os.path.join(px, "cal"), n_arms)
        t_a = time.time()
        with open(os.path.join(arm_dir, "arm.log"), "w") as lg:
            lg.write(" ".join(cmd) + "\n" + json.dumps(cfg) + "\n")
            lg.flush()
            rc = subprocess.call(cmd, cwd=code_dir, env=env, stdout=lg, stderr=subprocess.STDOUT)
        res = {"arm": name, "code": code, "subset": sub, "cfg": cfg, "rc": rc, "train_wall": round(time.time() - t_a, 1)}
        if rc == 0:
            for ev_name in ("heldout", "seen"):
                ev = os.path.join(arm_dir, f"{ev_name}.json")
                t_e = time.time()
                with open(os.path.join(arm_dir, f"eval_{ev_name}.log"), "w") as lg:
                    lim = [os.environ["SR69_PX_EVAL_LIMIT"]] if os.environ.get("SR69_PX_EVAL_LIMIT") else []   # local smoke
                    erc = subprocess.call([sys.executable, "-c", EVAL_CODE, HERE, code_dir, arm_dir, info[ev_name]["path"],
                                           ev] + lim, cwd=HERE, env=env, stdout=lg, stderr=subprocess.STDOUT)
                res[f"{ev_name}_rc"] = erc
                res[f"{ev_name}_wall"] = round(time.time() - t_e, 1)
                if erc == 0:
                    res[ev_name] = json.load(open(ev))
        try:
            res["summary"] = json.load(open(os.path.join(arm_dir, "summary.json")))
        except Exception as e:
            res["summary_error"] = repr(e)
        with open(os.path.join(args.out, "arms", f"{name}.result.json"), "w") as f:
            json.dump(res, f)
        with open(os.path.join(args.out, "arms", f"{name}.done"), "w") as f:
            f.write("1")

    if rank == 0:
        for name, *_ in ARMS[:n_arms]:
            wait_for(os.path.join(args.out, "arms", f"{name}.done"), 3 * 3600)
        rows = []
        for name, *_ in ARMS[:n_arms]:
            try:
                rows.append(json.load(open(os.path.join(args.out, "arms", f"{name}.result.json"))))
            except Exception as e:
                rows.append({"arm": name, "error": repr(e)})
        cal = {}
        for p in glob.glob(os.path.join(px, "cal", "*.json")):
            c = json.load(open(p))
            cal[c["arm"]] = c["step_s"]
        with open(os.path.join(args.out, "px_results.json"), "w") as f:
            json.dump({"prep": info, "cal_step_s": cal, "arms": rows}, f, indent=1)
        print(f"[px] cal step_s {json.dumps(cal)}", flush=True)
        print("[px] ===== per-arm detail =====", flush=True)
        for r in rows:
            print("[px] " + json.dumps(r), flush=True)
            if r.get("rc", 0) != 0 or r.get("heldout_rc", 0) != 0:
                for lgn in ("arm.log", "eval_heldout.log"):
                    p = os.path.join(args.out, "arms", r["arm"], lgn)
                    if os.path.exists(p):
                        print(f"[px] {r['arm']} {lgn} tail:\n{open(p).read()[-3000:]}", flush=True)
        print("[px] ===== tool-args BPB: held-out repos (128 resolved) / seen s32 sessions (64 resolved) =====", flush=True)
        for r in rows:
            h, s, sm = r.get("heldout", {}), r.get("seen", {}), r.get("summary", {})
            ha, sa = h.get("bpb_tool_args", float("nan")), s.get("bpb_tool_args", float("nan"))
            ep = (sm.get("steps") or 0) * 2 * 32768 / info.get(r.get("subset"), {}).get("marin_tokens", float("nan"))
            print(f"[px] {r['arm']:<18} {r.get('subset', '?'):<4} heldout={ha:.5f} seen={sa:.5f} gap={ha - sa:.5f} "
                  f"heldout_bpb={h.get('bpb', float('nan')):.5f} steps={sm.get('steps')} epochs={ep:.2f} "
                  f"train_s={sm.get('train_seconds', float('nan')):.0f} wall={r.get('train_wall')} rc={r.get('rc')}",
                  flush=True)
        src = os.path.join(args.out, "arms", ARMS[0][0])
        for p in glob.glob(os.path.join(src, "*")):
            b = os.path.basename(p)
            if os.path.isfile(p) and b not in ("clock.jsonl", "arm.log", "eval_heldout.log", "eval_seen.log",
                                               "heldout.json", "seen.json", "train_log.jsonl", "train_curve.jsonl"):
                shutil.copy2(p, os.path.join(args.out, b))
        for p in glob.glob(os.path.join(args.out, "arms", "*", "train_log.jsonl")):   # keep the curves, small
            shutil.copy2(p, os.path.join(args.out, f"curve_{os.path.basename(os.path.dirname(p))}.jsonl"))
        shutil.rmtree(px, ignore_errors=True)
        print(f"[px] done wall={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
