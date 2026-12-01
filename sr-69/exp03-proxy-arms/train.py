"""sr-69/exp03 multi-arm proxy job: 8 single-GPU trainings of the sr-37/exp03 trainer (`inner_train.py`, unchanged) on
repo-disjoint subsets of /data/train, one arm per GPU, each scored on the same held-out train sessions from repos in no
subset (nanotb.score.worker, 32K windows, tool-argument BPB). The question is the data-constrained regime of the 6 h
runs (~10+ passes over 2B tokens): at matched wall time on 1/8 of the repos, what does a bigger model, an ensemble,
stronger regularization, more context-token loss or twice the unique data buy?

Arm 0's model is copied to --out so the judge scores something; its dev number is not the point of this job.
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

TRAIN_WALL = 3900.0   # inner --target_train_wall (includes tokenizer fit / retokenization, ~4 min)
BASE = ["--layers", "10", "--hidden", "512", "--mlp_dim", "1536", "--heads", "8", "--kv_heads", "8",
        "--window_schedule", "1024,2048,4096,8192,-1,1024,2048,4096,8192,-1", "--batch", "2"]
MID = ["--layers", "12", "--hidden", "768", "--mlp_dim", "2048", "--heads", "12", "--kv_heads", "12",
       "--window_schedule", "1024,2048,4096,8192,2048,-1,1024,2048,4096,8192,2048,-1", "--batch", "2"]
BIG = ["--layers", "16", "--hidden", "1024", "--mlp_dim", "2560", "--heads", "16", "--kv_heads", "16", "--batch", "1"]
ARMS = [
    ("a0_base34M", "s8", BASE, TRAIN_WALL),
    ("a1_base_reg0.10", "s8", BASE + ["--emb_drop", "0.10", "--head_drop", "0.10", "--emb_wd", "0.10"], TRAIN_WALL),
    ("a2_mid85M", "s8", MID, TRAIN_WALL),
    ("a3_big193M", "s8", BIG, TRAIN_WALL),
    ("a4_base_ctxloss", "s8", BASE + ["--w_tool", "0.33", "--w_think", "0.50", "--w_user", "0.50", "--w_reply", "0.50"],
     TRAIN_WALL),
    ("a5_ens2x_base", "s8", BASE + ["--ensemble", "2", "--m1_layers", "10", "--m1_hidden", "512", "--m1_mlp_dim", "1536",
                                    "--m1_window_schedule", "1024,4096,-1,2048,8192,-1,1024,4096,2048,-1",
                                    "--m1_frac", "0.50"], TRAIN_WALL),
    ("a6_base_2xdata", "s4", BASE, TRAIN_WALL),
    ("a7_base_halftime", "s8", BASE, 0.5 * TRAIN_WALL + 120.0),
]
COMMON = ["--ensemble", "1", "--use_pointer", "0", "--use_copy_mixer", "0", "--hybrid_dyn_eval", "0", "--dyn_eval", "0",
          "--post_reserve_s", "60", "--retok_max_s", "900"]

EVAL_CODE = r"""
import json, sys, torch
sys.path.insert(0, sys.argv[1])
from nanotb.score import worker, aggregate
dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
lim = int(sys.argv[5]) if len(sys.argv) > 5 else None
r = worker(sys.argv[1], sys.argv[2], sys.argv[3], 0, 1, None, limit=lim, device=dev, causal=False, max_window=32768)
a = aggregate([r], 1, r["seconds"])
json.dump({k: a[k] for k in ("bpb_tool_args", "bpb_tool_call", "bpb", "bpb_reply", "bytes_tool_args", "sessions",
                              "tokens", "roundtrip_check", "seconds")}, open(sys.argv[4], "w"))
"""

DIST_KEYS = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK",
             "ROLE_WORLD_SIZE", "ROLE_NAME", "MASTER_ADDR", "MASTER_PORT", "TORCHELASTIC_RUN_ID",
             "TORCHELASTIC_RESTART_COUNT", "TORCHELASTIC_MAX_RESTARTS", "TORCHELASTIC_USE_AGENT_STORE",
             "TORCHELASTIC_ERROR_FILE", "TORCH_NCCL_ASYNC_ERROR_HANDLING")


def arm_env(gpu, arm_dir):
    env = {k: v for k, v in os.environ.items() if k not in DIST_KEYS}
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    jit = os.path.join("/tmp", f"sr69px_jit_{os.getuid()}_{gpu}")
    env["TRITON_CACHE_DIR"] = os.path.join(jit, "triton")
    env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(jit, "inductor")
    env["TORCH_EXTENSIONS_DIR"] = os.path.join(jit, "torch_ext")
    env["OMP_NUM_THREADS"] = "8"
    return env


def wait_for(path, timeout):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > timeout:
            return False
        time.sleep(2.0)
    return True


def summarize(arm_dir):
    s = {}
    try:
        cfg = json.load(open(os.path.join(arm_dir, "config.json")))
        ts = cfg.get("train_summary", {})
        s["wall_s"] = ts.get("wall_s")
        s["members"] = ts.get("members")
        s["ensemble_cal"] = ts.get("ensemble_cal")
        s["params_cfg"] = {k: cfg["model"].get(k) for k in ("layers", "hidden", "mlp_dim", "vocab_size", "seq_len")
                           if k in cfg.get("model", {})}
    except Exception as e:
        s["config_error"] = repr(e)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    t0 = time.time()
    px = os.path.join(args.out, "px")
    prep_json = os.path.join(px, "prep.json")
    if rank == 0:
        os.makedirs(px, exist_ok=True)
        sys.path.insert(0, HERE)
        import proxy_prep
        info = proxy_prep.prepare(args.data, px, subsets=(8, 4), n_heldout=128)
        info["prep_s"] = round(time.time() - t0, 1)
        with open(prep_json + ".tmp", "w") as f:
            json.dump(info, f)
        os.replace(prep_json + ".tmp", prep_json)
        print(f"[px] prep {json.dumps(info)}", flush=True)
    if not wait_for(prep_json, 1800):
        raise RuntimeError("prep timed out")
    info = json.load(open(prep_json))

    results = {}
    if rank < len(ARMS):
        name, sub, extra, wall = ARMS[rank]
        arm_dir = os.path.join(args.out, "arms", name)
        os.makedirs(arm_dir, exist_ok=True)
        cmd = [sys.executable, os.path.join(HERE, "inner_train.py"), "--data", info[sub]["dir"], "--out", arm_dir,
               "--seed", str(args.seed), "--target_train_wall", str(wall)] + COMMON + extra
        env = arm_env(rank, arm_dir)
        eval_extra = []
        if os.environ.get("SR69_PX_SMOKE"):   # local CPU check of the wrapper: tiny models, a few steps
            cmd += ["--layers", "2", "--hidden", "128", "--mlp_dim", "256", "--heads", "2", "--kv_heads", "2",
                    "--window_schedule", "256,-1", "--m1_layers", "2", "--m1_hidden", "128", "--m1_mlp_dim", "256",
                    "--m1_window_schedule", "512,-1", "--seq_len", "2048", "--max_steps", "6", "--compile", "0",
                    "--tok_fit_docs", "200", "--target_vocab", "4096", "--holdout_docs", "24"]
            eval_extra = ["1"]
        t_a = time.time()
        with open(os.path.join(arm_dir, "arm.log"), "w") as lg:
            lg.write(" ".join(cmd) + "\n")
            lg.flush()
            rc = subprocess.call(cmd, cwd=HERE, env=env, stdout=lg, stderr=subprocess.STDOUT)
        res = {"arm": name, "subset": sub, "rc": rc, "train_wall": round(time.time() - t_a, 1)}
        if rc == 0:
            ev = os.path.join(arm_dir, "heldout.json")
            t_e = time.time()
            with open(os.path.join(arm_dir, "eval.log"), "w") as lg:
                erc = subprocess.call([sys.executable, "-c", EVAL_CODE, HERE, arm_dir, info["heldout"]["path"], ev] + eval_extra,
                                      cwd=HERE, env=env, stdout=lg, stderr=subprocess.STDOUT)
            res["eval_rc"] = erc
            res["eval_wall"] = round(time.time() - t_e, 1)
            if erc == 0:
                res["heldout"] = json.load(open(ev))
        res.update(summarize(arm_dir))
        with open(os.path.join(args.out, "arms", f"{name}.result.json"), "w") as f:
            json.dump(res, f)
        with open(os.path.join(args.out, "arms", f"{name}.done"), "w") as f:
            f.write("1")

    if rank == 0:
        for name, *_ in ARMS[:world]:
            wait_for(os.path.join(args.out, "arms", f"{name}.done"), 3 * 3600)
        rows = []
        for name, *_ in ARMS[:world]:
            try:
                rows.append(json.load(open(os.path.join(args.out, "arms", f"{name}.result.json"))))
            except Exception as e:
                rows.append({"arm": name, "error": repr(e)})
        with open(os.path.join(args.out, "px_results.json"), "w") as f:
            json.dump({"prep": info, "arms": rows}, f, indent=1)
        print("[px] ===== per-arm detail =====", flush=True)
        for r in rows:
            print("[px] " + json.dumps(r), flush=True)
            if r.get("rc", 0) != 0:
                tail = open(os.path.join(args.out, "arms", r["arm"], "arm.log")).read()[-3000:]
                print(f"[px] {r['arm']} log tail:\n{tail}", flush=True)
        print("[px] ===== held-out train-repo tool-args BPB (128 resolved sessions, 32K windows) =====", flush=True)
        for r in rows:
            h = r.get("heldout", {})
            mem = r.get("members") or []
            toks = sum((m or {}).get("total_tokens", 0) for m in mem)
            print(f"[px] {r['arm']:<20} {r.get('subset','?')} args={h.get('bpb_tool_args', float('nan')):.5f} "
                  f"tc={h.get('bpb_tool_call', float('nan')):.5f} bpb={h.get('bpb', float('nan')):.5f} "
                  f"toks={toks/1e9:.3f}B wall={r.get('train_wall')} rc={r.get('rc')}", flush=True)
        src = os.path.join(args.out, "arms", ARMS[0][0])
        for p in glob.glob(os.path.join(src, "*")):
            b = os.path.basename(p)
            if os.path.isfile(p) and b not in ("clock.jsonl", "arm.log", "eval.log", "heldout.json"):
                shutil.copy2(p, os.path.join(args.out, b))
        shutil.rmtree(px, ignore_errors=True)
        print(f"[px] done wall={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
