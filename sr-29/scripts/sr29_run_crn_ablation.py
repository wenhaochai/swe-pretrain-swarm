"""Part B: Paired-seed (101, 202) one-change-at-a-time unseen-repo /data/train end-to-end CRN ablation
+ N0/N2/N3/N4 2-rank gloo DDP verification for exp14_dataref_groupb15 (0 /data/dev reads)."""
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
import numpy as np

BENCH_DIR = "/tmp/sr29_crn_bench"
TRAIN_SUB = os.path.join(BENCH_DIR, "train")
EXTRA_B1 = os.path.join(TRAIN_SUB, "extra", "b1")
TOK_SUB = os.path.join(BENCH_DIR, "tokenizer")
VAL_JSONL = os.path.join(BENCH_DIR, "val_unseen_train_only.jsonl")

EXP14_DIR = "/workspace/exp14_dataref_groupb15"
assert "dev" not in VAL_JSONL

if os.path.exists(BENCH_DIR):
    shutil.rmtree(BENCH_DIR)
os.makedirs(EXTRA_B1, exist_ok=True)
os.makedirs(TOK_SUB, exist_ok=True)
shutil.copy2("/data/tokenizer/tokenizer.json", os.path.join(TOK_SUB, "tokenizer.json"))

# 1. Build disjoint unseen-repo /data/train + /data/train/extra/b1 benchmark (NO tokens.bin -> exercises N2 too!)
val_repos = set()
train_repos = set()
val_lines = []
train_lines = []

with gzip.open("/data/train/sessions.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        if "<tool_call>" not in line:
            continue
        n_ch = len(line)
        if n_ch < 6000 or n_ch > 36000:
            continue
        obj = json.loads(line)
        txt = obj.get("text", "")
        if txt.count("<tool_call>") < 2:
            continue
        repo = obj.get("repo") or f"unknown_{len(train_lines)}_{len(val_lines)}"
        res = obj.get("resolved")
        if len(val_lines) < 10 and res == 1 and repo not in train_repos and len(txt) <= 24000:
            if repo not in val_repos:
                val_repos.add(repo)
                val_lines.append(line if line.endswith("\n") else line + "\n")
                continue
        if repo in val_repos:
            continue
        if len(train_lines) < 48:
            train_repos.add(repo)
            train_lines.append(line if line.endswith("\n") else line + "\n")
        if len(val_lines) >= 10 and len(train_lines) >= 48:
            break

assert len(val_lines) == 10 and len(train_lines) == 48, (len(val_lines), len(train_lines))
assert len(val_repos & train_repos) == 0, "Repo leak between train and val_unseen!"

with gzip.open(os.path.join(TRAIN_SUB, "sessions.jsonl.gz"), "wt", encoding="utf-8") as f:
    for ln in train_lines:
        f.write(ln)

with open(VAL_JSONL, "w", encoding="utf-8") as f:
    for ln in val_lines:
        f.write(ln)

extra_lines = []
with gzip.open("/data/train/extra/b1/sessions.jsonl.gz", "rt", encoding="utf-8") as f:
    for line in f:
        if "<tool_call>" not in line or len(line) < 6000 or len(line) > 36000:
            continue
        obj = json.loads(line)
        repo = obj.get("repo") or ""
        if repo in val_repos:
            continue
        extra_lines.append(line if line.endswith("\n") else line + "\n")
        if len(extra_lines) >= 24:
            break

with gzip.open(os.path.join(EXTRA_B1, "sessions.jsonl.gz"), "wt", encoding="utf-8") as f:
    for ln in extra_lines:
        f.write(ln)

print(
    f"Built unseen-repo /data/train CRN bench: train={len(train_lines)} ({len(train_repos)} repos), "
    f"extra/b1={len(extra_lines)}, val_unseen={len(val_lines)} ({len(val_repos)} disjoint repos), tokens.bin=ABSENT"
)

# Common base flags (T=512, B=2, max_steps=28 -> 28,672 trained tokens vs ~120,000 primary epoch tokens -> r_pass ~ 0.24 <= 1.05!)
COMMON_ARGS = [
    sys.executable, "-I", os.path.join(EXP14_DIR, "train.py"),
    "--data", BENCH_DIR,
    "--seq_len", "512",
    "--short_window", "128",
    "--sliding_window", "128",
    "--rel_extent", "128",
    "--batch", "2",
    "--max_steps", "28",
    "--layers", "2",
    "--hidden", "128",
    "--mlp_dim", "256",
    "--heads", "4",
    "--kv_heads", "2",
    "--head_dim", "32",
    "--rope_dim", "16",
    "--prog_3stage", "0",
    "--holdout_docs", "4",
    "--gap_probe_docs", "4",
    "--fold_val_temp", "0",
    "--compile", "0",
    "--preflight", "0",
    "--target_vocab", "4096",
    "--tok_fit_docs", "48",
    "--extra_start_frac", "0.20",
    "--extra_p_max", "0.35",
]

ARMS = [
    ("A0_v1_ctrl", [
        "--extra_pass_gate", "0", "--non_skip_extra", "0",
        "--win_scoped_copy", "0", "--ctx_warmup", "128", "--prop_args_win", "-1.0",
        "--tok_fit_tc_frac", "0.10", "--tok_tc_cycle", "0", "--max_sys_macros", "4", "--ema_start", "0.77",
    ]),
    ("A1_plus_C1_extra_gate", [
        "--extra_pass_gate", "1", "--non_skip_extra", "1",
        "--win_scoped_copy", "0", "--ctx_warmup", "128", "--prop_args_win", "-1.0",
        "--tok_fit_tc_frac", "0.10", "--tok_tc_cycle", "0", "--max_sys_macros", "4", "--ema_start", "0.77",
    ]),
    ("A2_plus_C2_win_copy_prop", [
        "--extra_pass_gate", "0", "--non_skip_extra", "0",
        "--win_scoped_copy", "1", "--ctx_warmup", "32", "--prop_args_win", "0.15",
        "--tok_fit_tc_frac", "0.10", "--tok_tc_cycle", "0", "--max_sys_macros", "4", "--ema_start", "0.77",
    ]),
    ("A4_plus_C4_tok_tc_ema", [
        "--extra_pass_gate", "0", "--non_skip_extra", "0",
        "--win_scoped_copy", "0", "--ctx_warmup", "128", "--prop_args_win", "-1.0",
        "--tok_fit_tc_frac", "0.30", "--tok_tc_cycle", "1", "--max_sys_macros", "12", "--ema_start", "0.79",
    ]),
    ("A5_exp14_all", [
        "--extra_pass_gate", "1", "--non_skip_extra", "1",
        "--win_scoped_copy", "1", "--ctx_warmup", "32", "--prop_args_win", "0.15",
        "--tok_fit_tc_frac", "0.30", "--tok_tc_cycle", "1", "--max_sys_macros", "12", "--ema_start", "0.79",
    ]),
]

SEEDS = [101, 202]
results = {name: {} for name, _ in ARMS}

env_run = os.environ.copy()
env_run["OMP_NUM_THREADS"] = "2"

for name, arm_flags in ARMS:
    for seed in SEEDS:
        ckpt_dir = os.path.join(BENCH_DIR, f"ckpt_{name}_s{seed}")
        os.makedirs(ckpt_dir, exist_ok=True)
        t0 = time.perf_counter()
        cmd_tr = COMMON_ARGS + ["--out", ckpt_dir, "--seed", str(seed)] + arm_flags
        proc = subprocess.run(cmd_tr, capture_output=True, text=True, env=env_run)
        if proc.returncode != 0:
            print("STDOUT:\n", proc.stdout[-2000:])
            print("STDERR:\n", proc.stderr[-2000:])
            raise RuntimeError(f"train.py failed on {name} seed={seed}")
        dt_tr = time.perf_counter() - t0

        # Official nanotb.score strictly on unseen-repo /data/train VAL_JSONL (--sessions explicit!)
        cmd_sc = [
            sys.executable, "-m", "nanotb.score",
            "--submission", EXP14_DIR,
            "--ckpt", ckpt_dir,
            "--sessions", VAL_JSONL,
            "--gpus", "0",
            "--stateless",
            "--max-window", "512",
        ]
        sc_proc = subprocess.run(cmd_sc, capture_output=True, text=True, env=env_run)
        if sc_proc.returncode != 0:
            print("SCORE STDOUT:\n", sc_proc.stdout)
            print("SCORE STDERR:\n", sc_proc.stderr)
            raise RuntimeError(f"nanotb.score failed on {name} seed={seed}")
        sc_json = json.loads(sc_proc.stdout.strip().splitlines()[-1])
        bpb_args = float(sc_json["bpb_tool_args"])
        bpb_all = float(sc_json["bpb_all"])
        results[name][seed] = (bpb_args, bpb_all, dt_tr)
        print(
            f"[{name} | seed={seed}] unseen-repo bpb_tool_args={bpb_args:.5f} "
            f"bpb_all={bpb_all:.5f} train_s={dt_tr:.1f}s"
        )
        shutil.rmtree(ckpt_dir, ignore_errors=True)

print("\n=== PAIRED-SEED {101, 202} UNSEEN-REPO /data/train ABLATION SUMMARY ===")
base_m = np.mean([results["A0_v1_ctrl"][s][0] for s in SEEDS])
for name, _ in ARMS:
    s101 = results[name][101][0]
    s202 = results[name][202][0]
    mn = 0.5 * (s101 + s202)
    d101 = s101 - results["A0_v1_ctrl"][101][0]
    d202 = s202 - results["A0_v1_ctrl"][202][0]
    dmn = mn - base_m
    print(
        f"{name:26s} | s101={s101:.5f} ({d101:+.5f}) | s202={s202:.5f} ({d202:+.5f}) | "
        f"mean={mn:.5f} (delta={dmn:+.5f})"
    )

print("\n=== PRE-FLIGHT N0 + N2 + N3 + N4: 2-Rank Loopback gloo DDP + inference_mode() Near+Far Band ===")
ddp_ckpt = os.path.join(BENCH_DIR, "ckpt_ddp2")
os.makedirs(ddp_ckpt, exist_ok=True)
cmd_ddp = [
    sys.executable, "-m", "torch.distributed.run",
    "--standalone", "--nproc_per_node=2",
    os.path.join(EXP14_DIR, "train.py"),
    "--data", BENCH_DIR,
    "--out", ddp_ckpt,
    "--seq_len", "256",
    "--short_window", "64",
    "--sliding_window", "64",
    "--rel_extent", "64",
    "--batch", "2",
    "--max_steps", "6",
    "--layers", "2",
    "--hidden", "128",
    "--mlp_dim", "256",
    "--heads", "4",
    "--kv_heads", "2",
    "--head_dim", "32",
    "--rope_dim", "16",
    "--prog_3stage", "0",
    "--holdout_docs", "4",
    "--gap_probe_docs", "4",
    "--compile", "0",
    "--preflight", "0",
    "--target_vocab", "4096",
    "--tok_fit_docs", "32",
]
ddp_proc = subprocess.run(cmd_ddp, capture_output=True, text=True, env=env_run)
if ddp_proc.returncode != 0:
    print("DDP STDOUT:\n", ddp_proc.stdout[-2500:])
    print("DDP STDERR:\n", ddp_proc.stderr[-2500:])
    raise RuntimeError("2-rank gloo DDP test failed!")
print("2-rank gloo DDP (tokens.bin ABSENT, N2/N3/N4): PASS")

# Test N0: model.load + forward under torch.inference_mode() at T=384 > sliding_window=64 (exercises near + far band!)
sys.path.insert(0, EXP14_DIR)
import torch
import model as M_sub

with torch.inference_mode():
    mdl = M_sub.load(ddp_ckpt, device="cpu")
    x_test = torch.randint(0, 512, (2, 384), dtype=torch.long)
    logits = mdl.forward(x_test)
    assert logits.shape[:2] == (2, 384) and torch.isfinite(logits).all()
print(f"N0 torch.inference_mode() load + near/far forward {tuple(logits.shape)}: PASS")

shutil.rmtree(ddp_ckpt, ignore_errors=True)
print("ALL PART B ABLATIONS & PRE-FLIGHT CHECKS PASSED!")
