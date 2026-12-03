"""End-to-end 8-rank Gloo DDP teardown + DSIR-DomainMatch v5 + isolated Judge scorer verifier
for `/workspace/exp12_dsir_domain_match/recipe/` (zero `/data/dev` reads).

Verifies:
  1. Synthetic train corpus (`sessions.jsonl.gz` + `tokens.bin` + `offsets.npy` + `extra/` subsets
     with multi-language docs & 3x r1 survival disparity) trains end-to-end on N DDP ranks
     (`default=8`, matching the 2026-12-02 23:25 UTC teardown rule).
  2. Exercises AsyncMetadataScanner (4-col langs), write_primary_domain_profile, extra_worker v5
     (`--domain_match 1`), poll_extra_shards_ddp, Power-EMA, static OOS 1/tau* folding, and clean
     `dist.destroy_process_group()` exit (`rc == 0`).
  3. Isolated `importlib.util.spec_from_file_location('x_scorer', 'model.py')` (`20:55 UTC` rule)
     verifying `M.load`, `encode/decode` exact roundtrip, `offsets`, `causal_check == 0.0`,
     and `stateless_check == 0.0`.
"""
import argparse
import gzip
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch


def _make_session_text(repo: str, lang: str, ext: str, idx: int, extra_obs: bool = False) -> str:
    ws = "/testbed" if extra_obs else "/workspace"
    hdr = "OBSERVATION:\n" if extra_obs else ""
    tool_sh = "bash" if extra_obs else "execute_bash"
    tc1 = json.dumps({"name": tool_sh, "arguments": {"command": f"cat {ws}/src/mod_{idx % 5}.{ext}"}})
    tc2 = json.dumps({
        "name": "str_replace_editor",
        "arguments": {
            "command": "str_replace",
            "path": f"{ws}/src/mod_{idx % 5}.{ext}",
            "old_str": f"return x + {idx}",
            "new_str": f"return x + {idx + 1}",
        },
    })
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
        f"You are an autonomous coding agent working inside {ws}. Solve the repository issue cleanly using the available tools.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n"
        f"Fix bug #{idx} in {repo} ({lang}) file {ws}/src/mod_{idx % 5}.{ext}. Ensure unit tests pass.<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n"
        f"<think>Let us inspect {ws}/src/mod_{idx % 5}.{ext} and check the failing function handler_{idx}.</think>\n"
        f"<tool_call>\n{tc1}\n</tool_call><|eot_id|>"
        "<|start_header_id|>tool<|end_header_id|>\n"
        f"{hdr}def handler_{idx}(x):\n    return x + {idx}\n<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n"
        "<think>Apply minimal fix via str_replace_editor and verify.</think>\n"
        f"<tool_call>\n{tc2}\n</tool_call><|eot_id|>"
        "<|start_header_id|>tool<|end_header_id|>\n"
        f"{hdr}File edited successfully at {ws}/src/mod_{idx % 5}.{ext}.<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n"
        "<think>All checks pass now.</think>\nDone.<|eot_id|>"
    )


def _build_synthetic_dataset(root: str, tok_json: str):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_json)
    train_dir = os.path.join(root, "train")
    tok_dir = os.path.join(root, "tokenizer")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(tok_dir, exist_ok=True)
    shutil.copy2(tok_json, os.path.join(tok_dir, "tokenizer.json"))

    # 36 primary docs: 24 python (67%) + 12 multilang (go/rust/ts, 33%) across 18 distinct repos
    all_ids = []
    offs = []
    cur = 0
    langs_cycle = [("python", "py")] * 4 + [("go", "go"), ("rust", "rs")]
    with gzip.open(os.path.join(train_dir, "sessions.jsonl.gz"), "wt", encoding="utf-8") as gz:
        for i in range(36):
            lang, ext = langs_cycle[i % len(langs_cycle)]
            repo = f"org_{i % 18}/repo_{lang}_{i % 18}"
            txt = _make_session_text(repo, lang, ext, i, extra_obs=False)
            rec = {
                "repo_key": repo,
                "instance_id": f"{repo}__{i}",
                "language": lang,
                "resolved": 1 if (i % 3 != 0) else 0,
                "text": txt,
            }
            gz.write(json.dumps(rec) + "\n")
            ids = tok.encode(txt, add_special_tokens=False).ids
            all_ids.extend(ids)
            offs.append((cur, cur + len(ids)))
            cur += len(ids)

    np.asarray(all_ids, dtype=np.uint32).tofile(os.path.join(train_dir, "tokens.bin"))
    np.save(os.path.join(train_dir, "offsets.npy"), np.asarray(offs, dtype=np.int64))

    # Synthetic /extra/ subsets: sub_py (100% py, r1=100%) and sub_ml (75% go/rust, r1=40%)
    for sub, ml_frac, r1_mod, obs in [
        ("sub_py", 0.0, 1, False),
        ("sub_ml", 0.75, 2, False),
        ("sub_c_ml", 0.75, 2, True),
    ]:
        sdir = os.path.join(train_dir, "extra", sub)
        os.makedirs(sdir, exist_ok=True)
        with gzip.open(os.path.join(sdir, "sessions.jsonl.gz"), "wt", encoding="utf-8") as gz:
            for j in range(28):
                is_ml = (j % 4) < int(round(ml_frac * 4))
                lang, ext = ("go", "go") if (is_ml and j % 2 == 0) else (("rust", "rs") if is_ml else ("python", "py"))
                repo = f"extra_{sub}/repo_{j % 14}"
                rec = {
                    "repo_key": repo,
                    "instance_id": f"ex_{sub}_{j}",
                    "language": lang,
                    "resolved": 1 if (j % r1_mod == 0) else 0,
                    "text": _make_session_text(repo, lang, ext, 1000 + j, extra_obs=obs),
                }
                gz.write(json.dumps(rec) + "\n")
    return train_dir


def _verify_isolated_scorer(recipe_dir: str, out_dir: str):
    model_py = os.path.join(recipe_dir, "model.py")
    spec = importlib.util.spec_from_file_location("x_scorer_isolated", model_py)
    mod = importlib.util.module_from_spec(spec)
    # Intentionally NOT registering in sys.modules (exact Judge scorer behavior!)
    spec.loader.exec_module(mod)
    assert "x_scorer_isolated" not in sys.modules

    m = mod.load(out_dir, "cpu")
    sample = _make_session_text("unseen_org/unseen_repo", "go", "go", 999, extra_obs=False)
    ids = m.tokenize(sample)
    dec = m.detokenize(ids)
    assert dec == sample, f"Roundtrip mismatch: len {len(dec)} != {len(sample)}"

    offs = m.token_offsets(sample)
    assert len(offs) == len(ids), f"Offsets len mismatch: {len(offs)} != {len(ids)}"
    prev = 0
    for s, e in offs:
        assert 0 <= s <= e <= len(sample) and s >= prev, f"Non-monotone offset {(s, e)} after {prev}"
        prev = e

    # Statelessness + causality check
    x1 = torch.tensor([ids[:min(48, len(ids))]], dtype=torch.long)
    x2 = x1.clone()
    x2[0, -1] = (int(x2[0, -1]) + 7) % max(2, int(m.model.c["vocab"]))
    with torch.no_grad():
        l1a = m.logits(x1)[0].float().clone()
        l2 = m.logits(x2)[0].float().clone()
        l1b = m.logits(x1)[0].float().clone()
    stateless_diff = float((l1a - l1b).abs().max().item())
    causal_diff = float((l1a[:-1] - l2[:-1]).abs().max().item())
    assert stateless_diff == 0.0, f"Stateless violation: {stateless_diff}"
    assert causal_diff == 0.0, f"Causal violation: {causal_diff}"
    return stateless_diff, causal_diff, len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe_dir", default="/workspace/exp12_dsir_domain_match/recipe")
    ap.add_argument("--ranks", type=int, default=8)
    ap.add_argument("--steps", type=int, default=18)
    ap.add_argument("--tok_json", default="/data/tokenizer/tokenizer.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    work = tempfile.mkdtemp(prefix="exp12_ddp_verify_")
    try:
        data_root = os.path.join(work, "data")
        out_dir = os.path.join(work, "out")
        os.makedirs(out_dir, exist_ok=True)
        _build_synthetic_dataset(data_root, args.tok_json)

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["GLOO_SOCKET_IFNAME"] = "lo"
        port = str(29500 + (os.getpid() % 1000))
        env["MASTER_ADDR"] = "127.0.0.1"
        env["MASTER_PORT"] = port

        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            "--nnodes=1",
            "--node_rank=0",
            "--master_addr=127.0.0.1",
            f"--master_port={port}",
            f"--nproc_per_node={args.ranks}",
            os.path.join(args.recipe_dir, "train.py"),
            "--data", data_root,
            "--out", out_dir,
            "--max_steps", str(args.steps),
            "--layers", "3",
            "--hidden", "64",
            "--mlp_dim", "128",
            "--heads", "4",
            "--kv_heads", "2",
            "--head_dim", "16",
            "--d_rel", "8",
            "--rel_extent", "64",
            "--sliding_window", "64",
            "--loop_passes", "1",
            "--loop_start", "1",
            "--loop_end", "2",
            "--attn_res_block", "1",
            "--seq_len", "128",
            "--batch", str(max(args.ranks, 8)),
            "--target_vocab", "512",
            "--tok_fit_docs", "32",
            "--holdout_docs", "6",
            "--prog_3stage", "0",
            "--compile", "0",
            "--preflight", "0",
            "--smem_ce", "0",
            "--extra_mode", "curated_anneal",
            "--extra_domain_match", "1",
            "--extra_shard_toks_m", "0.02",
            "--extra_max_toks_t0_b", "0.001",
            "--extra_max_toks_t1_b", "0.001",
            "--extra_threads", "1",
            "--swa_start", "0.60",
            "--temp_cal", "1",
        ]
        print(f"[verify] launching {args.ranks}-rank Gloo DDP ({args.steps} steps)...", flush=True)
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240)
        if res.returncode != 0:
            print("=== STDOUT TAIL ===", flush=True)
            print(res.stdout[-3000:], flush=True)
            print("=== STDERR TAIL ===", flush=True)
            print(res.stderr[-3000:], flush=True)
            raise SystemExit(f"DDP verify failed rc={res.returncode}")

        assert os.path.isfile(os.path.join(out_dir, "model.pt")), "Missing model.pt"
        assert os.path.isfile(os.path.join(out_dir, "config.json")), "Missing config.json"
        with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        ts = cfg.get("train_summary", {})
        print(
            f"[verify] DDP {args.ranks}-rank PASS in {time.perf_counter()-t0:.1f}s | "
            f"steps={ts.get('steps')} extra={ts.get('extra')} swa={ts.get('swa', {}).get('winner')} "
            f"tau={ts.get('temp_cal_oos', {}).get('tau')}",
            flush=True,
        )

        st_diff, ca_diff, n_toks = _verify_isolated_scorer(args.recipe_dir, out_dir)
        print(
            f"[verify] ISOLATED_SCORER_PASS | n_toks={n_toks} "
            f"stateless={st_diff} causal={ca_diff} roundtrip=OK offsets=OK",
            flush=True,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
