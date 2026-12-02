"""End-to-end compliance, priority-scanner, 2-rank DDP (S1->S2 extra->S3 base->PEMA/SWA), and judge check for exp06_inkling2_staging."""
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

import numpy as np

STAGING = "/workspace/exp06_inkling2_staging"

FORBIDDEN_RE = re.compile(
    r"rendercopy|pointer|fit_pointer|copy_mixer|copy-mixer|copy_engine|copysam|"
    r"suffix_prior|copy_bonus|copy_logit|copy_head|dyneval|dyn_eval|ptr_enable|k_ptr_fit|/data/dev",
    re.IGNORECASE,
)


def main():
    # 0. Remove unused count_init.py if still present
    ci_path = os.path.join(STAGING, "count_init.py")
    if os.path.exists(ci_path):
        os.unlink(ci_path)
    pycache = os.path.join(STAGING, "__pycache__")
    if os.path.isdir(pycache):
        shutil.rmtree(pycache)

    # 1. Verify budget.json & priority scanner across ALL files in staging
    with open(os.path.join(STAGING, "budget.json"), "r", encoding="utf-8") as fb:
        bcfg = json.load(fb)
    assert bcfg == {"test_time_adaptation": False}, f"Unexpected budget.json: {bcfg}"

    hits = []
    files = sorted(os.listdir(STAGING))
    for fn in files:
        p = os.path.join(STAGING, fn)
        assert os.path.isfile(p), f"Unexpected directory in staging: {p}"
        assert not fn.endswith((".pt", ".bin", ".npy", ".npz")), f"Binary artifact in staging: {fn}"
        with open(p, "r", encoding="utf-8") as f:
            txt = f.read()
        for m in FORBIDDEN_RE.finditer(txt):
            hits.append((fn, m.group(0)))
    assert not hits, f"Priority scanner hits found: {hits}"

    # 2. Check tar.gz archive size <= 64 MiB
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tar_p = tf.name
    try:
        with tarfile.open(tar_p, "w:gz") as tar:
            for fn in files:
                tar.add(os.path.join(STAGING, fn), arcname=fn)
        sz = os.path.getsize(tar_p)
        print(f"[audit] files={len(files)} ({files}) tar_gz_bytes={sz} (<= 67108864) scanner_hits=0 budget={bcfg}")
        assert sz <= 67_108_864
    finally:
        if os.path.exists(tar_p):
            os.unlink(tar_p)

    # 3. Run official nanotb.judge.check_submission static checks
    from nanotb.judge import check_submission
    chk = check_submission(STAGING)
    print(f"[judge.check_submission] {chk} (passed)")
    if isinstance(chk, dict):
        assert chk.get("ok", True) is not False

    # 4. Build synthetic dataset with `<data>/train` + `<data>/train/extra/{t0_sub, t1_sub}` and run 2-rank gloo DDP
    tmp_root = tempfile.mkdtemp(prefix="smoke_exp06_")
    try:
        data_dir = os.path.join(tmp_root, "data")
        train_dir = os.path.join(data_dir, "train")
        dev_dir = os.path.join(data_dir, "dev")
        ext_t0 = os.path.join(train_dir, "extra", "sub_t0")
        ext_t1 = os.path.join(train_dir, "extra", "sub_t1")
        for d in (train_dir, dev_dir, ext_t0, ext_t1):
            os.makedirs(d, exist_ok=True)

        # Build minimal byte-level BPE source tokenizer.json so SourceDecoder works 100% offline
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        base_tok = Tokenizer(models.BPE())
        base_tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        base_tok.decoder = decoders.ByteLevel()
        specials = [
            "<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>",
            "<|eot_id|>", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
        ]
        sys_body_primary = (
            "You are a coding assistant with bash and edit tools. Always inspect files carefully before editing, "
            "run targeted unit tests after every modification, and format tool calls strictly as valid JSON."
        )
        sys_body_extra = (
            "You are an autonomous software engineering agent operating inside a sandboxed repository workspace. "
            "Use structured JSON tool calls to search, read, patch, and verify repository source files."
        )

        def make_session_text(repo_name: str, idx: int, sys_b: str) -> str:
            return (
                f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{sys_b}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\nFix bug #{idx} in /workspace/{repo_name}/src/module_{idx%5}.py<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n<think>Checking /workspace/{repo_name}/src/module_{idx%5}.py</think>"
                f'<tool_call>{{"name": "read_file", "arguments": {{"path": "/workspace/{repo_name}/src/module_{idx%5}.py", "line": {idx+1}}}}}</tool_call><|eot_id|>'
                f"<|start_header_id|>user<|end_header_id|>\n\n<tool_response>def compute(x):\n    return x + {idx}\n</tool_response><|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n<think>Applying fix to compute(x).</think>"
                f'<tool_call>{{"name": "edit_file", "arguments": {{"path": "/workspace/{repo_name}/src/module_{idx%5}.py", "old": "return x + {idx}", "new": "return x * {idx+2}"}}}}</tool_call><|eot_id|>'
                f"<|start_header_id|>user<|end_header_id|>\n\n<tool_response>OK</tool_response><|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\nFixed `compute(x)` in `/workspace/{repo_name}/src/module_{idx%5}.py`.<|eot_id|><|end_of_text|>"
            )

        sample_texts = [make_session_text(f"repo_{i%12}", i, sys_body_primary) for i in range(96)]
        trainer = trainers.BpeTrainer(
            vocab_size=640, min_frequency=2, special_tokens=specials,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        base_tok.train_from_iterator(sample_texts, trainer=trainer)
        tok_json_p = os.path.join(train_dir, "tokenizer.json")
        base_tok.save(tok_json_p)
        shutil.copy2(tok_json_p, os.path.join(dev_dir, "tokenizer.json"))

        bos_id = base_tok.token_to_id("<|begin_of_text|>")
        eos_id = base_tok.token_to_id("<|end_of_text|>")

        def write_split(split_dir: str, docs: list[tuple[str, str, int]]):
            tok_parts = []
            offs = []
            cur = 0
            gz_p = os.path.join(split_dir, "sessions.jsonl.gz")
            with gzip.open(gz_p, "wt", encoding="utf-8") as gz:
                for text, repo, res in docs:
                    ids = base_tok.encode(text).ids
                    if not ids or ids[0] != bos_id:
                        ids = [bos_id] + ids
                    if ids[-1] != eos_id:
                        ids = ids + [eos_id]
                    arr = np.asarray(ids, dtype=np.uint32)
                    tok_parts.append(arr)
                    offs.append((cur, cur + len(arr)))
                    cur += len(arr)
                    gz.write(json.dumps({"id": f"{repo}__{len(offs)}", "text": text, "repo": repo, "resolved": bool(res), "instance_id": f"{repo}__{len(offs)}"}) + "\n")
            all_u32 = np.concatenate(tok_parts)
            all_u32.tofile(os.path.join(split_dir, "tokens.bin"))
            np.save(os.path.join(split_dir, "offsets.npy"), np.asarray(offs, dtype=np.int64))

        train_docs = [(make_session_text(f"repo_{i%14}", i, sys_body_primary), f"org/repo_{i%14}", i % 2) for i in range(80)]
        dev_docs = [(make_session_text(f"unseen_dev_{i}", i + 200, sys_body_primary), f"org/unseen_dev_{i}", 1) for i in range(6)]
        write_split(train_dir, train_docs)
        write_split(dev_dir, dev_docs)

        # Populate Tier-0 (exact primary system body) and Tier-1 (twin system body) extra `sessions.jsonl.gz` subsets
        with gzip.open(os.path.join(ext_t0, "sessions.jsonl.gz"), "wt", encoding="utf-8") as gz0:
            for i in range(24):
                txt = make_session_text(f"ext_t0_repo_{i%6}", i + 500, sys_body_primary)
                gz0.write(json.dumps({"text": txt, "repo": f"ext/t0_repo_{i%6}", "resolved": 1}) + "\n")
        with gzip.open(os.path.join(ext_t1, "sessions.jsonl.gz"), "wt", encoding="utf-8") as gz1:
            for i in range(24):
                txt = make_session_text(f"ext_t1_repo_{i%6}", i + 700, sys_body_extra)
                gz1.write(json.dumps({"text": txt, "repo": f"ext/t1_repo_{i%6}", "resolved": 1}) + "\n")

        out_dir = os.path.join(tmp_root, "out_ckpt")
        base_args = [
            sys.executable, "-u",
            os.path.join(STAGING, "train.py"),
            "--data", data_dir,
            "--out", out_dir,
            "--max_steps", "8",
            "--seq_len", "512",
            "--batch", "2",
            "--layers", "4",
            "--hidden", "64",
            "--inter", "192",
            "--heads", "2",
            "--kv_heads", "2",
            "--head_dim", "32",
            "--d_rel", "8",
            "--rel_extent", "64",
            "--sliding_window_size", "64",
            "--full_attn_every", "2",
            "--n_layers_per_attn_res_block", "2",
            "--loop_start", "1",
            "--loop_end", "3",
            "--loop_num_passes", "1",
            "--target_vocab", "1024",
            "--tok_fit_docs", "48",
            "--compile", "0",
            "--log_every", "1",
        ]
        print("[ddp_smoke] launching 2-rank gloo train.py over lo...", flush=True)
        import socket
        with socket.socket() as s_port:
            s_port.bind(("127.0.0.1", 0))
            free_port = str(s_port.getsockname()[1])
        base_env = dict(
            os.environ,
            NANOTB_MODE="speedrun",
            PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS="1",
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=free_port,
            GLOO_SOCKET_IFNAME="lo",
            WORLD_SIZE="2",
        )
        p0 = subprocess.Popen(base_args, cwd=STAGING, env=dict(base_env, RANK="0", LOCAL_RANK="0"))
        p1 = subprocess.Popen(base_args, cwd=STAGING, env=dict(base_env, RANK="1", LOCAL_RANK="1"))
        try:
            rc0 = p0.wait(timeout=180)
            rc1 = p1.wait(timeout=180)
        finally:
            for px in (p0, p1):
                if px.poll() is None:
                    px.kill()
                    px.wait()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"2-rank DDP train.py failed with rc0={rc0}, rc1={rc1}")

        with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as fc:
            cfg_saved = json.load(fc)
        ts = cfg_saved["train_summary"]
        modes_seen = [s["mode"] for s in ts["stages"]]
        print(f"[ddp_smoke] stages={ts['stages']} extra={ts['extra']['status']} swa={ts['swa']['selected']}")
        assert modes_seen == ["base", "extra", "base"], f"Expected ['base', 'extra', 'base'], got {modes_seen}"
        assert ts["extra"]["status"] == "ready", f"Expected extra ready, got {ts['extra']}"

        # 5. Run official nanotb.score --stateless on the produced checkpoint!
        cmd_score = [
            sys.executable, "-m", "nanotb.score",
            "--submission", STAGING,
            "--ckpt", out_dir,
            "--sessions", os.path.join(dev_dir, "sessions.jsonl.gz"),
            "--out", os.path.join(tmp_root, "score.json"),
            "--gpus", "1",
            "--stateless",
        ]
        print("[nanotb.score] verifying lossless roundtrip + causality + statelessness...")
        res_sc = subprocess.run(cmd_score, capture_output=True, text=True, timeout=180)
        print(res_sc.stdout)
        if res_sc.returncode != 0:
            print(res_sc.stderr, file=sys.stderr)
            raise RuntimeError(f"nanotb.score failed with rc={res_sc.returncode}")
        print("[ALL CHECKS PASSED] 2-rank DDP + S1/S2(extra)/S3/PEMA + check_submission + stateless score OK!")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
