#!/usr/bin/env python3
"""Build & strictly verify an exp20_v2 data_ref v2 tokenizer submission tarball (15m or 1h)."""
import argparse
import ast
import hashlib
import json
import os
import py_compile
import re
import shutil
import sys
import tarfile

REF_DIR = "/opt/start/data_ref"
SRC_DIR = "/workspace/exp20_v2_tok_15m"
OUT_ROOT = "/workspace/exp20_v2_tarballs"
FROZEN_FILES = [
    "cuda_kernels.py",
    "eval_utils.py",
    "extra_stream.py",
    "inkling_attn_fused.py",
    "inkling_attnres_v2.py",
    "inkling_ckpt.py",
    "inkling_sconv.py",
    "inkling_static_sconv.py",
    "lexical.py",
    "model.py",
    "optim_zero1.py",
    "source_bytes.py",
]
BANNED_PAT = re.compile(
    r"(/data/dev|test_time_adaptation[\"']?\s*:\s*true|dyneval|suffix_prior|pointer_cache|copy_cache)",
    re.IGNORECASE,
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_one(name: str, tok_mode: str, target_vocab: int, budget_seconds: int, target_train_wall: float,
              superbpe_s1_frac: float = 0.75, tok_np_max_mb: float = 10.0):
    os.makedirs(OUT_ROOT, exist_ok=True)
    stage_dir = os.path.join(OUT_ROOT, name)
    if os.path.exists(stage_dir):
        shutil.rmtree(stage_dir)
    os.makedirs(stage_dir, exist_ok=True)

    # 1. Copy 12/12 frozen files directly from /opt/start/data_ref and verify SHA-256 identity
    for fn in FROZEN_FILES:
        src_p = os.path.join(REF_DIR, fn)
        dst_p = os.path.join(stage_dir, fn)
        shutil.copy2(src_p, dst_p)
        assert sha256_file(src_p) == sha256_file(dst_p), f"SHA mismatch on frozen file {fn}"

    # 2. Write budget.json
    budget = {"seconds": int(budget_seconds), "test_time_adaptation": False}
    with open(os.path.join(stage_dir, "budget.json"), "w", encoding="utf-8") as f:
        json.dump(budget, f)
        f.write("\n")

    # 3. Patch only default CLI args in train.py
    with open(os.path.join(SRC_DIR, "train.py"), "r", encoding="utf-8") as f:
        code = f.read()

    def _sub_once(pattern: str, repl: str, text: str) -> str:
        new_text, n = re.subn(pattern, repl, text, count=1)
        if n != 1:
            raise RuntimeError(f"Expected 1 match for {pattern!r}, got {n}")
        return new_text

    code = _sub_once(
        r'ap\.add_argument\("--target_train_wall", type=float, default=[^)]+\)',
        f'ap.add_argument("--target_train_wall", type=float, default={float(target_train_wall):.1f})',
        code,
    )
    code = _sub_once(
        r'ap\.add_argument\("--target_vocab", type=int, default=[^)]+\)',
        f'ap.add_argument("--target_vocab", type=int, default={int(target_vocab)})',
        code,
    )
    code = _sub_once(
        r'ap\.add_argument\("--tok_mode", type=str, default="[^"]+"',
        f'ap.add_argument("--tok_mode", type=str, default="{tok_mode}"',
        code,
    )
    code = _sub_once(
        r'ap\.add_argument\("--tok_superbpe_s1_frac", type=float, default=[^)]+\)',
        f'ap.add_argument("--tok_superbpe_s1_frac", type=float, default={float(superbpe_s1_frac):.3f})',
        code,
    )
    code = _sub_once(
        r'ap\.add_argument\("--tok_np_max_mb", type=float, default=[^)]+\)',
        f'ap.add_argument("--tok_np_max_mb", type=float, default={float(tok_np_max_mb):.1f})',
        code,
    )

    train_dst = os.path.join(stage_dir, "train.py")
    with open(train_dst, "w", encoding="utf-8") as f:
        f.write(code)

    # 4. Syntax + AST + banned-string verification across all files
    for fn in sorted(os.listdir(stage_dir)):
        fp = os.path.join(stage_dir, fn)
        txt = open(fp, "r", encoding="utf-8").read()
        if fn.endswith(".py"):
            ast.parse(txt, filename=fp)
            py_compile.compile(fp, doraise=True)
        m = BANNED_PAT.search(txt)
        if m:
            raise RuntimeError(f"Banned pattern {m.group(0)!r} found in {fn}")

    # 5. Official nanotb.judge compliance checks
    sys.path.insert(0, "/task")
    from nanotb import judge as J
    err = J.check_submission(stage_dir)
    if err is not None:
        raise RuntimeError(f"nanotb.judge.check_submission failed: {err}")
    b_sec, no_tta = J.read_speedrun_budget(stage_dir)
    assert abs(float(b_sec) - float(budget_seconds)) < 1e-6 and no_tta is True, (b_sec, no_tta)

    # 6. Build deterministic tarball (excluding __pycache__)
    tb_path = os.path.join(OUT_ROOT, f"{name}.tar.gz")
    with tarfile.open(tb_path, "w:gz") as tf:
        for fn in sorted(FROZEN_FILES + ["budget.json", "train.py"]):
            tf.add(os.path.join(stage_dir, fn), arcname=fn)

    sz = os.path.getsize(tb_path)
    assert sz < 64 * 1024 * 1024, f"Tarball too large: {sz}"
    h = sha256_file(tb_path)
    print(f"BUILT OK: {tb_path} ({sz/1024:.1f} KiB) sha256={h} budget={budget_seconds}s wall={target_train_wall}s mode={tok_mode} V={target_vocab}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tok_mode", required=True)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--budget_seconds", type=int, default=900)
    ap.add_argument("--target_train_wall", type=float, default=790.0)
    ap.add_argument("--superbpe_s1_frac", type=float, default=0.75)
    ap.add_argument("--tok_np_max_mb", type=float, default=10.0)
    a = ap.parse_args()
    build_one(
        a.name, a.tok_mode, a.target_vocab, a.budget_seconds, a.target_train_wall,
        a.superbpe_s1_frac, a.tok_np_max_mb,
    )
